"""Qwen2.5-VL wrapper integrating DSVA dual-stream visual tokens, LoRA, and post-LLM attribution."""

from __future__ import annotations

import inspect
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .dsva_adapter import (
    DSVAAdapter,
    DSVAConfig,
    DSVAOutputs,
    compute_orthogonality_and_invariance_loss,
    compute_temporal_localization_loss,
    masked_binary_cross_entropy,
)
from .lora import apply_lora, extract_trainable_state_dict, trainable_parameter_summary

FORENSIC_PAD_TOKEN = '<|forensic_pad|>'
CONTEXT_PAD_TOKEN = '<|context_pad|>'


@dataclass
class DSVALossBreakdown:
    loss: torch.Tensor
    gen_loss: torch.Tensor
    attrib_loss: torch.Tensor
    orth_loss: torch.Tensor
    temp_loss: torch.Tensor
    metrics: dict[str, float]


@dataclass
class DSVAModelOutput:
    loss: torch.Tensor | None
    loss_breakdown: DSVALossBreakdown | None
    logits: torch.Tensor
    attrib_logits: torch.Tensor
    dsva_outputs: list[DSVAOutputs]
    past_key_values: object | None = None


def register_dsva_special_tokens(tokenizer_or_processor, base_model: nn.Module | None = None) -> tuple[int, int]:
    """Register <|forensic_pad|> and <|context_pad|> on tokenizer/processor and resize frozen embeddings."""
    tokenizer = getattr(tokenizer_or_processor, 'tokenizer', tokenizer_or_processor)
    existing = set(getattr(tokenizer, 'additional_special_tokens', []) or [])
    to_add = [tok for tok in (FORENSIC_PAD_TOKEN, CONTEXT_PAD_TOKEN) if tok not in existing]
    if to_add:
        tokenizer.add_special_tokens({'additional_special_tokens': list(existing) + to_add})
    forensic_id = int(tokenizer.convert_tokens_to_ids(FORENSIC_PAD_TOKEN))
    context_id = int(tokenizer.convert_tokens_to_ids(CONTEXT_PAD_TOKEN))

    if base_model is not None:
        emb = base_model.get_input_embeddings()
        if len(tokenizer) > emb.weight.shape[0]:
            base_model.resize_token_embeddings(len(tokenizer))
            # Newly added placeholder rows are always overwritten by masked_scatter with Z_for / Z_ctx,
            # so keep token embeddings and lm_head frozen to save ~500M optimizer parameters.
            for param in base_model.get_input_embeddings().parameters():
                param.requires_grad = False
            out_emb = base_model.get_output_embeddings()
            if out_emb is not None:
                for param in out_emb.parameters():
                    param.requires_grad = False
    return forensic_id, context_id


def parse_structured_prediction(raw_text: str, attrib_probs: Sequence[float] | None = None) -> dict:
    """Parse generated JSON rationale+verdict cleanly with fallback extraction."""
    text = (raw_text or '').strip()
    start = text.find('{')
    end = text.rfind('}')
    parsed = None
    if start != -1 and end != -1 and end > start:
        candidate = text[start : end + 1]
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                parsed = obj
        except json.JSONDecodeError:
            parsed = None

    names = ('textual', 'visual_forensic', 'cross_modal')
    error = None
    if parsed is None:
        error = 'invalid_json'
    elif parsed.get('verdict') not in ('fake', 'real'):
        error = 'missing_or_invalid_verdict'
    elif 'findings' in parsed and not isinstance(parsed['findings'], str):
        error = 'invalid_findings'
    elif 'active_mechanisms' in parsed and (
        not isinstance(parsed['active_mechanisms'], list)
        or any(m not in names for m in parsed['active_mechanisms'])
    ):
        error = 'invalid_mechanisms'
    if error is None and 'key_timestamps' in parsed:
        ts = parsed['key_timestamps']
        if (not isinstance(ts, list) or len(ts) not in (0, 2)
                or any(isinstance(t, bool) or not isinstance(t, (float, int)) or not math.isfinite(t) or t < 0 for t in ts)
                or (len(ts) == 2 and ts[1] < ts[0])):
            error = 'invalid_timestamps'
    return {'verdict': parsed['verdict'] if error is None else None,
            'active_mechanisms': parsed.get('active_mechanisms', []) if error is None else [],
            'key_timestamps': parsed.get('key_timestamps', []) if error is None else [],
            'findings': parsed.get('findings', '') if error is None else '',
            'parsed_ok': error is None, 'parse_error': error}


class Qwen25VLWithDSVA(nn.Module):
    """Wraps frozen Qwen2.5-VL with trainable DSVA visual streams, LLM LoRA, and post-LLM 3-way attribution."""

    def __init__(
        self,
        base_model: nn.Module,
        dsva_config: DSVAConfig | None = None,
        forensic_token_id: int | None = None,
        context_token_id: int | None = None,
        lora_rank: int = 16,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.05,
        lora_targets: tuple[str, ...] = ('q_proj', 'k_proj', 'v_proj', 'o_proj'),
        lambda_attrib: float = 0.5,
        lambda_orth: float = 0.0,
        lambda_temp: float = 0.3,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        model_type = getattr(base_model.config, 'model_type', 'qwen2_5_vl')
        if model_type != 'qwen2_5_vl':
            raise ValueError('This wrapper supports Qwen2.5-VL only')
        for param in self.base_model.parameters():
            param.requires_grad = False

        vision_cfg = base_model.config.vision_config
        text_cfg = getattr(base_model.config, 'text_config', base_model.config)
        vision_dim = int(getattr(vision_cfg, 'out_hidden_size', getattr(text_cfg, 'hidden_size')))
        llm_dim = int(getattr(text_cfg, 'hidden_size'))

        if dsva_config is None:
            dsva_config = DSVAConfig(vision_dim=vision_dim, llm_dim=llm_dim)
        else:
            dsva_config.vision_dim = vision_dim
            dsva_config.llm_dim = llm_dim
        self.dsva_config = dsva_config
        if not dsva_config.enabled and not dsva_config.include_native_video_tokens:
            raise ValueError('LoRA-only control requires native video tokens')
        if dsva_config.context_encoding not in ('pixel-mask', 'feature-mask'):
            raise ValueError('context_encoding must be pixel-mask or feature-mask')

        self.forensic_token_id = forensic_token_id
        self.context_token_id = context_token_id
        self.lora_rank = lora_rank
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.lora_targets = tuple(lora_targets)
        self.lambda_attrib = float(lambda_attrib)
        self.lambda_orth = float(lambda_orth)
        self.lambda_temp = float(lambda_temp)

        # Apply LoRA exclusively to the Multimodal Language Transformer attention projections
        lang_module = getattr(self.base_model.model, 'language_model', self.base_model.model)
        self.lora_modules = apply_lora(
            lang_module,
            target_suffixes=self.lora_targets,
            exclude_prefixes=('visual',),
            rank=lora_rank,
            alpha=lora_alpha,
            dropout=lora_dropout,
        )

        # Keep DSVA and post-LLM attribution head in float32 for numerical stability under AMP/bf16
        base_device = next(self.base_model.parameters()).device
        self.dsva = DSVAAdapter(self.dsva_config).to(device=base_device, dtype=torch.float32)
        self.attrib_head = nn.Sequential(
            nn.LayerNorm(llm_dim),
            nn.Linear(llm_dim, self.dsva_config.adapter_dim),
            nn.GELU(),
            nn.Dropout(self.dsva_config.dropout),
            nn.Linear(self.dsva_config.adapter_dim, 3),
        ).to(device=base_device, dtype=torch.float32)

        if not dsva_config.enabled:
            self.dsva.requires_grad_(False)
            self.attrib_head.requires_grad_(False)
            self.lambda_attrib = self.lambda_orth = self.lambda_temp = 0.0

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str,
        processor=None,
        dsva_config: DSVAConfig | None = None,
        torch_dtype: torch.dtype | str = 'auto',
        device_map: str | dict | None = None,
        attn_implementation: str | None = None,
        revision: str | None = None,
        **kwargs,
    ) -> tuple['Qwen25VLWithDSVA', object]:
        """Load Qwen2.5-VL checkpoint + processor, register special tokens, and attach DSVA + LoRA."""
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        if processor is None:
            processor = AutoProcessor.from_pretrained(model_name_or_path, revision=revision)
        load_kwargs = {'dtype': torch_dtype, 'revision': revision}
        if device_map is not None:
            load_kwargs['device_map'] = device_map
        if attn_implementation is not None:
            load_kwargs['attn_implementation'] = attn_implementation
        base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_name_or_path, **load_kwargs)
        for_id, ctx_id = register_dsva_special_tokens(processor, base_model)
        wrapper = cls(
            base_model=base_model,
            dsva_config=dsva_config,
            forensic_token_id=for_id,
            context_token_id=ctx_id,
            **kwargs,
        )
        return wrapper, processor

    def _compute_position_ids(
        self,
        input_ids: torch.Tensor | None,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor | None,
        video_grid_thw: torch.Tensor | None,
        second_per_grid_ts: torch.Tensor | None,
        mm_token_type_ids: torch.Tensor | None,
        past_key_values: object | None,
    ) -> torch.Tensor | None:
        vl_model = self.base_model.model
        cfg = self.base_model.config
        if mm_token_type_ids is None and input_ids is not None:
            mm_token_type_ids = torch.zeros_like(input_ids, dtype=torch.int32)
            if getattr(cfg, 'image_token_id', None) is not None:
                mm_token_type_ids = mm_token_type_ids.masked_fill(input_ids == cfg.image_token_id, 1)
            if getattr(cfg, 'video_token_id', None) is not None:
                mm_token_type_ids = mm_token_type_ids.masked_fill(input_ids == cfg.video_token_id, 2)

        if hasattr(vl_model, 'compute_3d_position_ids'):
            sig = inspect.signature(vl_model.compute_3d_position_ids)
            pos_kwargs = {
                'input_ids': input_ids,
                'image_grid_thw': None,
                'video_grid_thw': video_grid_thw,
                'inputs_embeds': inputs_embeds,
                'attention_mask': attention_mask,
                'past_key_values': past_key_values,
            }
            if 'second_per_grid_ts' in sig.parameters:
                pos_kwargs['second_per_grid_ts'] = second_per_grid_ts
            if 'mm_token_type_ids' in sig.parameters:
                pos_kwargs['mm_token_type_ids'] = mm_token_type_ids
            position_ids = vl_model.compute_3d_position_ids(**pos_kwargs)
            if position_ids is not None and position_ids.shape[-1] != inputs_embeds.shape[1]:
                position_ids = position_ids[..., -inputs_embeds.shape[1] :]
            return position_ids

        # Fallback for transformers 4.49.x Qwen2_5_VLForConditionalGeneration.get_rope_index
        rope_fn = getattr(vl_model, 'get_rope_index', getattr(self.base_model, 'get_rope_index', None))
        if rope_fn is not None and input_ids is not None and past_key_values is None:
            sig = inspect.signature(rope_fn)
            r_kwargs = {'video_grid_thw': video_grid_thw, 'attention_mask': attention_mask}
            if 'second_per_grid_ts' in sig.parameters:
                r_kwargs['second_per_grid_ts'] = second_per_grid_ts
            if 'mm_token_type_ids' in sig.parameters:
                r_kwargs['mm_token_type_ids'] = mm_token_type_ids
            position_ids, rope_deltas = rope_fn(input_ids, **r_kwargs)
            vl_model.rope_deltas = rope_deltas
            return position_ids
        return None

    @staticmethod
    def _resolve_prompt_last_indices(
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None,
        labels: torch.Tensor | None,
        prompt_last_indices: torch.Tensor | None,
    ) -> torch.Tensor:
        if prompt_last_indices is not None:
            return prompt_last_indices.to(device=input_ids.device, dtype=torch.long)
        bsz, seq_len = input_ids.shape
        indices = []
        for b in range(bsz):
            if labels is not None:
                valid = (labels[b] != -100).nonzero(as_tuple=False)
                if valid.numel() > 0:
                    first_target = int(valid[0, 0].item())
                    indices.append(max(first_target - 1, 0))
                    continue
            if attention_mask is not None and attention_mask.shape[1] == seq_len:
                non_pad = attention_mask[b].nonzero(as_tuple=False)
                if non_pad.numel() > 0:
                    indices.append(int(non_pad[-1, 0].item()))
                    continue
            indices.append(seq_len - 1)
        return torch.tensor(indices, device=input_ids.device, dtype=torch.long)

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
        pixel_values_videos: torch.FloatTensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        second_per_grid_ts: torch.Tensor | None = None,
        mm_token_type_ids: torch.IntTensor | None = None,
        context_pixel_values_videos: torch.Tensor | None = None,
        adjacent_tubelets: Sequence[torch.Tensor | None] | None = None,
        video_tubelet_times: Sequence[torch.Tensor | None] | None = None,
        auxiliary_video_pixels: Sequence[torch.Tensor | None] | None = None,
        auxiliary_temporal_masks: Sequence[torch.Tensor | None] | None = None,
        auxiliary_pixel_residuals: Sequence[torch.Tensor | None] | None = None,
        pixel_residuals: Sequence[torch.Tensor | None] | None = None,
        overlay_masks: Sequence[torch.Tensor | None] | None = None,
        labels: torch.LongTensor | None = None,
        prompt_last_indices: torch.LongTensor | None = None,
        verdict_targets: torch.Tensor | None = None,
        mechanism_targets: torch.Tensor | None = None,
        mechanism_weights: torch.Tensor | None = None,
        visual_targets: torch.Tensor | None = None,
        verdict_token_mask: torch.Tensor | None = None,
        explanation_token_weights: torch.Tensor | None = None,
        authentic_pixels: torch.Tensor | None = None,
        temporal_masks: list[torch.Tensor | None] | None = None,
        past_key_values: object | None = None,
        use_cache: bool | None = None,
    ) -> DSVAModelOutput:
        if self.forensic_token_id is None or self.context_token_id is None:
            raise ValueError('forensic_token_id and context_token_id must be set before forward()')

        vl_model = self.base_model.model
        inputs_embeds = vl_model.get_input_embeddings()(input_ids)
        dsva_outputs: list[DSVAOutputs] = []

        if pixel_values_videos is not None:
            if video_grid_thw is None:
                raise ValueError('video_grid_thw is required when pixel_values_videos is provided')
            get_video_fn = getattr(vl_model, 'get_video_features', None)
            if get_video_fn is None:
                get_video_fn = getattr(self.base_model, 'get_video_features', None)
            if get_video_fn is None:
                raise RuntimeError('Unsupported Transformers API. Install the pinned learning dependencies.')
            with torch.no_grad():
                vid_out = get_video_fn(pixel_values_videos, video_grid_thw)
                vid_list = list(vid_out.pooler_output if hasattr(vid_out, 'pooler_output') else vid_out)
                vid_list = [v.detach() for v in vid_list]
                context_vid_list = vid_list
                if self.dsva_config.enabled and self.dsva_config.context_encoding == 'pixel-mask' and context_pixel_values_videos is not None:
                    ctx_out = get_video_fn(context_pixel_values_videos, video_grid_thw)
                    context_vid_list = list(ctx_out.pooler_output if hasattr(ctx_out, 'pooler_output') else ctx_out)

            # 1. Scatter native frozen Video-ViT tokens into <|video_pad|>
            video_cat = torch.cat(vid_list, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
            video_token_id = int(self.base_model.config.video_token_id)
            video_mask_2d = input_ids == video_token_id
            n_vid_tokens = int(video_mask_2d.sum().item())
            if n_vid_tokens and n_vid_tokens != video_cat.shape[0]:
                raise ValueError(
                    f'Video placeholder token count ({n_vid_tokens}) != ViT feature count ({video_cat.shape[0]})'
                )
            if n_vid_tokens:
                inputs_embeds = inputs_embeds.masked_scatter(
                    video_mask_2d.unsqueeze(-1).expand_as(inputs_embeds), video_cat)

            # 2. Run trainable DSVA per video to extract Stream A (forensic) and Stream B (clean-scene) tokens
            merge = int(self.base_model.config.vision_config.spatial_merge_size)
            for idx, v_feat in enumerate(vid_list if self.dsva_config.enabled else []):
                t_i = int(video_grid_thw[idx, 0].item())
                h_m = int(video_grid_thw[idx, 1].item()) // merge
                w_m = int(video_grid_thw[idx, 2].item()) // merge
                tubelets = v_feat.view(t_i, h_m * w_m, self.dsva_config.vision_dim)
                pix_i = pixel_residuals[idx] if pixel_residuals is not None and idx < len(pixel_residuals) else None
                ovl_i = overlay_masks[idx] if overlay_masks is not None and idx < len(overlay_masks) else None
                if self.dsva_config.context_encoding == 'pixel-mask' and context_pixel_values_videos is None and ovl_i is not None and bool(ovl_i.any()):
                    raise ValueError('pixel-mask mode needs separately masked frame patches')
                ctx_features = context_vid_list[idx].view_as(tubelets)
                adjacency = adjacent_tubelets[idx] if adjacent_tubelets is not None else None
                dsva_outputs.append(self.dsva(tubelets, pixel_residuals=pix_i, overlay_mask=ovl_i,
                                               context_features=ctx_features, adjacent_tubelets=adjacency))

            if dsva_outputs:
                # 3. Scatter Stream A (Z_for) and Stream B (Z_ctx) into their dedicated placeholder spans
                z_for_cat = torch.cat([o.forensic_llm_tokens for o in dsva_outputs], dim=0).to(
                    device=inputs_embeds.device, dtype=inputs_embeds.dtype
                )
                for_mask_2d = input_ids == int(self.forensic_token_id)
                if int(for_mask_2d.sum().item()) != z_for_cat.shape[0]:
                    raise ValueError(
                        f'Forensic token count ({int(for_mask_2d.sum().item())}) != Z_for ({z_for_cat.shape[0]})'
                    )
                inputs_embeds = inputs_embeds.masked_scatter(
                    for_mask_2d.unsqueeze(-1).expand_as(inputs_embeds),
                    z_for_cat,
                )

                z_ctx_cat = torch.cat([o.context_llm_tokens for o in dsva_outputs], dim=0).to(
                    device=inputs_embeds.device, dtype=inputs_embeds.dtype
                )
                ctx_mask_2d = input_ids == int(self.context_token_id)
                if int(ctx_mask_2d.sum().item()) != z_ctx_cat.shape[0]:
                    raise ValueError(
                        f'Context token count ({int(ctx_mask_2d.sum().item())}) != Z_ctx ({z_ctx_cat.shape[0]})'
                    )
                inputs_embeds = inputs_embeds.masked_scatter(
                    ctx_mask_2d.unsqueeze(-1).expand_as(inputs_embeds),
                    z_ctx_cat,
                )

        # 4. Compute 3D M-RoPE positions and run LoRA-adapted Multimodal Language Transformer
        position_ids = self._compute_position_ids(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            video_grid_thw=video_grid_thw if pixel_values_videos is not None else None,
            second_per_grid_ts=second_per_grid_ts,
            mm_token_type_ids=mm_token_type_ids,
            past_key_values=past_key_values,
        )
        if pixel_values_videos is not None and video_tubelet_times is not None and position_ids is not None:
            # Native uniform-grid scaling cannot represent uneven adjacent-pair windows.
            position_ids = position_ids.clone()
            for b, times in enumerate(video_tubelet_times):
                indices = (input_ids[b] == self.base_model.config.video_token_id).nonzero().flatten()
                if times is None or not indices.numel():
                    continue
                times = torch.as_tensor(times, device=input_ids.device, dtype=torch.float32)
                if times.numel() != int(video_grid_thw[b, 0]) or not bool(torch.isfinite(times).all()):
                    raise ValueError('Video timestamp count differs from tubelet grid')
                n_patches = indices.numel() // times.numel()
                base_position = position_ids[0, b, indices[0]].clone()
                offsets = ((times-times[0])*self.base_model.config.vision_config.tokens_per_second).round().long()
                position_ids[0, b, indices] = base_position + offsets.repeat_interleave(n_patches)
                after = int(indices[-1])+1
                if after < input_ids.shape[1]:
                    shift = position_ids[:, b, indices].max()+1-position_ids[0, b, after]
                    position_ids[:, b, after:] += shift
            valid_mask = attention_mask.bool() if attention_mask is not None else torch.ones_like(input_ids, dtype=torch.bool)
            vl_model.rope_deltas = torch.stack([
                position_ids[:, b, valid_mask[b]].max()+1-valid_mask[b].sum()
                for b in range(len(input_ids))]).unsqueeze(1)
        lang_model = getattr(vl_model, 'language_model', vl_model)
        lm_outputs = lang_model(
            input_ids=None,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
        )
        hidden_states = lm_outputs.last_hidden_state
        logits = self.base_model.lm_head(hidden_states)

        # 5. Post-LLM 3-way Mechanism Attribution Head at pre-answer context boundary
        last_prompt_idx = self._resolve_prompt_last_indices(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            prompt_last_indices=prompt_last_indices,
        )
        batch_arange = torch.arange(hidden_states.shape[0], device=hidden_states.device)
        h_ctx = hidden_states[batch_arange, last_prompt_idx]  # [B, llm_dim]
        attrib_logits = self.attrib_head(h_ctx.float())       # [B, 3]
        # Context conflict depends on the actual claim, OCR, transcript, and evidence.
        for i, out in enumerate(dsva_outputs):
            if out.context_frame_features is not None:
                condition = self.dsva.context_claim_proj(h_ctx[i].float())
                out.context_tubelet_logits = self.dsva.context_time_head(
                    out.context_frame_features.float() + condition.unsqueeze(0)).squeeze(-1)

        # 6. Multi-task structured loss when training targets are supplied
        loss = None
        breakdown = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous().float()
            shift_labels = labels[:, 1:].contiguous()
            token_losses = F.cross_entropy(shift_logits.reshape(-1, shift_logits.shape[-1]),
                                           shift_labels.reshape(-1), ignore_index=-100,
                                           reduction='none').view_as(shift_labels)
            valid = shift_labels != -100
            if verdict_token_mask is None:
                verdict_loss = (token_losses * valid).sum() / valid.sum().clamp(min=1)
                explanation_loss = verdict_loss * 0
            else:
                verdict_mask = verdict_token_mask[:, 1:].to(logits.device).bool() & valid
                verdict_loss = (token_losses * verdict_mask).sum() / verdict_mask.sum().clamp(min=1)
                explanation_weights = explanation_token_weights[:, 1:].to(logits.device).float()
                explanation_mask = (explanation_weights > 0) & valid
                explanation_loss = (token_losses * explanation_weights * valid).sum() / explanation_mask.sum().clamp(min=1)
            gen_loss = verdict_loss + explanation_loss
            attrib_loss = (masked_binary_cross_entropy(attrib_logits, mechanism_targets, mechanism_weights)
                           if mechanism_targets is not None else gen_loss.new_zeros(()))

            if dsva_outputs and authentic_pixels is not None:
                orth_loss, orth_metrics = compute_orthogonality_and_invariance_loss(
                    dsva_outputs,
                    authentic_pixels.to(device=attrib_logits.device),
                )
            else:
                orth_loss = gen_loss.new_zeros(())
                orth_metrics = {'orth_cosine_sq': 0.0, 'authentic_pixel_invariance': 0.0}

            if dsva_outputs and verdict_targets is not None and mechanism_targets is not None:
                t_masks = temporal_masks if temporal_masks is not None else [None] * len(dsva_outputs)
                temp_loss = compute_temporal_localization_loss(
                    dsva_outputs,
                    verdict_targets=verdict_targets.to(device=attrib_logits.device),
                    mechanism_targets=mechanism_targets.to(device=attrib_logits.device),
                    temporal_masks=t_masks,
                    visual_targets=visual_targets,
                    mechanism_weights=mechanism_weights,
                )
            else:
                temp_loss = gen_loss.new_zeros(())

            auxiliary_losses = []
            for i, pixels in enumerate(auxiliary_video_pixels or []):
                if pixels is None:
                    continue
                with torch.no_grad():
                    aux = get_video_fn(pixels.to(inputs_embeds.device), video_grid_thw[i:i+1])
                    aux = list(aux.pooler_output if hasattr(aux, 'pooler_output') else aux)[0]
                t_i = int(video_grid_thw[i, 0])
                aux_out = self.dsva(aux.view(t_i, -1, self.dsva_config.vision_dim),
                                    pixel_residuals=auxiliary_pixel_residuals[i])
                auxiliary_losses.append(F.binary_cross_entropy_with_logits(
                    aux_out.forensic_tubelet_logits.float(),
                    auxiliary_temporal_masks[i].to(inputs_embeds.device).float()))
            if auxiliary_losses:
                temp_loss = temp_loss + torch.stack(auxiliary_losses).mean()
            loss = (
                gen_loss
                + self.lambda_attrib * attrib_loss
                + self.lambda_orth * orth_loss
                + self.lambda_temp * temp_loss
            )
            breakdown = DSVALossBreakdown(
                loss=loss,
                gen_loss=gen_loss,
                attrib_loss=attrib_loss,
                orth_loss=orth_loss,
                temp_loss=temp_loss,
                metrics={
                    'loss_total': float(loss.detach().item()),
                    'loss_gen': float(gen_loss.detach().item()),
                    'loss_verdict': float(verdict_loss.detach()),
                    'loss_explanation': float(explanation_loss.detach()),
                    'loss_attrib': float(attrib_loss.detach().item()),
                    'loss_orth': float(orth_loss.detach().item()),
                    'loss_temp': float(temp_loss.detach().item()),
                    **orth_metrics,
                },
            )

        return DSVAModelOutput(
            loss=loss,
            loss_breakdown=breakdown,
            logits=logits,
            attrib_logits=attrib_logits,
            dsva_outputs=dsva_outputs,
            past_key_values=lm_outputs.past_key_values,
        )

    @torch.no_grad()
    def generate_structured(
        self,
        batch: dict,
        tokenizer=None,
        max_new_tokens: int = 160,
        eos_token_id: int | None = None,
    ) -> list[dict]:
        """Single-prefill KV-cached greedy decoding returning 3-way attribution, temporal curves, and JSON verdict."""
        was_training = self.training
        self.eval()
        try:
            device = next(self.dsva.parameters()).device
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch.get('attention_mask')
            if attention_mask is not None:
                attention_mask = attention_mask.to(device)
            else:
                attention_mask = torch.ones_like(input_ids)

            pvv = batch.get('pixel_values_videos')
            if pvv is not None:
                pvv = pvv.to(device)
            v_thw = batch.get('video_grid_thw')
            if v_thw is not None:
                v_thw = v_thw.to(device)
            sec_ts = batch.get('second_per_grid_ts')
            if sec_ts is not None:
                sec_ts = sec_ts.to(device)
            mm_types = batch.get('mm_token_type_ids')
            if mm_types is not None:
                mm_types = mm_types.to(device)

            stop_ids: set[int] = set()
            if eos_token_id is not None:
                stop_ids.add(int(eos_token_id))
            if tokenizer is not None:
                raw_tok_eos = getattr(tokenizer, 'eos_token_id', None)
                if isinstance(raw_tok_eos, int):
                    stop_ids.add(raw_tok_eos)
                if hasattr(tokenizer, 'get_vocab'):
                    vocab = tokenizer.get_vocab()
                    if '<|im_end|>' in vocab:
                        stop_ids.add(int(vocab['<|im_end|>']))
            if not stop_ids:
                txt_cfg = getattr(self.base_model.config, 'text_config', self.base_model.config)
                raw_eos = getattr(txt_cfg, 'eos_token_id', None)
                if isinstance(raw_eos, (list, tuple)):
                    stop_ids.update(int(x) for x in raw_eos)
                elif raw_eos is not None:
                    stop_ids.add(int(raw_eos))

            p_last = batch.get('prompt_last_indices')
            if p_last is not None:
                p_last = p_last.to(device)

            # Prefill pass: computes post-LLM attrib_logits, DSVA temporal logits, and initial KV cache
            prefill = self.forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values_videos=pvv,
                video_grid_thw=v_thw,
                second_per_grid_ts=sec_ts,
                mm_token_type_ids=mm_types,
                context_pixel_values_videos=(batch['context_pixel_values_videos'].to(device)
                                             if batch.get('context_pixel_values_videos') is not None else None),
                adjacent_tubelets=batch.get('adjacent_tubelets'),
                video_tubelet_times=batch.get('video_tubelet_times'),
                pixel_residuals=batch.get('pixel_residuals'),
                overlay_masks=batch.get('overlay_masks'),
                prompt_last_indices=p_last,
                use_cache=True,
            )
            attrib_probs = torch.sigmoid(prefill.attrib_logits).cpu()  # [B, 3]
            dsva_outs = prefill.dsva_outputs
            past_kv = prefill.past_key_values

            bsz = input_ids.shape[0]
            last_idx = self._resolve_prompt_last_indices(input_ids, attention_mask, None, p_last)
            next_tokens = prefill.logits[torch.arange(bsz, device=device), last_idx].argmax(dim=-1, keepdim=True)

            generated_per_row: list[list[int]] = [[] for _ in range(bsz)]
            finished = [False] * bsz
            cur_attn = attention_mask

            for generation_step in range(max_new_tokens):
                for b in range(bsz):
                    if not finished[b]:
                        tok = int(next_tokens[b, 0].item())
                        if tok in stop_ids:
                            finished[b] = True
                        else:
                            generated_per_row[b].append(tok)
                if all(finished) or generation_step + 1 >= max_new_tokens:
                    break
                cur_attn = torch.cat([cur_attn, torch.ones((bsz, 1), device=device, dtype=cur_attn.dtype)], dim=1)
                step_out = self.forward(
                    input_ids=next_tokens,
                    attention_mask=cur_attn,
                    past_key_values=past_kv,
                    use_cache=True,
                )
                past_kv = step_out.past_key_values
                next_tokens = step_out.logits[:, -1, :].argmax(dim=-1, keepdim=True)

            results = []
            for b in range(bsz):
                gen_ids = generated_per_row[b]
                raw_text = (
                    tokenizer.decode(gen_ids, skip_special_tokens=True)
                    if tokenizer is not None
                    else ' '.join(str(t) for t in gen_ids)
                )
                probs_b = [round(float(x), 4) for x in attrib_probs[b].tolist()]
                parsed = parse_structured_prediction(raw_text, attrib_probs=probs_b)
                for_scores = (
                    [round(float(x), 4) for x in torch.sigmoid(dsva_outs[b].forensic_tubelet_logits).cpu().tolist()]
                    if b < len(dsva_outs)
                    else []
                )
                ctx_scores = (
                    [round(float(x), 4) for x in torch.sigmoid(dsva_outs[b].context_tubelet_logits).cpu().tolist()]
                    if b < len(dsva_outs)
                    else []
                )
                attn_mass = (
                    [round(float(x), 4) for x in dsva_outs[b].context_attn_mass.cpu().tolist()]
                    if b < len(dsva_outs)
                    else []
                )
                results.append({
                    'verdict': parsed['verdict'],
                    'active_mechanisms': parsed['active_mechanisms'],
                    'key_timestamps': parsed['key_timestamps'],
                    'findings': parsed['findings'],
                    'parsed_ok': parsed['parsed_ok'],
                    'parse_error': parsed['parse_error'],
                    'raw_generation': raw_text,
                    'attribution_probs': {
                        'textual': probs_b[0],
                        'visual_forensic': probs_b[1],
                        'cross_modal': probs_b[2],
                    } if self.dsva_config.enabled else {},
                    'forensic_tubelet_probs': for_scores,
                    'context_tubelet_probs': ctx_scores,
                    'context_attention_mass': attn_mass,
                })
            return results
        finally:
            self.train(was_training)

    def parameter_summary(self) -> dict:
        return trainable_parameter_summary(self)

    def save_adapter(self, output_dir: str | Path) -> Path:
        """Save lightweight DSVA + LoRA + attribution head checkpoint (~55M params, no 7B duplicate)."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        temporary = out / 'adapter_weights.tmp'
        torch.save(extract_trainable_state_dict(self), temporary)
        temporary.replace(out / 'adapter_weights.pt')
        meta = {
            'schema_version': 2,
            'preprocessing': getattr(self, 'preprocessing', {}),
            'base_model': getattr(self.base_model.config, '_name_or_path', ''),
            'base_model_revision': getattr(self.base_model.config, '_commit_hash', None),
            'dsva_config': self.dsva_config.to_dict(),
            'forensic_token_id': self.forensic_token_id,
            'context_token_id': self.context_token_id,
            'lora_rank': self.lora_rank,
            'lora_alpha': self.lora_alpha,
            'lora_dropout': self.lora_dropout,
            'lora_targets': list(self.lora_targets),
            'lambda_attrib': self.lambda_attrib,
            'lambda_orth': self.lambda_orth,
            'lambda_temp': self.lambda_temp,
            'parameter_summary': self.parameter_summary(),
        }
        from ..video.data import write_json
        write_json(out / 'dsva_config.json', meta)
        return out

    def load_adapter(self, checkpoint_dir: str | Path, strict_trainable: bool = True) -> dict:
        """Load saved DSVA + LoRA + attribution head weights into this wrapper."""
        ckpt = Path(checkpoint_dir)
        weights_path = ckpt / 'adapter_weights.pt' if ckpt.is_dir() else ckpt
        state = torch.load(weights_path, map_location='cpu', weights_only=True)
        missing, unexpected = self.load_state_dict(state, strict=False)
        if strict_trainable:
            trainable_names = {name for name, p in self.named_parameters() if p.requires_grad}
            missing_trainable = sorted(trainable_names & set(missing))
            if missing_trainable or unexpected:
                raise RuntimeError(
                    f'Checkpoint mismatch: missing_trainable={missing_trainable[:5]}, unexpected={unexpected[:5]}'
                )
        return {'loaded_tensors': len(state)}
