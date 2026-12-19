"""Two trainable visual summary streams with explicit masking and partial supervision.

Forensic tokens describe visual evidence; context tokens describe overlay-masked
features. Orthogonality is an optional regularizer, not proof of independence.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DSVAConfig:
    vision_dim: int = 3584
    adapter_dim: int = 512
    llm_dim: int = 3584
    num_forensic_queries: int = 16
    num_context_queries: int = 16
    num_layers: int = 2
    num_heads: int = 8
    pixel_residual_dim: int = 4
    max_tubelets: int = 64
    ffn_multiplier: int = 4
    dropout: float = 0.1
    mask_penalty: float = 1e4
    enabled: bool = True
    context_encoding: str = 'pixel-mask'
    include_native_video_tokens: bool = True
    use_forensic_stream: bool = True
    use_claim_conditioning: bool = True
    use_temporal_selector: bool = False
    selector_dim: int = 256

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class DSVAOutputs:
    forensic_llm_tokens: torch.Tensor       # [K_f, llm_dim]
    context_llm_tokens: torch.Tensor        # [K_c, llm_dim]
    forensic_pooled: torch.Tensor           # [adapter_dim]
    context_pooled: torch.Tensor            # [adapter_dim]
    forensic_tubelet_logits: torch.Tensor   # [T]
    context_tubelet_logits: torch.Tensor    # [T]
    context_attn_mass: torch.Tensor         # [T]
    context_frame_features: torch.Tensor | None = None  # [T, 2 * adapter_dim]


class MaskedCrossAttentionBlock(nn.Module):
    """Transformer block with self-attention over learnable queries and masked cross-attention over patch tokens."""

    def __init__(self, dim: int, num_heads: int, ffn_multiplier: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f'adapter_dim ({dim}) must be divisible by num_heads ({num_heads})')
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.self_norm = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)

        self.cross_q_norm = nn.LayerNorm(dim)
        self.cross_kv_norm = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(dropout)

        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * ffn_multiplier),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * ffn_multiplier, dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        queries: torch.Tensor,
        kv_tokens: torch.Tensor,
        additive_kv_bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run query self-attention + masked cross-attention + FFN.

        Args:
            queries: [B, K, D]
            kv_tokens: [B, S, D]
            additive_kv_bias: Optional [B, S] non-positive bias subtracted from masked KV positions.
        Returns:
            updated_queries: [B, K, D]
            mean_attn_weights: [B, K, S] averaged across heads.
        """
        q_norm = self.self_norm(queries)
        sa_out, _ = self.self_attn(q_norm, q_norm, q_norm, need_weights=False)
        queries = queries + sa_out

        bsz, num_q, _ = queries.shape
        seq_len = kv_tokens.shape[1]
        qn = self.cross_q_norm(queries)
        kvn = self.cross_kv_norm(kv_tokens)

        q = self.q_proj(qn).view(bsz, num_q, self.num_heads, self.head_dim).transpose(1, 2)   # [B, H, K, Dh]
        k = self.k_proj(kvn).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)  # [B, H, S, Dh]
        v = self.v_proj(kvn).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)  # [B, H, S, Dh]

        logits = torch.matmul(q.float(), k.float().transpose(-2, -1)) * self.scale  # [B, H, K, S] in fp32
        if additive_kv_bias is not None:
            logits = logits + additive_kv_bias.float().unsqueeze(1).unsqueeze(2)
        weights = torch.softmax(logits, dim=-1)
        weights_dropped = self.attn_drop(weights).to(v.dtype)

        attended = torch.matmul(weights_dropped, v)  # [B, H, K, Dh]
        attended = attended.transpose(1, 2).contiguous().view(bsz, num_q, self.dim)
        queries = queries + self.out_proj(attended)
        queries = queries + self.ffn(self.ffn_norm(queries))
        return queries, weights.mean(dim=1)


class DSVAAdapter(nn.Module):
    """Dual-stream visual adapter; the wrapper selects the context encoding mode."""

    def __init__(self, config: DSVAConfig) -> None:
        super().__init__()
        self.config = config
        d = config.adapter_dim

        # Shared temporal tubelet positional embeddings
        self.time_embed = nn.Embedding(config.max_tubelets, d)

        # Stream A: Forensic input projection ([F_t || Delta F_t || delta_t^pix] -> d)
        forensic_in_dim = 2 * config.vision_dim + config.pixel_residual_dim
        self.forensic_in_proj = nn.Sequential(
            nn.Linear(forensic_in_dim, d),
            nn.GELU(),
            nn.LayerNorm(d),
        )
        self.forensic_queries = nn.Parameter(torch.randn(1, config.num_forensic_queries, d) * 0.02)
        self.forensic_blocks = nn.ModuleList([
            MaskedCrossAttentionBlock(d, config.num_heads, config.ffn_multiplier, config.dropout)
            for _ in range(config.num_layers)
        ])
        self.forensic_out_proj = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, config.llm_dim),
        )
        # Per-tubelet forensic anomaly scorer (operates on mean+max spatial pool of H_t^for)
        self.forensic_time_head = nn.Sequential(
            nn.Linear(2 * d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 1),
        )

        # Stream B: Clean-scene context input projection (F_t -> d) with overlay masking
        self.context_in_proj = nn.Sequential(
            nn.Linear(config.vision_dim, d),
            nn.GELU(),
            nn.LayerNorm(d),
        )
        self.context_queries = nn.Parameter(torch.randn(1, config.num_context_queries, d) * 0.02)
        # Claim-conditioned query modulation BEFORE pooling the banner-masked clean scene
        self.claim_query_proj = nn.Linear(config.llm_dim, d)
        nn.init.zeros_(self.claim_query_proj.weight)
        nn.init.zeros_(self.claim_query_proj.bias)
        self.context_blocks = nn.ModuleList([
            MaskedCrossAttentionBlock(d, config.num_heads, config.ffn_multiplier, config.dropout)
            for _ in range(config.num_layers)
        ])
        self.context_out_proj = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, config.llm_dim),
        )
        # Per-tubelet clean-scene salience/conflict scorer
        self.context_claim_proj = nn.Linear(config.llm_dim, 2 * d)
        self.context_time_head = nn.Sequential(
            nn.Linear(2 * d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 1),
        )

        if not config.use_forensic_stream:
            for mod in (self.forensic_in_proj, self.forensic_blocks, self.forensic_out_proj, self.forensic_time_head):
                mod.requires_grad_(False)
            self.forensic_queries.requires_grad = False

    def forward(
        self,
        tubelet_features: torch.Tensor,
        pixel_residuals: torch.Tensor | None = None,
        overlay_mask: torch.Tensor | None = None,
        context_features: torch.Tensor | None = None,
        adjacent_tubelets: torch.Tensor | None = None,
        claim_embed: torch.Tensor | None = None,
        window_gates: torch.Tensor | None = None,
    ) -> DSVAOutputs:
        """Process unpacked single-video tubelet features.

        Args:
            tubelet_features: [T, N_p, vision_dim] from frozen Video-ViT.
            pixel_residuals: Optional [T, N_p, pixel_residual_dim] sub-tubelet pixel residuals.
            overlay_mask: Optional [T, N_p] float mask in [0, 1] marking screen-locked graphic banners.
            context_features: Optional [T, N_p, vision_dim] separately encoded pixel-masked features.
            adjacent_tubelets: Optional [T] boolean/float mask for adjacent tubelet differences.
            claim_embed: Optional [llm_dim] pooled claim embedding conditioning Stream B queries before pooling.
            window_gates: Optional [T] straight-through temporal selector weights (forward=1.0, backward=dL/dw).
        """
        if tubelet_features.ndim != 3:
            raise ValueError(f'Expected [T, N_p, vision_dim], got {tuple(tubelet_features.shape)}')
        t_len, n_patches, _ = tubelet_features.shape
        device = tubelet_features.device
        param_dtype = self.context_queries.dtype
        feats = tubelet_features.to(param_dtype)

        # Temporal index embeddings clamped cleanly to max_tubelets - 1
        t_idx = torch.arange(t_len, device=device).clamp(max=self.config.max_tubelets - 1)
        t_emb = self.time_embed(t_idx).unsqueeze(1)  # [T, 1, d]

        # --- Stream A: Optional Spatiotemporal Forensic Stream ---
        if self.config.use_forensic_stream:
            if pixel_residuals is None:
                pix = torch.zeros(
                    (t_len, n_patches, self.config.pixel_residual_dim),
                    device=device,
                    dtype=param_dtype,
                )
            else:
                pix = pixel_residuals.to(device=device, dtype=param_dtype)
            delta_feats = torch.zeros_like(feats)
            if t_len > 1:
                delta_feats[1:] = feats[1:] - feats[:-1]
            if adjacent_tubelets is not None:
                delta_feats = delta_feats * adjacent_tubelets.to(device=device, dtype=param_dtype)[:, None, None]
            for_in = torch.cat([feats, delta_feats, pix], dim=-1)  # [T, N_p, 2*vision_dim + pix_dim]
            h_for = self.forensic_in_proj(for_in) + t_emb           # [T, N_p, d]

            for_mean = h_for.mean(dim=1)
            for_max = h_for.max(dim=1).values
            forensic_tubelet_logits = self.forensic_time_head(
                torch.cat([for_mean, for_max], dim=-1)
            ).squeeze(-1)  # [T]

            kv_for = h_for.reshape(1, t_len * n_patches, self.config.adapter_dim)
            q_for = self.forensic_queries
            for block in self.forensic_blocks:
                q_for, _ = block(q_for, kv_for, additive_kv_bias=None)
            u_for = q_for.squeeze(0)                     # [K_f, d]
            z_for = self.forensic_out_proj(u_for)        # [K_f, llm_dim]
        else:
            u_for = torch.zeros((0, self.config.adapter_dim), device=device, dtype=param_dtype)
            z_for = torch.zeros((0, self.config.llm_dim), device=device, dtype=param_dtype)
            forensic_tubelet_logits = torch.zeros((t_len,), device=device, dtype=param_dtype)

        # --- Stream B: Claim-Conditioned, Banner-Masked Clean-Scene Stream ---
        ctx_feats = feats if context_features is None else context_features.to(device=device, dtype=param_dtype)
        h_ctx = self.context_in_proj(ctx_feats) + t_emb  # [T, N_p, d]
        if window_gates is not None:
            gates = window_gates.to(device=device, dtype=param_dtype)
            if gates.numel() == t_len:
                h_ctx = h_ctx * gates[:, None, None]
        if overlay_mask is not None:
            mask = overlay_mask.to(device=device, dtype=param_dtype).clamp(0.0, 1.0)
            additive_bias = (-self.config.mask_penalty * mask).reshape(1, t_len * n_patches)
            unmasked_weight = (1.0 - mask).unsqueeze(-1)
        else:
            additive_bias = None
            unmasked_weight = torch.ones((t_len, n_patches, 1), device=device, dtype=param_dtype)

        if overlay_mask is not None:
            # Zero masked values as well as their attention. An entirely hidden scene is empty.
            h_ctx = h_ctx * unmasked_weight
        kv_ctx = h_ctx.reshape(1, t_len * n_patches, self.config.adapter_dim)
        q_ctx = self.context_queries
        if self.config.use_claim_conditioning and claim_embed is not None:
            c_mod = self.claim_query_proj(claim_embed.to(device=device, dtype=param_dtype))
            q_ctx = q_ctx + c_mod.view(1, 1, self.config.adapter_dim)
        last_attn = None
        for block in self.context_blocks:
            q_ctx, last_attn = block(q_ctx, kv_ctx, additive_kv_bias=additive_bias)
        u_ctx = q_ctx.squeeze(0)                     # [K_c, d]
        z_ctx = self.context_out_proj(u_ctx)         # [K_c, llm_dim]

        # Per-tubelet clean-scene salience/conflict logits + cross-attention temporal mass
        weighted_ctx = h_ctx * unmasked_weight
        denom = unmasked_weight.sum(dim=1).clamp(min=1.0)
        ctx_mean = weighted_ctx.sum(dim=1) / denom
        ctx_max = h_ctx.masked_fill(unmasked_weight == 0, torch.finfo(h_ctx.dtype).min).max(dim=1).values
        ctx_max = torch.where(unmasked_weight.sum(dim=1) > 0, ctx_max, torch.zeros_like(ctx_max))
        context_tubelet_logits = self.context_time_head(
            torch.cat([ctx_mean, ctx_max], dim=-1)
        ).squeeze(-1)  # [T]

        attn_per_tubelet = last_attn.squeeze(0).view(self.config.num_context_queries, t_len, n_patches)
        context_attn_mass = attn_per_tubelet.sum(dim=-1).mean(dim=0)  # [T], sums to 1.0

        forensic_pooled = u_for.mean(dim=0) if u_for.numel() else torch.zeros((self.config.adapter_dim,), device=device, dtype=param_dtype)
        return DSVAOutputs(
            forensic_llm_tokens=z_for,
            context_llm_tokens=z_ctx,
            forensic_pooled=forensic_pooled,
            context_pooled=u_ctx.mean(dim=0),
            forensic_tubelet_logits=forensic_tubelet_logits,
            context_tubelet_logits=context_tubelet_logits,
            context_attn_mass=context_attn_mass,
            context_frame_features=torch.cat([ctx_mean, ctx_max], dim=-1),
        )


def compute_orthogonality_and_invariance_loss(outputs_batch, authentic_pixels_flags=None):
    """Orthogonality regularization only; provenance is supervised independently below."""
    terms = []
    for out in outputs_batch:
        uf = F.normalize(out.forensic_pooled.float(), p=2, dim=0, eps=1e-6)
        uc = F.normalize(out.context_pooled.float(), p=2, dim=0, eps=1e-6)
        terms.append((uf * uc).sum().pow(2))
    loss = torch.stack(terms).mean()
    return loss, {'orth_cosine_sq': float(loss.detach()), 'authentic_pixel_invariance': 0.0}


def masked_binary_cross_entropy(logits, targets, weights=None):
    """Unknown (-1/non-finite) labels have no gradient; reliability scales known labels."""
    targets = targets.to(device=logits.device, dtype=torch.float32)
    known = torch.isfinite(targets) & (targets >= 0) & (targets <= 1)
    reliability = torch.ones_like(targets) if weights is None else weights.to(logits.device).float()
    known = known & (reliability > 0)
    element_loss = F.binary_cross_entropy_with_logits(logits.float(), targets.nan_to_num().clamp(0, 1), reduction='none')
    return (element_loss * reliability.clamp(0, 1) * known).sum() / known.sum().clamp(min=1)


def compute_temporal_localization_loss(outputs_batch, verdict_targets, mechanism_targets,
                                       temporal_masks, top_k_ratio=0.25, visual_targets=None,
                                       mechanism_weights=None):
    """Supervise each visual curve using its own labels, never the overall verdict."""
    losses = []
    zero = sum((o.forensic_tubelet_logits.sum() + o.context_tubelet_logits.sum()) * 0
               for o in outputs_batch)
    for i, out in enumerate(outputs_batch):
        masks = temporal_masks[i]
        if isinstance(masks, torch.Tensor):
            # Legacy exact masks are usable only with an explicit relevant mechanism.
            masks = {'visual': masks} if float(mechanism_targets[i, 1]) == 1 else {}
        masks = masks or {}
        for name, logits, target, weight in (
            ('visual', out.forensic_tubelet_logits,
             visual_targets[i] if visual_targets is not None else -1.0, 1.0),
            ('context', out.context_tubelet_logits, mechanism_targets[i, 2],
             mechanism_weights[i, 2] if mechanism_weights is not None else 1.0),
        ):
            logits = logits.float()
            mask = masks.get(name)
            if mask is not None:
                if mask.numel() != logits.numel():
                    raise ValueError('Temporal mask length differs from sampled tubelets')
                losses.append(F.binary_cross_entropy_with_logits(logits, mask.to(logits.device).float()))
            elif 0 <= float(target) <= 1 and float(weight) > 0:
                if name == 'context':
                    # A video-level mismatch can be visually unsupported. It supplies no
                    # positive or negative interval target for the selected windows.
                    continue
                k = max(1, min(logits.numel(), round(logits.numel() * top_k_ratio)))
                losses.append(float(weight) * F.binary_cross_entropy_with_logits(
                    logits.topk(k).values.mean(), logits.new_tensor(float(target))))
    return zero + (torch.stack(losses).mean() if losses else 0.0)
