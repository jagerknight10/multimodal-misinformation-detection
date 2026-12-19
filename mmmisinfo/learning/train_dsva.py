"""Train DSVA with partial supervision, bounded checkpoints, and exact resumption."""

from __future__ import annotations

import inspect
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..video.data import digest, file_digest, read_rows, write_json
from .audit import audit_splits
from .banner_detector import BannerClassifier
from .dataset import DSVACollator, DSVAVideoDataset
from .dsva_adapter import DSVAConfig
from .dsva_qwen_vl import Qwen25VLWithDSVA


@dataclass
class DSVATrainConfig:
    model_name_or_path: str = 'Qwen/Qwen2.5-VL-7B-Instruct'
    model_revision: str | None = None
    output_dir: str = 'output/dsva_checkpoints'
    num_frames: int = 16
    image_size: int = 224
    adapter_dim: int = 512
    num_forensic_queries: int = 16
    num_context_queries: int = 16
    num_adapter_layers: int = 2
    num_adapter_heads: int = 8
    lora_rank: int = 16
    lora_alpha: float = 32.0
    lora_dropout: float = 0.05
    lambda_attrib: float = 0.5
    lambda_orth: float = 0.0
    lambda_temp: float = 0.3
    lambda_visual_evidence: float = 0.5
    lambda_banner_inv: float = 0.0
    splice_prob: float = 0.0
    context_dropout_prob: float = 0.0
    banner_aug_prob: float = 0.0
    banner_classifier_path: str | None = None
    max_text_tokens: int = 768
    batch_size: int = 1
    grad_accum_steps: int = 8
    epochs: int = 3
    max_steps: int | None = None
    adapter_lr: float = 2e-4
    lora_lr: float = 1e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    max_grad_norm: float = 1.0
    precision: str = 'bf16'
    log_every: int = 10
    eval_every: int = 200
    checkpoint_every: int = 200
    num_workers: int = 0
    seed: int = 42
    resume_from: str | None = None
    allow_event_overlap: bool = False
    context_encoding: str = 'pixel-mask'
    include_native_video_tokens: bool = True
    use_forensic_stream: bool = True
    use_claim_conditioning: bool = True
    use_temporal_selector: bool = False
    selector_dim: int = 256
    gradient_checkpointing: bool = True
    lora_only: bool = False
    check_gradients: bool = False


def _build_collator_for_model(model, tokenizer, max_text_tokens, include_labels):
    cfg = model.base_model.config
    use_for = model.dsva_config.enabled and model.dsva_config.use_forensic_stream
    return DSVACollator(tokenizer, int(cfg.video_token_id), int(model.forensic_token_id),
                        int(model.context_token_id), getattr(cfg, 'vision_start_token_id', None),
                        getattr(cfg, 'vision_end_token_id', None),
                        model.dsva_config.num_forensic_queries if use_for else 0,
                        model.dsva_config.num_context_queries if model.dsva_config.enabled else 0,
                        int(cfg.vision_config.spatial_merge_size), max_text_tokens, include_labels,
                        model.dsva_config.include_native_video_tokens,
                        vis_status_token_id=model.vis_status_token_id)


def _move_batch_to_device(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {k: _move_batch_to_device(v, device) for k, v in value.items()}
    if isinstance(value, list):
        return [_move_batch_to_device(v, device) for v in value]
    return value


def prepare_temporal_batch(model, tokenizer, batch, dataset, max_text_tokens=768, include_labels=True):
    """Choose source windows on the model device, then decode and collate those same windows.

    Only the small selector and the existing claim embedding lookup run before decoding.
    Selection uses a biased differentiable feature proxy during training. Raw decoding is discrete.
    """
    if 'deferred_items' not in batch:
        return batch
    if model.temporal_selector is None or not model.dsva_config.enabled:
        raise ValueError('Deferred video inputs require an enabled temporal selector')
    collator = _build_collator_for_model(model, tokenizer, max_text_tokens, include_labels)
    device = next(model.parameters()).device
    embed = model.base_model.model.get_input_embeddings()
    prepared, selections = [], []
    for deferred in batch['deferred_items']:
        scan = deferred['scan_data']
        cached_encoder = (scan.get('metadata') or {}).get('encoder') or {}
        revision = getattr(model.base_model.config, '_commit_hash', None)
        if revision and cached_encoder.get('revision') != revision:
            raise ValueError('Scan encoder revision differs from the verifier. Re-run scan-videos.')
        claim_ids = collator._encode_text(deferred['claim_text'], 96) or [collator.pad_token_id]
        with torch.no_grad():
            claim = embed(torch.tensor(claim_ids, device=device)).float().mean(dim=0).detach()
        selector_was_training = model.temporal_selector.training
        if not include_labels:
            model.temporal_selector.eval()
        try:
            max_pairs = max(1, (max(scan['source_frame_indices'])+2)//2)
            selection = model.temporal_selector(scan['features'], scan['times'], scan['unmasked_ratios'],
                                                claim, top_k=min(dataset.num_frames//2, max_pairs))
        finally:
            model.temporal_selector.train(selector_was_training)
        anchors = [scan['source_frame_indices'][j] for j in selection.selected_indices.detach().cpu().tolist()]
        item = dataset.materialize_item(deferred['dataset_index'], scan_data=scan, anchor_indices=anchors)
        item['selected_source_indices'] = anchors
        prepared.append(item)
        selections.append(selection)
    result = collator(prepared)
    result['temporal_selections'] = selections
    if not include_labels:
        result['_prepared_items'] = prepared
    return result


def preprocessing_identity(dataset):
    """Small run identity for the extra files that affect video preprocessing."""
    return {'banner_clf_sha256': getattr(getattr(dataset, 'banner_classifier', None), 'checkpoint_sha256', None),
            'scan_caches': {r['scan_cache_path']: file_digest(r['scan_cache_path'])
                            for r in dataset.records if r.get('scan_cache_path')}}


def _forward_batch(model, batch):
    keys = inspect.signature(model.forward).parameters
    return model(**{k: v for k, v in batch.items() if k in keys}, use_cache=False)


def _check_training_gradients(model, selections=()):
    """Fail a cluster smoke check if an expected training path has no finite gradient."""
    groups = {'lora': []}
    if model.dsva_config.enabled:
        groups['dsva'] = []
        if model.temporal_selector is not None:
            groups['selector'] = []
            groups['selection_scores'] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            if param.grad is not None:
                raise RuntimeError(f'Frozen parameter has a gradient: {name}')
            continue
        group = ('lora' if 'lora_' in name else 'selector' if name.startswith('temporal_selector.')
                 else 'dsva' if name.startswith('dsva.') else None)
        if group in groups and param.grad is not None:
            groups[group].append(param.grad)
    if 'selection_scores' in groups:
        for selection in selections:
            if len(selection.selected_indices) < len(selection.frame_logits) and selection.frame_logits.grad is not None:
                groups['selection_scores'].append(selection.frame_logits.grad)
    metrics = {}
    for name, gradients in groups.items():
        norm = float(torch.stack([torch.linalg.vector_norm(g.detach().float()) for g in gradients]).norm()) if gradients else 0.0
        if not math.isfinite(norm) or norm <= 0:
            raise RuntimeError(f'Gradient check failed for {name}: norm={norm}. '
                               'Selector checks need more scan candidates than selected windows.')
        metrics[f'grad_norm_{name}'] = norm
    return metrics


def _resolve_amp_context(device, precision):
    if device.type == 'cuda' and precision in ('bf16', 'bfloat16'):
        if not torch.cuda.is_bf16_supported():
            raise ValueError('This GPU does not support bf16; select fp16 or fp32')
        return torch.autocast('cuda', dtype=torch.bfloat16), None
    if device.type == 'cuda' and precision in ('fp16', 'float16'):
        return torch.autocast('cuda', dtype=torch.float16), torch.amp.GradScaler('cuda')
    return torch.autocast(device.type, enabled=False), None


@torch.no_grad()
def evaluate_validation_loss(model, val_loader, device, precision='fp32', tokenizer=None, max_text_tokens=768):
    was_training = model.training
    model.eval()
    totals, count, correct, known_count = {}, 0, 0, 0
    try:
        for batch in val_loader:
            batch = _move_batch_to_device(batch, device)
            context, _ = _resolve_amp_context(device, precision)
            with context:
                batch = prepare_temporal_batch(model, tokenizer, batch, val_loader.dataset, max_text_tokens, True)
                batch = _move_batch_to_device(batch, device)
                out = _forward_batch(model, batch)
            n = len(batch['input_ids'])
            count += n
            for key, val in out.loss_breakdown.metrics.items():
                totals[key] = totals.get(key, 0.0) + val*n
            targets = batch['mechanism_targets']
            known = ((targets == 0) | (targets == 1)) & (batch['mechanism_weights'] == 1)
            correct += int((((out.attrib_logits.sigmoid() >= .5) == (targets >= .5)) & known).sum())
            known_count += int(known.sum())
        return {**{f'val_{k}': v/max(count, 1) for k, v in totals.items()},
                'val_attrib_label_acc': correct/known_count if known_count else None,
                'val_attrib_known_labels': known_count, 'val_examples': count}
    finally:
        model.train(was_training)


def _save_training_state(model, folder, optimizer, scheduler, scaler, config,
                         epoch, next_batch, opt_step, best_val, data_hash):
    folder = Path(model.save_adapter(folder))
    np_state = np.random.get_state()
    state = {'adapter_sha256': file_digest(folder/'adapter_weights.pt'), 'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
             'scaler': scaler.state_dict() if scaler else None,
             'torch_rng': torch.get_rng_state(), 'python_rng': random.getstate(),
             'numpy_rng': (np_state[0], np_state[1].tolist(), *np_state[2:]),
             'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
             'epoch': epoch, 'next_batch': next_batch, 'opt_step': opt_step,
             'best_val': best_val, 'config': asdict(config), 'data_hash': data_hash}
    temporary = folder/'training_state.tmp'
    torch.save(state, temporary)
    temporary.replace(folder/'training_state.pt')


def train_dsva_loop(model, tokenizer, train_dataset, val_dataset, config):
    if not len(train_dataset):
        raise ValueError('Training dataset is empty')
    if min(config.batch_size, config.grad_accum_steps, config.epochs) < 1:
        raise ValueError('batch size, accumulation steps, and epochs must be positive')
    if config.max_steps is not None and config.max_steps < 1:
        raise ValueError('max_steps must be positive')
    splits = {'train': train_dataset.records}
    if val_dataset is not None:
        splits['val'] = val_dataset.records
    split_report = audit_splits(splits, config.allow_event_overlap)
    devices = {p.device for p in model.parameters()}
    if len(devices) != 1 or next(iter(devices)).type == 'meta':
        raise ValueError('Training requires the model on one explicit device; automatic inference offload is unsupported')
    device = next(iter(devices))
    random.seed(config.seed); np.random.seed(config.seed); torch.manual_seed(config.seed)
    out_dir = Path(config.output_dir)
    if (out_dir/'train_config.json').exists() and not config.resume_from:
        raise ValueError('Output contains a previous run; use resume_from or another directory')
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir/'train_config.json', asdict(config))
    write_json(out_dir/'split_audit.json', split_report)
    if config.gradient_checkpointing:
        language = getattr(model.base_model.model, 'language_model', model.base_model.model)
        if hasattr(language, 'gradient_checkpointing_enable'):
            language.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    collator = _build_collator_for_model(model, tokenizer, config.max_text_tokens, True)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, collate_fn=collator,
                            generator=torch.Generator().manual_seed(config.seed+1)) if val_dataset is not None and len(val_dataset) else None
    adapter, lora = [], []
    for name, param in model.named_parameters():
        if param.requires_grad:
            (lora if 'lora_' in name else adapter).append(param)
    optimizer = torch.optim.AdamW([{'params': adapter, 'lr': config.adapter_lr},
                                  {'params': lora, 'lr': config.lora_lr}], weight_decay=config.weight_decay)
    micro_batches = math.ceil(len(train_dataset)/config.batch_size)
    potential_steps = math.ceil(micro_batches/config.grad_accum_steps)*config.epochs
    total_steps = min(config.max_steps or potential_steps, potential_steps)
    warmup = round(total_steps*config.warmup_ratio)
    def lr_factor(step):
        if step < warmup:
            return (step+1)/max(warmup, 1)
        progress = min(1, (step-warmup)/max(total_steps-warmup, 1))
        return .1+.9*.5*(1+math.cos(math.pi*progress))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    _, scaler = _resolve_amp_context(device, config.precision)
    start_epoch = start_batch = opt_step = 0
    best = float('inf')
    data_hash = digest({'manifests': split_report['manifest_hashes'],
                        'train_preprocessing': preprocessing_identity(train_dataset),
                        'val_preprocessing': preprocessing_identity(val_dataset) if val_dataset is not None else None})
    if config.resume_from:
        state = torch.load(Path(config.resume_from)/'training_state.pt', map_location='cpu', weights_only=True)
        ignored = {'output_dir', 'resume_from', 'log_every', 'checkpoint_every', 'check_gradients'}
        if state['data_hash'] != data_hash or any(v != state['config'].get(k) for k, v in asdict(config).items() if k not in ignored):
            raise ValueError('Resume configuration or data differs from the checkpoint')
        if file_digest(Path(config.resume_from)/'adapter_weights.pt') != state['adapter_sha256']:
            raise ValueError('Checkpoint weights and training state differ; use another complete checkpoint')
        model.load_adapter(config.resume_from)
        optimizer.load_state_dict(state['optimizer']); scheduler.load_state_dict(state['scheduler'])
        if scaler is not None and state['scaler']:
            scaler.load_state_dict(state['scaler'])
        torch.set_rng_state(state['torch_rng']); random.setstate(state['python_rng'])
        np_rng = state['numpy_rng']; np.random.set_state((np_rng[0], np.array(np_rng[1], dtype=np.uint32), *np_rng[2:]))
        if state['cuda_rng'] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state['cuda_rng'])
        start_epoch, start_batch, opt_step, best = state['epoch'], state['next_batch'], state['opt_step'], state['best_val']
    model.preprocessing = {'num_frames': config.num_frames, 'image_size': config.image_size,
                           'max_text_tokens': config.max_text_tokens,
                           'banner_clf_sha256': getattr(getattr(train_dataset, 'banner_classifier', None), 'checkpoint_sha256', None),
                           'scan_version': 2, 'native_video_view': 'clean' if model.dsva_config.enabled else 'original'}
    model.train(); optimizer.zero_grad(set_to_none=True)
    start_time = time.monotonic()
    metrics_log = out_dir/'train_metrics.jsonl'
    cursor_epoch, cursor_batch = start_epoch, start_batch
    for epoch in range(start_epoch, config.epochs):
        if opt_step >= total_steps:
            break
        train_dataset.set_epoch(epoch)
        loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True,
                            num_workers=config.num_workers, collate_fn=collator,
                            generator=torch.Generator().manual_seed(config.seed+epoch))
        for batch_index, batch in enumerate(loader):
            if epoch == start_epoch and batch_index < start_batch:
                continue
            batch = _move_batch_to_device(batch, device)
            # A short final accumulation window uses its actual number of micro-batches.
            group_start = (batch_index//config.grad_accum_steps)*config.grad_accum_steps
            accumulation = min(config.grad_accum_steps, len(loader)-group_start)
            context, _ = _resolve_amp_context(device, config.precision)
            with context:
                batch = prepare_temporal_batch(model, tokenizer, batch, train_dataset, config.max_text_tokens, True)
                batch = _move_batch_to_device(batch, device)
                if config.check_gradients:
                    for selection in batch.get('temporal_selections', []):
                        selection.frame_logits.retain_grad()
                output = _forward_batch(model, batch)
                group_examples = min(len(train_dataset)-group_start*config.batch_size, config.grad_accum_steps*config.batch_size)
                loss = output.loss * len(batch['input_ids'])/group_examples
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError('Non-finite training loss')
            (scaler.scale(loss) if scaler else loss).backward()
            boundary = (batch_index+1)%config.grad_accum_steps == 0 or batch_index+1 == len(loader)
            if not boundary:
                continue
            if scaler:
                scaler.unscale_(optimizer)
            gradient_metrics = _check_training_gradients(model, batch.get('temporal_selections', [])) if config.check_gradients else {}
            norm = torch.nn.utils.clip_grad_norm_(adapter+lora, config.max_grad_norm, error_if_nonfinite=scaler is None)
            if scaler:
                old_scale = scaler.get_scale(); scaler.step(optimizer); scaler.update()
                stepped = scaler.get_scale() >= old_scale
            else:
                optimizer.step(); stepped = True
            optimizer.zero_grad(set_to_none=True)
            if stepped:
                scheduler.step(); opt_step += 1
            if not stepped:
                continue
            cursor_epoch, cursor_batch = (epoch+1, 0) if batch_index+1 == len(loader) else (epoch, batch_index+1)
            if opt_step == 1 or opt_step%max(config.log_every, 1) == 0:
                entry = {'step': opt_step, 'epoch': epoch+1, 'grad_norm': float(norm),
                         'elapsed_sec': time.monotonic()-start_time, **gradient_metrics, **output.loss_breakdown.metrics}
                with metrics_log.open('a') as stream:
                    stream.write(json.dumps(entry)+'\n')
            if val_loader is not None and opt_step%max(config.eval_every, 1) == 0:
                stats = evaluate_validation_loss(model, val_loader, device, config.precision, tokenizer, config.max_text_tokens)
                with metrics_log.open('a') as stream:
                    stream.write(json.dumps({'step': opt_step, **stats})+'\n')
                if stats['val_loss_total'] < best:
                    best = stats['val_loss_total']
                    _save_training_state(model, out_dir/'best', optimizer, scheduler, scaler, config,
                                         cursor_epoch, cursor_batch, opt_step, best, data_hash)
            if opt_step%max(config.checkpoint_every, 1) == 0:
                _save_training_state(model, out_dir/'last', optimizer, scheduler, scaler, config,
                                     cursor_epoch, cursor_batch, opt_step, best, data_hash)
            if opt_step >= total_steps:
                break
    final_val = evaluate_validation_loss(model, val_loader, device, config.precision, tokenizer, config.max_text_tokens) if val_loader is not None else None
    if final_val and final_val['val_loss_total'] <= best:
        best = final_val['val_loss_total']
        _save_training_state(model, out_dir/'best', optimizer, scheduler, scaler, config,
                             cursor_epoch, cursor_batch, opt_step, best, data_hash)
    _save_training_state(model, out_dir/'final', optimizer, scheduler, scaler, config,
                         cursor_epoch, cursor_batch, opt_step, best, data_hash)
    summary = {'completed_steps': opt_step, 'train_examples': len(train_dataset),
               'val_examples': len(val_dataset) if val_dataset is not None else 0,
               'best_val_loss': best if math.isfinite(best) else None, 'final_val_metrics': final_val,
               'final_checkpoint': str(out_dir/'final'), 'parameter_summary': model.parameter_summary(),
               'gradient_checks_enabled': config.check_gradients,
               'elapsed_sec': time.monotonic()-start_time,
               'peak_gpu_bytes': torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None}
    write_json(out_dir/'train_summary.json', summary)
    return summary


def run_training_from_manifests(train_manifest, val_manifest, config):
    manifests = {'train': read_rows(train_manifest)}
    if val_manifest:
        manifests['val'] = read_rows(val_manifest)
    audit_splits(manifests, config.allow_event_overlap)  # Fail before loading 7B weights.
    random.seed(config.seed); np.random.seed(config.seed); torch.manual_seed(config.seed)
    dsva = DSVAConfig(adapter_dim=config.adapter_dim, num_forensic_queries=config.num_forensic_queries,
                      num_context_queries=config.num_context_queries, num_layers=config.num_adapter_layers,
                      num_heads=config.num_adapter_heads, context_encoding=config.context_encoding, enabled=not config.lora_only,
                      include_native_video_tokens=config.include_native_video_tokens,
                      use_forensic_stream=config.use_forensic_stream,
                      use_claim_conditioning=config.use_claim_conditioning,
                      use_temporal_selector=config.use_temporal_selector,
                      selector_dim=config.selector_dim)
    dtype = torch.bfloat16 if config.precision == 'bf16' and torch.cuda.is_available() else (
        torch.float16 if config.precision == 'fp16' and torch.cuda.is_available() else torch.float32)
    model, processor = Qwen25VLWithDSVA.from_pretrained(config.model_name_or_path, dsva_config=dsva,
        torch_dtype=dtype, revision=config.model_revision, device_map={'': 'cuda:0'} if torch.cuda.is_available() else None,
        lora_rank=config.lora_rank, lora_alpha=config.lora_alpha, lora_dropout=config.lora_dropout,
        lambda_attrib=config.lambda_attrib, lambda_orth=config.lambda_orth, lambda_temp=config.lambda_temp,
        lambda_visual_evidence=config.lambda_visual_evidence, lambda_banner_inv=config.lambda_banner_inv)
    banner_clf = BannerClassifier.load(config.banner_classifier_path) if config.banner_classifier_path else None
    vision = model.base_model.config.vision_config
    options = dict(num_frames=config.num_frames, target_hw=(config.image_size, config.image_size),
                   patch_size=vision.patch_size, temporal_patch_size=vision.temporal_patch_size,
                   merge_size=vision.spatial_merge_size, seed=config.seed, banner_classifier=banner_clf,
                   use_temporal_selector=config.use_temporal_selector and not config.lora_only)
    train = DSVAVideoDataset(manifests['train'], is_train=True, splice_prob=config.splice_prob,
                             context_dropout_prob=config.context_dropout_prob,
                             banner_aug_prob=config.banner_aug_prob, **options)
    val = DSVAVideoDataset(manifests['val'], **options) if 'val' in manifests else None
    processor.save_pretrained(Path(config.output_dir)/'processor')
    return train_dsva_loop(model, processor, train, val, config)
