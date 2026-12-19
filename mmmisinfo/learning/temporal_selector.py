"""Banner-free 1 fps full-clip scan cache and differentiable claim-conditioned temporal selector.

For videos of any length (including 5+ minute clips):
  - Caches compact fp16 frame vectors on overlay-masked frames (300 x 3584 is about 2.1 MB/video)
    plus exact timestamps and unmasked visibility ratios, never writing 300 JPEGs to disk.
  - Selects source anchors before decoding the verifier's adjacent-frame windows.
  - Uses a biased soft-feature proxy during training. Raw video decoding remains discrete.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .banner_detector import BannerClassifier, classify_ocr_boxes, extract_native_ocr_boxes
from .overlay_mask import OCRBox, rasterize_overlay_masks
from ..video.data import file_digest, digest


@lru_cache(maxsize=32768)
def _cached_media_digest(path, size, modified_ns):
    return file_digest(path)


def media_digest(path):
    """Rehash a source when its size or modification time changes within this process."""
    resolved = Path(path).resolve()
    stat = resolved.stat()
    return _cached_media_digest(str(resolved), stat.st_size, stat.st_mtime_ns)


@dataclass
class TemporalSelection:
    frame_logits: torch.Tensor       # [N]
    null_logit: torch.Tensor         # [] scalar
    frame_probs: torch.Tensor        # [N] relevance distribution over scan frames
    null_prob: torch.Tensor          # [] scalar
    selected_indices: torch.Tensor   # [K] sorted ascending
    st_gates: torch.Tensor           # [K] straight-through forward=1.0, backward=d(rel_w*K)
    soft_weights: torch.Tensor | None = None  # [K, N] proxy for the same selected candidates


class ClaimTemporalSelector(nn.Module):
    """Lightweight claim-conditioned selector over banner-free 1 fps cached scan vectors."""

    def __init__(
        self,
        scan_dim: int = 3584,
        llm_dim: int = 3584,
        selector_dim: int = 256,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.scan_dim = int(scan_dim)
        self.llm_dim = int(llm_dim)
        self.selector_dim = int(selector_dim)
        self.num_heads = int(num_heads)
        self.num_layers = int(num_layers)

        # Input per scanned frame: [scan_features || rel_time || unmasked_ratio]
        self.frame_proj = nn.Sequential(
            nn.Linear(scan_dim + 2, selector_dim),
            nn.GELU(),
            nn.LayerNorm(selector_dim),
        )
        self.claim_proj = nn.Sequential(
            nn.Linear(llm_dim, selector_dim),
            nn.GELU(),
            nn.LayerNorm(selector_dim),
        )
        # Auxiliary unsupported-content token. It does not suppress frame selection.
        self.null_token = nn.Parameter(torch.randn(1, 1, selector_dim) * 0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=selector_dim,
            nhead=num_heads,
            dim_feedforward=selector_dim * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True,
        )
        self.temporal_encoder = nn.TransformerEncoder(
            enc_layer, num_layers=num_layers, enable_nested_tensor=False
        )
        self.score_head = nn.Sequential(
            nn.LayerNorm(selector_dim * 2),
            nn.Linear(selector_dim * 2, selector_dim),
            nn.GELU(),
            nn.Linear(selector_dim, 1),
        )

    def forward(
        self,
        scan_features: torch.Tensor,
        scan_times: torch.Tensor,
        unmasked_ratios: torch.Tensor,
        claim_embed: torch.Tensor,
        top_k: int = 8,
        gumbel_tau: float = 1.0,
    ) -> TemporalSelection:
        """Score every scanned timestamp against the claim and select Top-K indices with ST gates.

        Args:
            scan_features: [N, scan_dim] banner-free cached frame embeddings.
            scan_times: [N] timestamps in seconds.
            unmasked_ratios: [N] fraction of unmasked scene area in [0, 1] per frame.
            claim_embed: [llm_dim] pooled claim embedding.
            top_k: Number of temporal windows K to select.
        """
        if scan_features.ndim != 2:
            raise ValueError(f'Expected scan_features [N, scan_dim], got {tuple(scan_features.shape)}')
        n_frames = scan_features.shape[0]
        if n_frames == 0:
            raise ValueError('Temporal selection requires at least one scan frame')
        device = self.null_token.device
        dtype = self.null_token.dtype

        feats = scan_features.to(device=device, dtype=dtype)
        times = scan_times.to(device=device, dtype=dtype)
        max_t = times.max().clamp(min=1e-4)
        rel_times = (times / max_t).clamp(0.0, 1.0).unsqueeze(-1)
        vis_ratios = unmasked_ratios.to(device=device, dtype=dtype).clamp(0.0, 1.0).unsqueeze(-1)

        frame_tokens = self.frame_proj(torch.cat([feats, rel_times, vis_ratios], dim=-1)).unsqueeze(0)  # [1, N, D]
        claim_vec = self.claim_proj(claim_embed.to(device=device, dtype=dtype)).view(1, 1, self.selector_dim)

        # Condition all frames + null token on the claim before temporal self-attention
        tokens = torch.cat([frame_tokens, self.null_token], dim=1)  # [1, N+1, D]
        encoded = self.temporal_encoder(tokens + claim_vec)         # [1, N+1, D]

        claim_expanded = claim_vec.expand(-1, n_frames + 1, -1)
        all_logits = self.score_head(torch.cat([encoded, claim_expanded], dim=-1)).squeeze(0).squeeze(-1)  # [N+1]
        frame_logits = all_logits[:n_frames]
        null_logit = all_logits[n_frames]

        frame_probs = torch.softmax(frame_logits.float(), dim=0)
        # The same independent binary probability is used in supervision and reporting.
        null_prob = torch.sigmoid(null_logit.float())

        k = min(max(1, int(top_k)), n_frames)
        if self.training and gumbel_tau > 0.0:
            u = torch.rand_like(frame_logits.float()).clamp(1e-6, 1.0 - 1e-6)
            gumbel = -torch.log(-torch.log(u))
            selection_scores = frame_logits.float() + gumbel
        else:
            selection_scores = frame_logits.float()

        raw_idx = torch.topk(selection_scores, k=k, dim=0).indices
        selected_indices = torch.sort(raw_idx).values  # chronological order

        available = torch.zeros_like(frame_logits, dtype=torch.float32)
        rows = []
        for picked in raw_idx:
            rows.append(torch.softmax((selection_scores + available) / max(float(gumbel_tau), 0.1), dim=0))
            available = available.clone()
            available[picked] = -1e4
        soft_weights = torch.stack(rows)[torch.argsort(raw_idx)]

        # Retained for older component callers. The verifier uses soft_weights as a feature
        # proxy tied to the same decoded candidates, rather than scaling unrelated frames.
        picked_probs = frame_probs[selected_indices]
        norm_picked = picked_probs / picked_probs.sum().clamp(min=1e-6)
        scaled = norm_picked * float(k)
        st_gates = (scaled - scaled.detach()) + 1.0

        return TemporalSelection(
            frame_logits=frame_logits,
            null_logit=null_logit,
            frame_probs=frame_probs,
            null_prob=null_prob,
            selected_indices=selected_indices,
            st_gates=st_gates,
            soft_weights=soft_weights,
        )


def plan_scan_frame_indices(
    total_frames: int,
    fps: float,
    scan_fps: float = 1.0,
    max_scan_frames: int = 300,
) -> tuple[list[int], list[float]]:
    """Compute exact source frame indices and timestamps at scan_fps, capped at max_scan_frames."""
    if total_frames < 2 or not math.isfinite(fps) or fps <= 0:
        raise ValueError(f'Invalid video timing: total_frames={total_frames}, fps={fps}')
    if not math.isfinite(scan_fps) or scan_fps <= 0 or max_scan_frames < 1:
        raise ValueError('scan_fps and max_scan_frames must be positive')
    duration = total_frames / float(fps)
    desired = max(2, int(round(duration * scan_fps)))
    count = min(max_scan_frames, desired, total_frames - 1)
    indices = np.linspace(0, total_frames - 2, count).round().astype(int).tolist()
    # Deduplicate while preserving order
    unique_indices = list(dict.fromkeys(int(i) for i in indices))
    times = [i / float(fps) for i in unique_indices]
    return unique_indices, times


def mask_banner_pixels_on_frame(frame_rgb: np.ndarray, overlay_boxes: Sequence[OCRBox]) -> tuple[np.ndarray, float]:
    """Paint neutral grey (127) over overlay boxes on one RGB frame and return (masked_frame, unmasked_ratio)."""
    if not overlay_boxes:
        return frame_rgb, 1.0
    h, w = frame_rgb.shape[:2]
    mask = np.zeros((h, w), dtype=bool)
    for box in overlay_boxes:
        x1, y1, x2, y2 = box.clamped()
        c1 = min(max(int(math.floor(x1 * w)), 0), w - 1)
        c2 = min(max(int(math.ceil(x2 * w)), c1 + 1), w)
        r1 = min(max(int(math.floor(y1 * h)), 0), h - 1)
        r2 = min(max(int(math.ceil(y2 * h)), r1 + 1), h)
        mask[r1:r2, c1:c2] = True
    masked = frame_rgb.copy()
    masked[mask] = 127
    unmasked_ratio = float(1.0 - mask.mean())
    return masked, unmasked_ratio


def extract_and_cache_video_scan(
    video_path: str | Path,
    cache_path: str | Path,
    encode_frames_fn: Callable[[np.ndarray], torch.Tensor],
    scan_fps: float = 1.0,
    max_scan_frames: int = 300,
    scan_hw: tuple[int, int] = (224, 224),
    ocr_backend: str | None = 'auto',
    existing_ocr_boxes: Sequence[dict] | None = None,
    banner_classifier: BannerClassifier | None = None,
) -> Path:
    """Decode video at 1 fps (capped at 300), run native-res OCR, mask overlays, and save fp16 scan cache."""
    import cv2

    video_path = Path(video_path)
    cache_path = Path(cache_path)
    metadata = {
        'video_sha256': media_digest(video_path),
        'scan_fps': float(scan_fps), 'max_scan_frames': int(max_scan_frames),
        'scan_hw': list(scan_hw), 'ocr_backend': ocr_backend,
        'supplied_ocr_digest': digest(existing_ocr_boxes) if existing_ocr_boxes is not None else None,
        'banner_clf_sha256': getattr(banner_classifier, 'checkpoint_sha256', None),
        'encoder': getattr(encode_frames_fn, 'cache_identity', None),
        'mask_version': 2,
    }
    if cache_path.is_file():
        cached = torch.load(cache_path, map_location='cpu', weights_only=True)
        if cached.get('scan_version') == 2 and cached.get('metadata') == metadata:
            return cache_path

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f'Cannot open video for scan caching: {video_path}')
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        src_indices, times = plan_scan_frame_indices(total, fps, scan_fps=scan_fps, max_scan_frames=max_scan_frames)

        # 1. Native-resolution OCR boxes (never downsampled to 224x224 before OCR!)
        if existing_ocr_boxes is not None:
            # Prepared-list positions are unrelated to scan-list positions.
            raw_boxes = []
            for box in existing_ocr_boxes:
                source = box.get('source_frame_index')
                timestamp = box.get('time_seconds')
                for pos, (src, ts) in enumerate(zip(src_indices, times)):
                    if ((source is not None and int(source) == src) or
                        (timestamp is not None and abs(float(timestamp)-ts) <= .51/fps)):
                        raw_boxes.append(dict(box, frame_index=pos, source_frame_index=src, time_seconds=ts))
            supplied_positions = {b['frame_index'] for b in raw_boxes}
            missing = [i for i in range(len(src_indices)) if i not in supplied_positions]
            if missing and ocr_backend and ocr_backend.lower() != 'none':
                extra = extract_native_ocr_boxes(video_path, [src_indices[i] for i in missing],
                                                 [times[i] for i in missing], backend=ocr_backend)
                raw_boxes.extend(dict(b, frame_index=missing[b['frame_index']]) for b in extra)
        elif ocr_backend is not None and ocr_backend.lower() != 'none':
            raw_boxes = extract_native_ocr_boxes(video_path, src_indices, times, backend=ocr_backend)
        else:
            raw_boxes = []

        # 2. Decode scan frames at scan_hw for shot-cut detection + banner-masked feature encoding
        per_frame_boxes: list[list[OCRBox]] = [[] for _ in range(len(src_indices))]
        for b in raw_boxes:
            f_idx = int(b.get('frame_index', -1))
            if 0 <= f_idx < len(src_indices):
                per_frame_boxes[f_idx].append(
                    OCRBox(
                        x1=float(b['x1']),
                        y1=float(b['y1']),
                        x2=float(b['x2']),
                        y2=float(b['y2']),
                        text=str(b.get('text', '')),
                        frame_index=f_idx,
                    )
                )

        h, w = scan_hw
        raw_frames = []
        for idx in src_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, bgr = cap.read()
            if not ok:
                raise ValueError(f'Failed decoding scan frame {idx} from {video_path}')
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            raw_frames.append(cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA))
        frames_arr = np.stack(raw_frames, axis=0)
    finally:
        cap.release()

    # 3. Classify screen_overlay vs in_scene_text and mask ONLY screen_overlay before scan encoding
    overlay_boxes, scene_boxes = classify_ocr_boxes(
        per_frame_boxes,
        frames_rgb=frames_arr,
        banner_classifier=banner_classifier,
    )
    masked_frames = []
    unmasked_ratios = []
    for t in range(len(frames_arr)):
        mf, ratio = mask_banner_pixels_on_frame(frames_arr[t], overlay_boxes[t])
        masked_frames.append(mf)
        unmasked_ratios.append(ratio)
    masked_arr = np.stack(masked_frames, axis=0)

    # 4. Encode banner-free scan frames in batches and persist compact fp16 tensor
    with torch.no_grad():
        feats = encode_frames_fn(masked_arr).detach().cpu().to(torch.float16)

    payload = {
        'scan_version': 2,
        'metadata': metadata,
        'features_fp16': feats,
        'source_frame_indices': src_indices,
        'times': times,
        'unmasked_ratios': unmasked_ratios,
        'fps': fps,
        'duration': total / float(fps),
        'ocr_boxes': raw_boxes,
        'overlay_box_count': sum(len(x) for x in overlay_boxes),
        'scene_box_count': sum(len(x) for x in scene_boxes),
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix('.tmp.pt')
    torch.save(payload, tmp)
    tmp.replace(cache_path)
    return cache_path


def load_video_scan_cache(cache_path: str | Path, video_path=None, banner_classifier=None) -> dict:
    """Load a compact fp16 banner-free scan cache created by extract_and_cache_video_scan."""
    data = torch.load(Path(cache_path), map_location='cpu', weights_only=True)
    if data.get('scan_version') != 2:
        raise ValueError('Rebuild the scan cache with scan-videos for this implementation')
    metadata = data.get('metadata', {})
    if video_path is not None and metadata.get('video_sha256') != media_digest(video_path):
        raise ValueError(f'Scan cache video changed: {video_path}')
    if metadata.get('banner_clf_sha256') != getattr(banner_classifier, 'checkpoint_sha256', None):
        raise ValueError('Scan cache banner classifier changed. Re-run scan-videos.')
    features = data['features_fp16']
    n = len(data['times'])
    if (features.ndim != 2 or features.shape[0] != n or n == 0 or
        len(data['source_frame_indices']) != n or len(data['unmasked_ratios']) != n or
        not bool(torch.isfinite(features).all())):
        raise ValueError('Invalid or incomplete scan cache')
    return {
        'metadata': metadata,
        'features': data['features_fp16'].float(),
        'source_frame_indices': list(data['source_frame_indices']),
        'times': torch.tensor(data['times'], dtype=torch.float32),
        'unmasked_ratios': torch.tensor(data['unmasked_ratios'], dtype=torch.float32),
        'fps': float(data['fps']),
        'duration': float(data['duration']),
        'ocr_boxes': list(data.get('ocr_boxes') or []),
    }


def make_qwen_vit_frame_encoder(base_model: nn.Module, patch_size: int = 14, merge_size: int = 2, batch_size: int = 16):
    """Build an encode_frames_fn using Qwen2.5-VL's own frozen ViT (zero extra vision weights needed)."""
    from .dataset import patchify_video_qwen25vl

    vl_model = getattr(base_model, 'model', base_model)
    get_video_fn = getattr(vl_model, 'get_video_features', None) or getattr(base_model, 'get_video_features')
    device = next(base_model.parameters()).device

    @torch.no_grad()
    def _encode(frames_rgb: np.ndarray) -> torch.Tensor:
        out_vecs = []
        n = len(frames_rgb)
        for start in range(0, n, batch_size):
            chunk = frames_rgb[start : start + batch_size]
            # Pair each single scan frame with itself so each frame yields 1 pooled ViT tubelet vector
            paired = np.repeat(chunk, 2, axis=0)
            pvv, thw = patchify_video_qwen25vl(paired, patch_size=patch_size, temporal_patch_size=2, merge_size=merge_size)
            vid_out = get_video_fn(pvv.to(device), thw.unsqueeze(0).to(device))
            feats = list(vid_out.pooler_output if hasattr(vid_out, 'pooler_output') else vid_out)[0]
            t_len = int(thw[0].item())
            pooled = feats.view(t_len, -1, feats.shape[-1]).mean(dim=1).cpu()
            out_vecs.append(pooled)
        return torch.cat(out_vecs, dim=0)

    _encode.cache_identity = {
        'model': getattr(base_model.config, '_name_or_path', ''),
        'revision': getattr(base_model.config, '_commit_hash', None),
        'dtype': str(next(base_model.parameters()).dtype),
        'patch_size': patch_size, 'merge_size': merge_size,
    }
    return _encode
