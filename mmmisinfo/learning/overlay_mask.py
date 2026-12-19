"""Screen-locked graphic overlay (CAC) masking vs. moving scene text (OSF) & pixel residuals."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


@dataclass
class OCRBox:
    """Normalized [0, 1] bounding box with optional transcribed string."""

    x1: float
    y1: float
    x2: float
    y2: float
    text: str = ''
    frame_index: int = 0

    def clamped(self) -> tuple[float, float, float, float]:
        x1 = min(max(float(self.x1), 0.0), 1.0)
        y1 = min(max(float(self.y1), 0.0), 1.0)
        x2 = min(max(float(self.x2), x1), 1.0)
        y2 = min(max(float(self.y2), y1), 1.0)
        return x1, y1, x2, y2


def box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = area_a + area_b - inter
    return inter / denom if denom > 0.0 else 0.0


def classify_screen_locked_boxes(
    per_frame_boxes: Sequence[Sequence[OCRBox]],
    iou_threshold: float = 0.75,
    min_persistent_frames: int = 3,
) -> tuple[list[list[OCRBox]], list[OCRBox]]:
    """Separate screen-locked graphic overlays (CAC) from moving in-world scene text (OSF).

    Screen-locked banners stay fixed in normalized screen coordinates across >= min_persistent_frames
    frames (IoU >= iou_threshold). Moving world text (e.g. a logo on a moving train or street sign
    under camera pan) shifts coordinates across frames and stays UNMASKED in Stream B.
    All OCR strings (both CAC and OSF) are also returned for the source-neutral [ON-SCREEN TEXT] channel.
    """
    num_frames = len(per_frame_boxes)
    if num_frames == 0:
        return [], []
    required = min(min_persistent_frames, num_frames)
    locked_per_frame: list[list[OCRBox]] = [[] for _ in range(num_frames)]
    all_boxes: list[OCRBox] = []
    clamped_per_frame = [[box.clamped() for box in boxes] for boxes in per_frame_boxes]

    for t, boxes in enumerate(per_frame_boxes):
        for idx, box in enumerate(boxes):
            all_boxes.append(box)
            coords = clamped_per_frame[t][idx]
            width, height = coords[2] - coords[0], coords[3] - coords[1]
            if width <= 1e-4 or height <= 1e-4:
                continue
            matched_frames = 1
            for other_t in range(num_frames):
                if other_t == t:
                    continue
                if any(box_iou(coords, other_c) >= iou_threshold for other_c in clamped_per_frame[other_t]):
                    matched_frames += 1
            if matched_frames >= required:
                locked_per_frame[t].append(box)
    return locked_per_frame, all_boxes


def rasterize_overlay_masks(
    locked_per_frame: Sequence[Sequence[OCRBox]],
    num_frames: int,
    grid_h: int,
    grid_w: int,
) -> torch.Tensor:
    """Rasterize screen-locked overlay boxes to patch masks of shape [num_frames, grid_h, grid_w]."""
    masks = torch.zeros((num_frames, grid_h, grid_w), dtype=torch.float32)
    for t in range(min(num_frames, len(locked_per_frame))):
        for box in locked_per_frame[t]:
            x1, y1, x2, y2 = box.clamped()
            c1 = min(int(np.floor(x1 * grid_w)), grid_w - 1)
            c2 = min(max(int(np.ceil(x2 * grid_w)), c1 + 1), grid_w)
            r1 = min(int(np.floor(y1 * grid_h)), grid_h - 1)
            r2 = min(max(int(np.ceil(y2 * grid_h)), r1 + 1), grid_h)
            masks[t, r1:r2, c1:c2] = 1.0
    return masks


def detect_static_graphic_overlays_from_frames(
    frames_rgb: np.ndarray,
    grid_h: int,
    grid_w: int,
    edge_percentile: float = 82.0,
) -> torch.Tensor:
    """Fallback CV detector for screen-locked graphic banners when OCR boxes are unavailable.

    Finds spatial cells with strong persistent high-contrast typographic edges across time
    whose local edge pattern remains stationary while the broader video exhibits motion.
    Returns float32 mask in [0, 1] of shape [T_frames, grid_h, grid_w].
    """
    # frames_rgb: [T_frames, H, W, 3] uint8 or float32 in [0, 255]
    t_frames = frames_rgb.shape[0]
    if t_frames < 2:
        return torch.zeros((t_frames, grid_h, grid_w), dtype=torch.float32)
    gray = frames_rgb.astype(np.float32).mean(axis=-1) / 255.0  # [T, H, W]
    # Sobel-like horizontal and vertical edge magnitudes
    gx = np.abs(np.diff(gray, axis=2, prepend=gray[:, :, :1]))
    gy = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1, :]))
    edges = np.sqrt(gx * gx + gy * gy)  # [T, H, W]
    temporal_diff = np.abs(np.diff(gray, axis=0, prepend=gray[:1]))
    if t_frames > 1:
        temporal_diff[0] = temporal_diff[1]

    global_motion = float(temporal_diff.mean())
    if global_motion < 1e-3:
        # Completely static slide video: avoid masking the entire image as an overlay
        return torch.zeros((t_frames, grid_h, grid_w), dtype=torch.float32)

    edges_t = torch.from_numpy(edges).unsqueeze(1)  # [T, 1, H, W]
    diff_t = torch.from_numpy(temporal_diff).unsqueeze(1)  # [T, 1, H, W]
    pooled_edges = F.adaptive_avg_pool2d(edges_t, (grid_h, grid_w)).squeeze(1)  # [T, gh, gw]
    pooled_diff = F.adaptive_avg_pool2d(diff_t, (grid_h, grid_w)).squeeze(1)  # [T, gh, gw]

    # Persistent static graphic cells have high temporal-median edge energy and low temporal change
    median_edge = pooled_edges.median(dim=0).values
    median_diff = pooled_diff.median(dim=0).values
    edge_thresh = float(np.percentile(median_edge.numpy(), edge_percentile))
    static_banner = (median_edge > max(edge_thresh, 0.04)) & (median_diff < 0.35 * global_motion)
    return static_banner.float().unsqueeze(0).expand(t_frames, -1, -1).contiguous()


def masks_to_tubelet_grid(
    frame_masks: torch.Tensor,
    t_grid: int,
    h_merged: int,
    w_merged: int,
) -> torch.Tensor:
    """Pool per-frame overlay masks [T_frames, H_m, W_m] into Qwen2.5-VL tubelet tokens [T_grid, H_m * W_m]."""
    if frame_masks.ndim != 3:
        raise ValueError(f'Expected 3D frame_masks [T, H, W], got {tuple(frame_masks.shape)}')
    resized = F.adaptive_max_pool2d(frame_masks.unsqueeze(1).float(), (h_merged, w_merged)).squeeze(1)
    t_frames = resized.shape[0]
    if t_frames == t_grid:
        tubelet = resized
    elif t_frames == 2 * t_grid:
        tubelet = torch.maximum(resized[0::2], resized[1::2])
    else:
        # Interpolate along temporal axis if frame count was padded/resampled
        tubelet = F.interpolate(
            resized.permute(1, 2, 0).unsqueeze(0),
            size=t_grid,
            mode='nearest',
        ).squeeze(0).permute(2, 0, 1)
    return tubelet.reshape(t_grid, h_merged * w_merged).clamp(0.0, 1.0)


def compute_subtubelet_pixel_residuals(
    frames_rgb: np.ndarray,
    t_grid: int,
    h_merged: int,
    w_merged: int,
) -> torch.Tensor:
    """Compute 4-channel sub-tubelet pixel forensic descriptors [T_grid, H_m * W_m, 4].

    Because Qwen2.5-VL groups pairs of frames (I_{2t}, I_{2t+1}) with temporal_patch_size=2,
    this descriptor preserves intra-pair and inter-pair high-frequency pixel residuals:
      ch0: intra-tubelet mean L1 RGB residual |I_{2t+1} - I_{2t}|
      ch1: intra-tubelet max L1 patch residual (local flicker peak)
      ch2: intra-tubelet high-frequency Laplacian/edge residual
      ch3: inter-tubelet boundary L1 residual |I_{2t} - I_{2t-1}|
    """
    arr = frames_rgb.astype(np.float32) / 255.0  # [T_frames, H, W, 3]
    t_frames = arr.shape[0]
    if t_frames < 2 * t_grid:
        pad_count = 2 * t_grid - t_frames
        arr = np.concatenate([arr, np.repeat(arr[-1:], pad_count, axis=0)], axis=0)
    elif t_frames > 2 * t_grid:
        indices = np.linspace(0, t_frames - 1, 2 * t_grid).round().astype(int)
        arr = arr[indices]

    even = torch.from_numpy(arr[0::2]).permute(0, 3, 1, 2)  # [T_grid, 3, H, W]
    odd = torch.from_numpy(arr[1::2]).permute(0, 3, 1, 2)  # [T_grid, 3, H, W]
    intra_l1 = (odd - even).abs().mean(dim=1, keepdim=True)  # [T_grid, 1, H, W]

    # High-frequency spatial gradient difference inside each tubelet
    even_hf = (even[:, :, :, 1:] - even[:, :, :, :-1]).abs().mean(dim=1, keepdim=True)
    odd_hf = (odd[:, :, :, 1:] - odd[:, :, :, :-1]).abs().mean(dim=1, keepdim=True)
    hf_diff = F.pad((odd_hf - even_hf).abs(), (0, 1, 0, 0))

    # Inter-tubelet boundary jump |I_{2t} - I_{2t-1}|
    inter_l1 = torch.zeros_like(intra_l1)
    if t_grid > 1:
        inter_l1[1:] = (even[1:] - odd[:-1]).abs().mean(dim=1, keepdim=True)

    ch0 = F.adaptive_avg_pool2d(intra_l1, (h_merged, w_merged))
    ch1 = F.adaptive_max_pool2d(intra_l1, (h_merged, w_merged))
    ch2 = F.adaptive_avg_pool2d(hf_diff, (h_merged, w_merged))
    ch3 = F.adaptive_avg_pool2d(inter_l1, (h_merged, w_merged))

    stacked = torch.cat([ch0, ch1, ch2, ch3], dim=1)  # [T_grid, 4, H_m, W_m]
    return stacked.permute(0, 2, 3, 1).reshape(t_grid, h_merged * w_merged, 4).contiguous()


def load_frames_array(frame_entries: Sequence[dict], target_size: tuple[int, int] = (224, 224)) -> np.ndarray:
    """Load ordered frame paths as uint8 RGB array [T_frames, H, W, 3] with even frame count."""
    images = []
    width, height = target_size[1], target_size[0]
    for entry in frame_entries:
        with Image.open(Path(entry['path'])) as img:
            rgb = img.convert('RGB').resize((width, height), Image.Resampling.BILINEAR)
            images.append(np.asarray(rgb, dtype=np.uint8))
    if not images:
        raise ValueError('No frames provided to load_frames_array')
    if len(images) % 2 == 1:
        images.append(images[-1].copy())
    return np.stack(images, axis=0)


def parse_record_ocr_boxes(record: dict, num_frames: int) -> tuple[list[list[OCRBox]], str]:
    """Extract optional structured OCR boxes and preserved source-neutral on-screen text from a record."""
    ocr = record.get('ocr')
    per_frame: list[list[OCRBox]] = [[] for _ in range(num_frames)]
    text_parts: list[str] = []
    if isinstance(ocr, dict):
        has_explicit_text = isinstance(ocr.get('text'), str) and bool(ocr['text'].strip())
        if has_explicit_text:
            text_parts.append(ocr['text'].strip())
        for box_dict in ocr.get('boxes') or []:
            f_idx = int(box_dict.get('frame_index', 0))
            if 0 <= f_idx < num_frames:
                box = OCRBox(
                    x1=float(box_dict['x1']),
                    y1=float(box_dict['y1']),
                    x2=float(box_dict['x2']),
                    y2=float(box_dict['y2']),
                    text=str(box_dict.get('text', '')).strip(),
                    frame_index=f_idx,
                )
                per_frame[f_idx].append(box)
                if box.text and not has_explicit_text:
                    text_parts.append(f'[frame{f_idx + 1}] {box.text}')
    elif isinstance(ocr, str) and ocr.strip():
        text_parts.append(ocr.strip())
    preserved_text = '\n'.join(text_parts) if text_parts else 'None observed.'
    return per_frame, preserved_text
