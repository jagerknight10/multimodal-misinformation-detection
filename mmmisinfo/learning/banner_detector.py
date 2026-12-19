"""Full-resolution OCR box extraction, synthetic banner rendering, and learned banner classifier.

Separates pasted on-screen banners (screen_overlay) from in-world scene text (in_scene_text)
using geometric, motion, and cross-shot-cut features supervised by exact synthetic banner boxes
and optional human-audited real boxes.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from .overlay_mask import OCRBox, box_iou, classify_screen_locked_boxes
from ..video.data import file_digest

BANNER_FEATURE_DIM = 8

DISTRACTOR_BANNER_TEMPLATES = (
    'BREAKING: {text}',
    'LIVE UPDATE: {text}',
    'WATCH NOW: {text}',
    'CONFIRMED: {text}',
    'URGENT REPORT: {text}',
)


def detect_shot_cuts(frames_rgb: np.ndarray, threshold: float = 0.28) -> list[int]:
    """Return frame indices where a sharp visual shot cut occurs relative to the preceding frame."""
    if frames_rgb.ndim != 4 or len(frames_rgb) < 2:
        return []
    small = frames_rgb[:, ::4, ::4, :].astype(np.float32) / 255.0
    diffs = np.abs(small[1:] - small[:-1]).mean(axis=(1, 2, 3))
    return [int(i + 1) for i, d in enumerate(diffs) if float(d) >= threshold]


def compute_ocr_box_features(
    per_frame_boxes: Sequence[Sequence[OCRBox]],
    frames_rgb: np.ndarray | None = None,
    iou_match_threshold: float = 0.5,
) -> list[list[list[float]]]:
    """Extract 8 geometric + motion + cross-cut clues per OCR box across a sampled video.

    Features per box:
      0: x_center in [0, 1]
      1: y_center in [0, 1]
      2: width in [0, 1]
      3: height in [0, 1]
      4: area in [0, 1]
      5: temporal_persistence (fraction of frames with a spatially overlapping box, IoU >= 0.75)
      6: mean_neighbor_shift (average centroid displacement to best-matching box in adjacent frames)
      7: cross_cut_persistence (1.0 if an overlapping box persists across a detected shot cut, else 0.0)
    """
    num_frames = len(per_frame_boxes)
    if num_frames == 0:
        return []
    clamped = [[b.clamped() for b in frame_boxes] for frame_boxes in per_frame_boxes]
    shot_cuts = set(detect_shot_cuts(frames_rgb)) if frames_rgb is not None and len(frames_rgb) == num_frames else set()

    all_features: list[list[list[float]]] = []
    for t, frame_boxes in enumerate(per_frame_boxes):
        frame_feats: list[list[float]] = []
        for idx, _box in enumerate(frame_boxes):
            x1, y1, x2, y2 = clamped[t][idx]
            w = max(0.0, x2 - x1)
            h = max(0.0, y2 - y1)
            cx = 0.5 * (x1 + x2)
            cy = 0.5 * (y1 + y2)
            area = w * h

            # 1. Temporal persistence across all frames (IoU >= 0.75)
            persistent_frames = 1
            for other_t in range(num_frames):
                if other_t == t:
                    continue
                if any(box_iou((x1, y1, x2, y2), oc) >= 0.75 for oc in clamped[other_t]):
                    persistent_frames += 1
            persistence = persistent_frames / float(max(num_frames, 1))

            # 2. Local frame-to-frame centroid motion to best matching box in t-1 / t+1
            shifts = []
            for nb_t in (t - 1, t + 1):
                if 0 <= nb_t < num_frames and clamped[nb_t]:
                    best_iou = 0.0
                    best_shift = None
                    for oc in clamped[nb_t]:
                        ov = box_iou((x1, y1, x2, y2), oc)
                        ocx, ocy = 0.5 * (oc[0] + oc[2]), 0.5 * (oc[1] + oc[3])
                        dist = float(np.hypot(cx - ocx, cy - ocy))
                        if ov >= iou_match_threshold and ov > best_iou:
                            best_iou = ov
                            best_shift = dist
                        elif best_shift is None and dist < 0.25:
                            best_shift = dist
                    if best_shift is not None:
                        shifts.append(best_shift)
            mean_shift = float(np.mean(shifts)) if shifts else 0.5

            # 3. Persistence across shot cuts (strong clue for screen-locked overlays vs stationary signs)
            cross_cut = 0.0
            for cut_t in shot_cuts:
                before_ok = any(box_iou((x1, y1, x2, y2), oc) >= 0.70 for oc in clamped[cut_t - 1])
                after_ok = any(box_iou((x1, y1, x2, y2), oc) >= 0.70 for oc in clamped[cut_t])
                if before_ok and after_ok:
                    cross_cut = 1.0
                    break

            frame_feats.append([cx, cy, w, h, area, persistence, mean_shift, cross_cut])
        all_features.append(frame_feats)
    return all_features


class BannerClassifier(nn.Module):
    """Lightweight MLP classifying each OCR box as pasted screen_overlay (1) vs in_scene_text (0)."""

    def __init__(self, in_dim: int = BANNER_FEATURE_DIM, hidden_dim: int = 32) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features.float()).squeeze(-1)

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {'in_dim': self.in_dim, 'hidden_dim': self.hidden_dim, 'state_dict': self.state_dict()},
            out,
        )
        return out

    @classmethod
    def load(cls, path: str | Path, map_location: str = 'cpu') -> 'BannerClassifier':
        payload = torch.load(Path(path), map_location=map_location, weights_only=True)
        model = cls(in_dim=int(payload['in_dim']), hidden_dim=int(payload['hidden_dim']))
        model.load_state_dict(payload['state_dict'])
        model.checkpoint_sha256 = file_digest(path)
        model.requires_grad_(False)
        model.eval()
        return model


def synthetic_word_boxes(banner_boxes, seed=0, sizes=None):
    """Split known banner regions into word-sized positives with sizes matched to negatives."""
    sizes = sizes or [(0.10, 0.04), (0.18, 0.06), (0.24, 0.05)]
    split = []
    for frame in banner_boxes:
        words = []
        for index, box in enumerate(frame):
            x1, y1, x2, y2 = box.clamped()
            width, height = random.Random(seed+index).choice(sizes)
            width, height = min(width, x2-x1), min(height, y2-y1)
            # Fixed screen positions across frames supply positives with realistic box sizes.
            words.append(OCRBox(x1, y1, x1+width, y1+height, box.text, box.frame_index))
        split.append(words)
    return split


def classify_ocr_boxes(
    per_frame_boxes: Sequence[Sequence[OCRBox]],
    frames_rgb: np.ndarray | None = None,
    banner_classifier: BannerClassifier | None = None,
    threshold: float = 0.5,
) -> tuple[list[list[OCRBox]], list[list[OCRBox]]]:
    """Split OCR boxes per frame into (screen_overlay_boxes, in_scene_boxes).

    Uses trained BannerClassifier when provided, falling back cleanly to IoU persistence otherwise.
    """
    num_frames = len(per_frame_boxes)
    if num_frames == 0:
        return [], []
    if banner_classifier is None:
        locked, _ = classify_screen_locked_boxes(per_frame_boxes)
        locked_ids = [{id(b) for b in frame_b} for frame_b in locked]
        scene = [
            [b for b in frame_b if id(b) not in locked_ids[t]]
            for t, frame_b in enumerate(per_frame_boxes)
        ]
        return locked, scene

    feats_nested = compute_ocr_box_features(per_frame_boxes, frames_rgb=frames_rgb)
    device = next(banner_classifier.parameters()).device
    overlay_per_frame: list[list[OCRBox]] = [[] for _ in range(num_frames)]
    scene_per_frame: list[list[OCRBox]] = [[] for _ in range(num_frames)]

    banner_classifier.eval()
    with torch.no_grad():
        for t, (frame_boxes, frame_feats) in enumerate(zip(per_frame_boxes, feats_nested)):
            if not frame_boxes:
                continue
            x = torch.tensor(frame_feats, dtype=torch.float32, device=device)
            probs = torch.sigmoid(banner_classifier(x)).cpu().tolist()
            for box, prob in zip(frame_boxes, probs):
                if float(prob) >= threshold:
                    overlay_per_frame[t].append(box)
                else:
                    scene_per_frame[t].append(box)
    return overlay_per_frame, scene_per_frame


def render_synthetic_banner_on_frames(
    frames_rgb: np.ndarray,
    banner_text: str,
    seed: int = 0,
    position: str | None = None,
) -> tuple[np.ndarray, list[list[OCRBox]]]:
    """Paste a varied graphic banner onto frames and return (augmented_frames, exact_banner_boxes).

    Used during training both to supervise BannerClassifier with exact boxes and to create
    paired clean-vs-bannered clips (only preserving the host verdict when the target claim
    being checked is unchanged).
    """
    if frames_rgb.ndim != 4 or frames_rgb.shape[-1] != 3:
        raise ValueError(f'Expected [T, H, W, 3] RGB array, got {tuple(frames_rgb.shape)}')
    rng = random.Random(seed)
    t_len, height, width, _ = frames_rgb.shape

    pos = position or rng.choice(('top', 'bottom', 'upper_mid'))
    banner_h = max(14, int(round(height * rng.uniform(0.12, 0.22))))
    margin_x = int(round(width * rng.uniform(0.02, 0.08)))
    if pos == 'top':
        y1 = int(round(height * rng.uniform(0.02, 0.06)))
    elif pos == 'bottom':
        y1 = max(0, height - banner_h - int(round(height * rng.uniform(0.02, 0.08))))
    else:
        y1 = int(round(height * rng.uniform(0.16, 0.24)))
    y2 = min(height, y1 + banner_h)
    x1 = margin_x
    x2 = max(x1 + 16, width - margin_x)

    bg_color = rng.choice(((185, 25, 25), (15, 25, 45), (235, 235, 235), (210, 140, 15)))
    fg_color = (255, 255, 255) if sum(bg_color) < 420 else (15, 15, 15)
    display_text = rng.choice(DISTRACTOR_BANNER_TEMPLATES).format(text=banner_text.strip()[:56])

    font = ImageFont.load_default(size=max(10, round(height*0.04)))
    lines = []
    current = ''
    for word in display_text.split():
        candidate = (current+' '+word).strip()
        bounds = font.getbbox(candidate)
        if current and bounds[2]-bounds[0] > x2-x1-12:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    line_bounds = font.getbbox('Ag')
    line_height = line_bounds[3]-line_bounds[1]+4
    banner_h = min(height, max(banner_h, len(lines)*line_height+8))
    if pos == 'bottom':
        y1 = max(0, height-banner_h-2)
    else:
        y1 = min(y1, max(0, height-banner_h))
    y2 = min(height-1, y1+banner_h)
    out_frames = frames_rgb.copy()
    exact_boxes: list[list[OCRBox]] = []

    norm_box = (x1 / float(width), y1 / float(height), x2 / float(width), y2 / float(height))
    for t in range(t_len):
        img = Image.fromarray(out_frames[t])
        draw = ImageDraw.Draw(img)
        draw.rectangle([x1, y1, x2, y2], fill=bg_color)
        text_layer = Image.new('RGB', (x2-x1+1, y2-y1+1), bg_color)
        text_draw = ImageDraw.Draw(text_layer)
        for line_index, line in enumerate(lines):
            text_draw.text((6, 4+line_index*line_height), line, fill=fg_color, font=font)
        img.paste(text_layer, (x1, y1))
        out_frames[t] = np.asarray(img, dtype=np.uint8)
        exact_boxes.append([
            OCRBox(
                x1=norm_box[0],
                y1=norm_box[1],
                x2=norm_box[2],
                y2=norm_box[3],
                text=display_text,
                frame_index=t,
            )
        ])
    return out_frames, exact_boxes


def extract_native_ocr_boxes(
    video_path: str | Path,
    frame_indices: Sequence[int],
    frame_times: Sequence[float],
    backend: str = 'auto',
    max_long_side: int = 1280,
) -> list[dict]:
    """Run OCR on native-resolution (up to max_long_side) frames so small in-scene text stays legible.

    Returns normalized box dicts: {frame_index, time_seconds, x1, y1, x2, y2, text, confidence}.
    """
    import cv2

    engine_name = backend.lower()
    ocr_fn = None
    if engine_name in ('auto', 'paddleocr'):
        try:
            from paddleocr import PaddleOCR

            paddle = PaddleOCR(use_angle_cls=True, lang='en', show_log=False)

            def _run_paddle(img_rgb: np.ndarray) -> list[tuple[tuple[float, float, float, float], str, float]]:
                h, w = img_rgb.shape[:2]
                res = paddle.ocr(img_rgb, cls=True) or []
                parsed = []
                for page in res:
                    if not page:
                        continue
                    for item in page:
                        pts, (txt, conf) = item
                        xs = [float(p[0]) for p in pts]
                        ys = [float(p[1]) for p in pts]
                        parsed.append(((min(xs) / w, min(ys) / h, max(xs) / w, max(ys) / h), str(txt), float(conf)))
                return parsed

            ocr_fn = _run_paddle
        except ImportError:
            if engine_name == 'paddleocr':
                raise RuntimeError('PaddleOCR is not installed; install paddleocr or use --ocr-backend easyocr')

    if ocr_fn is None and engine_name in ('auto', 'easyocr'):
        try:
            import easyocr

            reader = easyocr.Reader(['en'], gpu=torch.cuda.is_available(), verbose=False)

            def _run_easy(img_rgb: np.ndarray) -> list[tuple[tuple[float, float, float, float], str, float]]:
                h, w = img_rgb.shape[:2]
                parsed = []
                for pts, txt, conf in reader.readtext(img_rgb):
                    xs = [float(p[0]) for p in pts]
                    ys = [float(p[1]) for p in pts]
                    parsed.append(((min(xs) / w, min(ys) / h, max(xs) / w, max(ys) / h), str(txt), float(conf)))
                return parsed

            ocr_fn = _run_easy
        except ImportError:
            if engine_name == 'easyocr':
                raise RuntimeError('EasyOCR is not installed; install easyocr or paddleocr')

    if ocr_fn is None:
        raise RuntimeError(
            'Native-resolution OCR requires paddleocr or easyocr installed in the cluster environment.'
        )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f'Cannot open video for OCR: {video_path}')
    boxes_out: list[dict] = []
    try:
        for pos, (f_idx, f_time) in enumerate(zip(frame_indices, frame_times)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(f_idx))
            ok, bgr = cap.read()
            if not ok:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            long_side = max(h, w)
            if long_side > max_long_side:
                scale = max_long_side / float(long_side)
                rgb = cv2.resize(rgb, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
            for (x1, y1, x2, y2), txt, conf in ocr_fn(rgb):
                cleaned_txt = txt.strip()
                if not cleaned_txt or conf < 0.35:
                    continue
                boxes_out.append({
                    'frame_index': pos,
                    'source_frame_index': int(f_idx),
                    'time_seconds': round(float(f_time), 3),
                    'x1': round(min(max(x1, 0.0), 1.0), 4),
                    'y1': round(min(max(y1, 0.0), 1.0), 4),
                    'x2': round(min(max(x2, 0.0), 1.0), 4),
                    'y2': round(min(max(y2, 0.0), 1.0), 4),
                    'text': cleaned_txt,
                    'confidence': round(float(conf), 4),
                })
    finally:
        cap.release()
    return boxes_out


def train_banner_classifier_from_samples(
    box_features: Sequence[Sequence[float]],
    labels: Sequence[float],
    output_path: str | Path,
    epochs: int = 80,
    lr: float = 1e-2,
    seed: int = 42,
) -> dict:
    """Train the tiny BannerClassifier on exact synthetic banner boxes + optional audited real boxes."""
    if not box_features or len(box_features) != len(labels):
        raise ValueError('box_features and labels must be non-empty and have matching lengths')
    torch.manual_seed(seed)
    x = torch.tensor(box_features, dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.float32)

    model = BannerClassifier(in_dim=x.shape[1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    model.train()
    final_loss = 0.0
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = F.binary_cross_entropy_with_logits(logits, y)
        loss.backward()
        optimizer.step()
        final_loss = float(loss.detach().item())

    model.eval()
    with torch.no_grad():
        preds = (torch.sigmoid(model(x)) >= 0.5).float()
        acc = float((preds == y).float().mean().item())
    saved = model.save(output_path)
    return {
        'examples': len(labels),
        'positives': int((y >= 0.5).sum().item()),
        'negatives': int((y < 0.5).sum().item()),
        'final_loss': round(final_loss, 5),
        'train_accuracy': round(acc, 4),
        'checkpoint': str(saved),
    }


def format_separated_ocr_text(
    overlay_boxes: Sequence[Sequence[OCRBox]],
    scene_boxes: Sequence[Sequence[OCRBox]],
    fallback_raw_text: str = '',
    frame_times: Sequence[float | None] | None = None,
) -> tuple[str, str]:
    """Return (in_scene_text, screen_overlay_text) deduplicated and timestamp-tagged when known."""
    def _collect(nested: Sequence[Sequence[OCRBox]]) -> str:
        seen: set[str] = set()
        lines: list[str] = []
        for t, frame_b in enumerate(nested):
            ts = frame_times[t] if frame_times is not None and t < len(frame_times) else None
            prefix = f'[{ts:.1f}s] ' if ts is not None else f'[frame{t + 1}] '
            for box in frame_b:
                txt = box.text.strip()
                if not txt:
                    continue
                key = txt.lower()
                if key in seen:
                    continue
                seen.add(key)
                lines.append(f'{prefix}{txt}')
        return '\n'.join(lines)

    scene_str = _collect(scene_boxes)
    overlay_str = _collect(overlay_boxes)
    if not scene_str and not overlay_str and fallback_raw_text and fallback_raw_text != 'None observed.':
        # When legacy plain-text OCR has no boxes, place it in the unverified overlay/text channel
        # rather than assuming it is in-scene text.
        overlay_str = fallback_raw_text
    return (scene_str or 'None observed.'), (overlay_str or 'None observed.')


def make_banner_evaluation_pairs(records, output_dir, banner_text=None, seed=42):
    """Create clean, blank-banner and text-banner versions on the cluster.

    The target claim and frozen ASR/search stay fixed. All three videos use the same
    re-encoding. This evaluates a supplied claim, rather than every assertion added to a post.
    The caller supplies a conflicting banner text per record or as a command argument.
    """
    import copy
    import cv2
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    result = []
    for index, record in enumerate(records):
        text = record.get('evaluation_banner_text') or banner_text
        if not text:
            raise ValueError('Provide evaluation_banner_text per record or --banner-text')
        sid = record['sample_id']
        if Path(sid).name != sid:
            raise ValueError('Invalid sample ID')
        cap = cv2.VideoCapture(record['video_path'])
        writers = {}
        paths = {c: root/f'{sid}__{c}.mp4' for c in ('clean', 'neutral', 'banner')}
        if any(p.exists() for p in paths.values()):
            raise ValueError('Evaluation videos exist. Use a new output directory.')
        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            expected_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if not cap.isOpened() or not np.isfinite(fps) or fps <= 0:
                raise ValueError(f'Invalid source video: {sid}')
            count = 0
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                rendered, boxes = render_synthetic_banner_on_frames(rgb[None], str(text), seed+index)
                neutral = rgb.copy()
                h, w = rgb.shape[:2]
                for box in boxes[0]:
                    x1, y1, x2, y2 = box.clamped()
                    # PIL's rectangle includes its final pixel.
                    background = rendered[0][round(y1*h), round(x1*w)]
                    neutral[round(y1*h):min(h, round(y2*h)+1), round(x1*w):min(w, round(x2*w)+1)] = background
                versions = {'clean': rgb, 'neutral': neutral, 'banner': rendered[0]}
                for condition, frame in versions.items():
                    if condition not in writers:
                        writer = cv2.VideoWriter(str(paths[condition]), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
                        if not writer.isOpened():
                            raise ValueError(f'Cannot create evaluation video: {paths[condition]}')
                        writers[condition] = writer
                    writers[condition].write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                count += 1
            if not count:
                raise ValueError(f'No decoded frames: {sid}')
            if expected_frames > 0 and count != expected_frames:
                raise ValueError(f'Incomplete decoding for {sid}: {count}/{expected_frames} frames')
        finally:
            cap.release()
            for writer in writers.values():
                writer.release()
        for condition, path in paths.items():
            row = copy.deepcopy(record)
            for key in ('scan_cache_path', 'video_sha256', 'video_perceptual_hash',
                        'distill_target_text', 'distill_target', 'evidence_hash', 'supervision_version',
                        'verified_explanation', 'explanation_weight'):
                row.pop(key, None)
            row.update(sample_id=f'{sid}__{condition}', video_path=str(path.resolve()), frames=[], ocr=None,
                       evaluation_pair_id=sid, evaluation_condition=condition)
            if condition != 'clean':
                # Occlusion can legitimately change what is visually established.
                row.update(visual_evidence_targets=[None, None], visual_evidence_weights=[0, 0],
                           mechanism_targets=[None]*3, mechanism_weights=[0]*3,
                           temporal_spans=[], temporal_annotation_kind=None,
                           visual_manipulation_target=None, authentic_pixels=None,
                           visual_synthesis=None, visual_edit=None)
            result.append(row)
    return result
