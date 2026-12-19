"""Leak-free video misinformation dataset, temporal splice augmentation, and Qwen2.5-VL collator."""

from __future__ import annotations

import json
import copy
import math
from dataclasses import dataclass
import random
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset

from ..video.data import read_rows
from ..video.annotations import mechanism_supervision, visual_evidence_supervision, visual_provenance
from .banner_detector import (
    BannerClassifier,
    classify_ocr_boxes,
    format_separated_ocr_text,
    render_synthetic_banner_on_frames,
)
from .dsva_qwen_vl import CONTEXT_PAD_TOKEN, FORENSIC_PAD_TOKEN, VIS_STATUS_TOKEN
from .leak_filter import filter_record_evidence, format_evidence_passages
from .overlay_mask import (
    classify_screen_locked_boxes,
    compute_subtubelet_pixel_residuals,
    detect_static_graphic_overlays_from_frames,
    masks_to_tubelet_grid,
    parse_record_ocr_boxes,
    rasterize_overlay_masks,
)
from .teacher_distill import build_target_payload, evidence_fingerprint
from .temporal_selector import load_video_scan_cache

OPENAI_CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
OPENAI_CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

SYSTEM_VERIFICATION_PROMPT = (
    'You are a multimodal video misinformation verifier. '
    'When adapter streams are supplied, inspect [FORENSIC_STREAM] for synthetic generation or temporal splice artifacts, '
    'inspect [CLEAN_SCENE_STREAM] for overlay-masked scene features, '
    'and cross-check [CLAIM], source-neutral [ON-SCREEN TEXT] (which may be either an unverified '
    'uploader overlay or an authentic broadcast graphic), [AUDIO TRANSCRIPT], and [EXTERNAL EVIDENCE]. '
    'Synthetic or edited media does not by itself make a claim false. '
    'Output a JSON object with verdict and, when supported, findings, active_mechanisms and key_timestamps.'
)


def patchify_video_qwen25vl(
    frames_rgb: np.ndarray,
    patch_size: int = 14,
    temporal_patch_size: int = 2,
    merge_size: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert uint8 RGB video [T_frames, H, W, 3] into Qwen2.5-VL flattened patch format.

    Matches transformers Qwen2VLImageProcessor.patchify & Qwen2_5_VisionPatchEmbed layout:
      pixel_values_video: [T_grid * H_g * W_g, C * temporal_patch_size * patch_size * patch_size]
      video_grid_thw:     [3] tensor = [T_grid, H_g, W_g]
    """
    if frames_rgb.ndim != 4 or frames_rgb.shape[-1] != 3:
        raise ValueError(f'Expected [T, H, W, 3] RGB array, got {tuple(frames_rgb.shape)}')

    factor = patch_size * merge_size
    t_frames, h, w, _ = frames_rgb.shape
    target_h = max(factor, (h // factor) * factor)
    target_w = max(factor, (w // factor) * factor)

    tensor = torch.from_numpy(frames_rgb).permute(0, 3, 1, 2).float() / 255.0  # [T, 3, H, W]
    if (h, w) != (target_h, target_w):
        tensor = F.interpolate(tensor, size=(target_h, target_w), mode='bilinear', align_corners=False)

    if t_frames % temporal_patch_size != 0:
        pad = temporal_patch_size - (t_frames % temporal_patch_size)
        tensor = torch.cat([tensor, tensor[-1:].expand(pad, -1, -1, -1)], dim=0)

    mean = torch.tensor(OPENAI_CLIP_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(OPENAI_CLIP_STD, dtype=torch.float32).view(1, 3, 1, 1)
    tensor = (tensor - mean) / std

    t_padded, channel, resized_h, resized_w = tensor.shape
    t_grid = t_padded // temporal_patch_size
    grid_h = resized_h // patch_size
    grid_w = resized_w // patch_size

    patches = tensor.reshape(
        t_grid,
        temporal_patch_size,
        channel,
        grid_h // merge_size,
        merge_size,
        patch_size,
        grid_w // merge_size,
        merge_size,
        patch_size,
    )
    # Exact Qwen2.5-VL spatial-merge block order:
    # [t_grid, grid_h/merge, grid_w/merge, merge, merge, channel, temporal_patch, patch_h, patch_w]
    patches = patches.permute(0, 3, 6, 4, 7, 2, 1, 5, 8).contiguous()
    flat_patches = patches.view(
        t_grid * grid_h * grid_w,
        channel * temporal_patch_size * patch_size * patch_size,
    )
    grid_thw = torch.tensor([t_grid, grid_h, grid_w], dtype=torch.long)
    return flat_patches, grid_thw


@dataclass
class VideoSample:
    frames: np.ndarray
    times: list[float | None]
    duration: float
    source_indices: list[int]
    fps: float | None
    exact_windows: list[list[float]] | None
    adjacent: torch.Tensor


def sample_record_video(record, num_frames=16, target_hw=(224, 224), anchor_indices=None):
    """Sample adjacent frame pairs over raw video (optionally at chosen anchors); never invent cache times."""
    if num_frames < 2 or num_frames % 2:
        raise ValueError('num_frames must be a positive even integer')
    h, w = target_hw
    video = record.get('video_path')
    if video and Path(video).is_file():
        import cv2
        cap = cv2.VideoCapture(str(video))
        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if not cap.isOpened() or total < 2 or not math.isfinite(fps) or fps <= 0:
                raise ValueError(f'Cannot obtain valid video timing: {video}')
            n_pairs = min(num_frames // 2, max(1, total // 2))
            if anchor_indices is not None and len(anchor_indices) > 0:
                clamped = sorted(min(max(int(a), 0), total - 2) for a in anchor_indices)[:n_pairs]
                anchors = np.array(clamped, dtype=int)
                n_pairs = len(anchors)
            else:
                anchors = np.linspace(0, total - 2, n_pairs).round().astype(int)
            indices = [int(x) for a in anchors for x in (a, a + 1)]
            images = []
            for index in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, bgr = cap.read()
                if not ok:
                    raise ValueError(f'Failed decoding source frame {index}: {video}')
                images.append(cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (w, h)))
            times = [i / fps for i in indices]
            windows = [[times[i], times[i + 1] + 1 / fps] for i in range(0, len(times), 2)]
            adjacent = torch.tensor([False] + [indices[2*i] == indices[2*i-1] + 1 for i in range(1, n_pairs)])
            return VideoSample(np.stack(images), times, total / fps, indices, fps, windows, adjacent)
        finally:
            cap.release()
    entries = record.get('frames') or []
    if not entries or any(not f.get('path') or not Path(f['path']).is_file() for f in entries):
        raise FileNotFoundError(f"Missing video or cached frames: {record.get('sample_id')}")
    count = min(num_frames, len(entries))
    if count > 1 and count % 2:
        count -= 1
    indices = np.linspace(0, len(entries)-1, count).round().astype(int).tolist()
    if len(indices) == 1:
        indices *= 2  # Native temporal patch padding only; no residual/timing claim.
    images, times = [], []
    for index in indices:
        entry = entries[index]
        with Image.open(entry['path']) as img:
            images.append(np.asarray(img.convert('RGB').resize((w, h), Image.Resampling.BILINEAR)))
        ts = entry.get('time_seconds')
        times.append(float(ts) if ts is not None and math.isfinite(float(ts)) else None)
    duration = float(record.get('duration_seconds') or 0)
    fps = record.get('source_fps')
    source_indices = [entries[i].get('source_frame_index') for i in indices]
    if (fps is not None and math.isfinite(float(fps)) and float(fps) > 0
            and all(t is not None for t in times)
            and all(i is not None for i in source_indices)
            and all(source_indices[i+1] == source_indices[i]+1 for i in range(0, len(indices), 2))):
        fps = float(fps)
        windows = [[times[i], times[i+1]+1/fps] for i in range(0, len(times), 2)]
        adjacent = torch.tensor([False]+[source_indices[2*i] == source_indices[2*i-1]+1 for i in range(1, len(indices)//2)])
        return VideoSample(np.stack(images), times, duration, source_indices, fps, windows, adjacent)
    return VideoSample(np.stack(images), times, duration, indices, None, None,
                       torch.zeros(len(indices)//2, dtype=torch.bool))


def extract_frames_from_record(record, num_frames=16, target_hw=(224, 224)):
    sample = sample_record_video(record, num_frames, target_hw)
    return sample.frames, sample.times, sample.duration


def spans_to_tubelet_mask(temporal_spans, verdict=None, num_tubelets=None,
                          duration_seconds=None, tubelet_intervals=None):
    """Ground only observed, exactly timed windows; a verdict supplies no frame labels."""
    if temporal_spans is None or tubelet_intervals is None:
        return None
    return torch.tensor([float(any(min(b, float(e)) > max(a, float(s))
                                   or (s == e and a <= s < b)
                                   for s, e in temporal_spans))
                         for a, b in tubelet_intervals], dtype=torch.float32)


def build_dsva_text_sections(record, preserved_ocr_text, evidence_text,
                            max_claim_chars=600, max_transcript_chars=1000,
                            max_evidence_chars=1800):
    transcript = record.get('transcript')
    transcript = transcript.get('text', '') if isinstance(transcript, dict) else str(transcript or '')
    return (f'{SYSTEM_VERIFICATION_PROMPT}\n\n'
            f"[CLAIM]: {str(record.get('claim') or '[No caption supplied]')[:max_claim_chars]}\n"
            f'[ON-SCREEN TEXT (unverified assertions)]: {preserved_ocr_text[:800]}\n'
            f'[AUDIO TRANSCRIPT]: {transcript[:max_transcript_chars]}\n'
            f'[EXTERNAL EVIDENCE]:\n{evidence_text[:max_evidence_chars]}\nVerification JSON:\n')


def build_causal_prompt_blocks(
    record,
    in_scene_text: str,
    screen_overlay_text: str,
    evidence_text: str,
    frame_times,
    drop_external_context: bool = False,
    max_claim_chars: int = 600,
    max_transcript_chars: int = 1000,
    max_evidence_chars: int = 1800,
) -> tuple[str, str]:
    """Split prompt into Block 1 (clean video + in-scene text + claim ONLY) and Block 2 (overlays, audio, web).

    Block 1 ends at <|vis_status|>, so causal attention mathematically guarantees that the video-only
    visual_evidence_head NEVER sees pasted screen overlays, speech transcripts, or external web evidence.
    """
    claim_str = str(record.get('claim') or '[No caption supplied]')[:max_claim_chars]
    block_1 = (
        f'{SYSTEM_VERIFICATION_PROMPT}\n\n'
        f'[CLAIM]: {claim_str}\n'
        f'[IN-SCENE TEXT]: {(in_scene_text or "None observed.")[:600]}\n'
        f'[SAMPLED FRAME TIMES (seconds)]: {json.dumps(frame_times)}\n'
    )
    if drop_external_context:
        transcript_str = 'Omitted during training.'
        evidence_str = 'Omitted during training.'
    else:
        transcript = record.get('transcript')
        transcript_str = (transcript.get('text', '') if isinstance(transcript, dict) else str(transcript or ''))
        transcript_str = transcript_str[:max_transcript_chars] if transcript_str.strip() else 'None supplied.'
        evidence_str = (evidence_text or 'No external evidence passages available.')[:max_evidence_chars]

    block_2 = (
        f'\n[SCREEN OVERLAY TEXT (unverified pasted captions)]: {(screen_overlay_text or "None observed.")[:600]}\n'
        f'[AUDIO TRANSCRIPT]: {transcript_str}\n'
        f'[EXTERNAL EVIDENCE]:\n{evidence_str}\nVerification JSON:\n'
    )
    return block_1, block_2


def _aligned_ocr(record, sample):
    """Map prepared-frame boxes to sampled frames by exact frame identity or time."""
    aligned = copy.deepcopy(record)
    if not isinstance(aligned.get('ocr'), dict) or not aligned['ocr'].get('boxes'):
        return aligned
    boxes = []
    entries = record.get('frames', [])
    for box in aligned['ocr']['boxes']:
        old = int(box.get('frame_index', 0))
        ts = box.get('time_seconds')
        if ts is None and 0 <= old < len(entries):
            ts = entries[old].get('time_seconds')
        for i, sampled_ts in enumerate(sample.times):
            src = box.get('source_frame_index')
            match = (old == sample.source_indices[i] if sample.fps is None else
                     (src is not None and int(src) == sample.source_indices[i]) or
                     (ts is not None and sampled_ts is not None and abs(float(ts)-sampled_ts) <= .51/sample.fps))
            if match:
                boxes.append(dict(box, frame_index=i))
    aligned['ocr']['boxes'] = boxes
    return aligned


class DSVAVideoDataset(Dataset):
    def __init__(self, records_or_path, num_frames=16, target_hw=(224, 224), patch_size=14,
                 temporal_patch_size=2, merge_size=2, is_train=False, splice_prob=0.0,
                 use_cv_overlay_fallback=True, block_factcheck_domains=True,
                 enforce_publish_cutoff=True, seed=42, banner_classifier: BannerClassifier | None = None,
                 context_dropout_prob: float = 0.0, banner_aug_prob: float = 0.0,
                 use_temporal_selector: bool = False):
        if temporal_patch_size != 2:
            raise ValueError('Only the tested Qwen2.5-VL temporal patch size 2 is supported')
        if any(size % (patch_size * merge_size) for size in target_hw):
            raise ValueError('image size must be divisible by patch_size * merge_size')
        if not 0 <= splice_prob <= 1:
            raise ValueError('splice_prob must lie in [0, 1]')
        if not 0 <= context_dropout_prob <= 1 or not 0 <= banner_aug_prob <= 1:
            raise ValueError('context_dropout_prob and banner_aug_prob must lie in [0, 1]')
        raw = read_rows(records_or_path) if isinstance(records_or_path, (str, Path)) else list(records_or_path)
        self.records = []
        for record in raw:
            if is_train and record.get('split') not in (None, '', 'train'):
                raise ValueError('Training dataset contains non-training rows')
            cleaned, _ = filter_record_evidence(record, block_factcheck_domains, enforce_publish_cutoff)
            targets, weights = mechanism_supervision(cleaned)
            cleaned['mechanism_targets'], cleaned['mechanism_weights'] = targets, weights
            vis_ev_targets, vis_ev_weights = visual_evidence_supervision(cleaned)
            cleaned['visual_evidence_targets'], cleaned['visual_evidence_weights'] = vis_ev_targets, vis_ev_weights
            cleaned['visual_manipulation_target'] = visual_provenance(cleaned)
            # Old exports may contain invented explanations and route-derived labels.
            if cleaned.get('distill_target_text') and cleaned.get('supervision_version') != 2:
                raise ValueError('Legacy distillation targets must be re-exported with supervision version 2')
            if cleaned.get('supervision_version') == 2 and cleaned.get('evidence_hash') != evidence_fingerprint(cleaned):
                raise ValueError('Distillation evidence changed; regenerate the teacher targets')
            if 'distill_target_text' not in cleaned:
                cleaned['distill_target'] = build_target_payload(cleaned, targets)
                cleaned['distill_target_text'] = json.dumps(cleaned['distill_target'], ensure_ascii=False)
            self.records.append(cleaned)
        ids = [r['sample_id'] for r in self.records]
        if len(ids) != len(set(ids)):
            raise ValueError('Repeated sample IDs in dataset')
        self.num_frames, self.target_hw = num_frames, target_hw
        self.patch_size, self.temporal_patch_size, self.merge_size = patch_size, temporal_patch_size, merge_size
        self.is_train, self.splice_prob = is_train, splice_prob if is_train else 0.0
        self.context_dropout_prob = float(context_dropout_prob) if is_train else 0.0
        self.banner_aug_prob = float(banner_aug_prob) if is_train else 0.0
        self.banner_classifier = banner_classifier
        self.use_temporal_selector = use_temporal_selector
        if use_temporal_selector:
            for record in self.records:
                if not record.get('scan_cache_path') or not Path(record['scan_cache_path']).is_file():
                    raise ValueError(f"Missing required scan cache for {record['sample_id']}. Run scan-videos first.")
                if not record.get('video_path') or not Path(record['video_path']).is_file():
                    raise ValueError('Temporal selection needs the source video for selected-window decoding')
        self.use_cv_overlay_fallback, self.seed, self.epoch = use_cv_overlay_fallback, seed, 0

    def __len__(self):
        return len(self.records)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __getitem__(self, index):
        record = self.records[index]
        scan_data = None
        scan_path = record.get('scan_cache_path')
        if scan_path and Path(scan_path).is_file():
            scan_data = load_video_scan_cache(scan_path, record.get('video_path'), self.banner_classifier)
        if self.use_temporal_selector:
            if scan_data is None:
                raise ValueError(f"Missing required scan cache for {record['sample_id']}")
            return {'_deferred_selection': True, 'dataset_index': index,
                    'sample_id': record['sample_id'], 'expected_verdict': record['expected_verdict'],
                    'evaluation_pair_id': record.get('evaluation_pair_id'),
                    'evaluation_condition': record.get('evaluation_condition'),
                    'claim_text': str(record.get('claim') or '[No caption supplied]')[:600],
                    'scan_data': scan_data}
        return self.materialize_item(index, scan_data)

    def materialize_item(self, index, scan_data=None, anchor_indices=None):
        """Decode the selected source anchors after the selector has chosen them."""
        record = self.records[index]
        if anchor_indices is None:
            anchor_indices = record.get('selected_anchor_indices')
        if anchor_indices is None and scan_data is not None:
            sources = scan_data['source_frame_indices']
            slots = np.linspace(0, len(sources)-1, min(self.num_frames//2, len(sources))).round().astype(int)
            anchor_indices = [sources[i] for i in slots]

        sample = sample_record_video(record, self.num_frames, self.target_hw, anchor_indices=anchor_indices)
        frames = sample.frames
        t_grid = len(frames)//2
        gh, gw = frames.shape[1]//self.patch_size//self.merge_size, frames.shape[2]//self.patch_size//self.merge_size

        # Merge cached native-res OCR boxes if record does not already carry boxes
        ocr_source = record
        if scan_data is not None and scan_data.get('ocr_boxes'):
            ocr_source = copy.deepcopy(record)
            raw_text = record['ocr'].get('text', '') if isinstance(record.get('ocr'), dict) else str(record.get('ocr') or '')
            ocr_source['ocr'] = {'text': raw_text, 'boxes': scan_data['ocr_boxes']}

        aligned = _aligned_ocr(ocr_source, sample)
        boxes, ocr_text = parse_record_ocr_boxes(aligned, len(frames))
        if any(boxes):
            locked, scene_boxes = classify_ocr_boxes(
                boxes, frames_rgb=frames, banner_classifier=self.banner_classifier
            )
            raw_masks = rasterize_overlay_masks(locked, len(frames), gh, gw)
        elif self.use_cv_overlay_fallback:
            locked = [[] for _ in range(len(frames))]
            scene_boxes = [[] for _ in range(len(frames))]
            raw_masks = detect_static_graphic_overlays_from_frames(frames, gh, gw)
        else:
            locked = [[] for _ in range(len(frames))]
            scene_boxes = [[] for _ in range(len(frames))]
            raw_masks = torch.zeros((len(frames), gh, gw))
        overlay = masks_to_tubelet_grid(raw_masks, t_grid, gh, gw)
        # Apply exactly the same merged-patch mask before the clean visual encoding.
        pixel_mask = F.interpolate(overlay.view(t_grid, 1, gh, gw), size=frames.shape[1:3], mode='nearest')
        pixel_mask = pixel_mask.repeat_interleave(2, dim=0).permute(0, 2, 3, 1).numpy().astype(bool)
        clean_frames = np.where(pixel_mask, np.uint8(127), frames)
        pixels, grid = patchify_video_qwen25vl(frames, self.patch_size, 2, self.merge_size)
        clean_pixels, _ = patchify_video_qwen25vl(clean_frames, self.patch_size, 2, self.merge_size)
        residuals = compute_subtubelet_pixel_residuals(frames, t_grid, gh, gw)
        if sample.fps is None:
            residuals.zero_()  # Sparse caches do not supply adjacent source-frame pairs.
        else:
            residuals[:, :, 3] *= sample.adjacent[:, None]
        masks = {}
        kind = record.get('temporal_annotation_kind')
        if kind in ('visual_manipulation', 'cross_modal_conflict'):
            mask = spans_to_tubelet_mask(record.get('temporal_spans'), tubelet_intervals=sample.exact_windows)
            if mask is not None:
                masks['visual' if kind == 'visual_manipulation' else 'context'] = mask
        visual = record['visual_manipulation_target']
        in_scene_text, screen_overlay_text = format_separated_ocr_text(
            locked, scene_boxes, fallback_raw_text=ocr_text, frame_times=sample.times
        )
        rng = random.Random(self.seed + index*7919 + self.epoch*104729)
        # Context dropout creates a visual-auxiliary example. It never trains a verdict or
        # explanation that relies on the observations removed from this example.
        drop_ext = bool(any(v is not None for v in record['visual_evidence_targets']) and
                        self.context_dropout_prob > 0.0 and rng.random() < self.context_dropout_prob)
        ev_str = format_evidence_passages(record)
        text_visual_block, text_context_block = build_causal_prompt_blocks(
            record=record,
            in_scene_text=in_scene_text,
            screen_overlay_text=screen_overlay_text,
            evidence_text=ev_str,
            frame_times=sample.times,
            drop_external_context=drop_ext,
        )
        text = build_dsva_text_sections(record, ocr_text, ev_str)
        text += '\n[SAMPLED FRAME TIMES (seconds)]: ' + json.dumps(sample.times) + '\n'
        item = {
            'sample_id': record['sample_id'], 'dataset': record.get('dataset', 'unknown'),
            'evaluation_pair_id': record.get('evaluation_pair_id'),
            'evaluation_condition': record.get('evaluation_condition'),
            'source_video_id': record.get('source_video_id'),
            'claim_text': str(record.get('claim') or '[No caption supplied]')[:600],
            'expected_verdict': record['expected_verdict'],
            'verdict_target': float(record['expected_verdict'] == 'fake'),
            'mechanism_targets': [-1.0 if v is None else v for v in record['mechanism_targets']],
            'mechanism_weights': [0.0]*3 if drop_ext else record['mechanism_weights'],
            'mechanism_source': record.get('mechanism_source', 'annotation'),
            'mechanism_label_sources': record.get('mechanism_label_sources', ['annotation']*3),
            'visual_evidence_targets': [-1.0 if v is None else v for v in record['visual_evidence_targets']],
            'visual_evidence_weights': record['visual_evidence_weights'],
            'visual_target': -1.0 if visual is None else visual,
            'authentic_pixels': None if visual is None else visual == 0,
            'temporal_mask': masks, 'temporal_spans': record.get('temporal_spans', []),
            'temporal_annotation_kind': kind, 'tubelet_intervals': sample.exact_windows,
            'frame_times': sample.times, 'duration_seconds': sample.duration,
            'second_per_grid_t': (float(np.median(np.diff(sample.times[::2])))
                                  if sample.fps and t_grid > 1 else 1.0),
            'pixel_values_video': pixels, 'context_pixel_values_video': clean_pixels,
            'video_grid_thw': grid, 'pixel_residuals': residuals, 'overlay_mask': overlay,
            'adjacent_tubelets': sample.adjacent,
            'video_tubelet_times': torch.tensor([x[0] for x in sample.exact_windows]) if sample.exact_windows else None,
            'scan_features': scan_data['features'] if scan_data is not None else None,
            'scan_times': scan_data['times'] if scan_data is not None else None,
            'scan_unmasked_ratios': scan_data['unmasked_ratios'] if scan_data is not None else None,
            'text_visual_block': text_visual_block,
            'text_context_block': text_context_block,
            'text_body': text,
            'target_text': (json.dumps({'verdict': record['expected_verdict']}) if drop_ext else record['distill_target_text']),
            'verdict_weight': 0.0 if drop_ext else 1.0,
            'explanation_weight': 0.0 if drop_ext else float(record.get('explanation_weight', bool(record.get('verified_explanation')))),
        }

        # Paired programmatic synthetic banner consistency (target claim and host verdict remain unchanged)
        if self.banner_aug_prob > 0.0 and rng.random() < self.banner_aug_prob:
            distractor_claim = item['claim_text']
            if len(self.records) > 1:
                other = self.records[rng.randrange(len(self.records))]
                if other.get('claim'):
                    distractor_claim = str(other['claim'])[:56]
            aug_frames, syn_boxes = render_synthetic_banner_on_frames(
                frames, banner_text=distractor_claim, seed=self.seed + index * 31 + self.epoch
            )
            syn_raw_masks = rasterize_overlay_masks(syn_boxes, len(aug_frames), gh, gw)
            combined_raw = torch.maximum(raw_masks, syn_raw_masks)
            combined_overlay = masks_to_tubelet_grid(combined_raw, t_grid, gh, gw)
            p_mask = F.interpolate(combined_overlay.view(t_grid, 1, gh, gw), size=aug_frames.shape[1:3], mode='nearest')
            p_mask = p_mask.repeat_interleave(2, dim=0).permute(0, 2, 3, 1).numpy().astype(bool)
            paired_clean = np.where(p_mask, np.uint8(127), aug_frames)
            paired_pixels, _ = patchify_video_qwen25vl(paired_clean, self.patch_size, 2, self.merge_size)
            item['banner_paired_context_pixels'] = paired_pixels
            item['banner_paired_overlay_mask'] = combined_overlay

        # Synthetic cuts supervise an auxiliary branch only, never the truth label or rationale.
        donors = [r for r in self.records if r.get('source_video_id') != record.get('source_video_id')]
        if self.splice_prob and donors and rng.random() < self.splice_prob:
            donor = sample_record_video(rng.choice(donors), self.num_frames, self.target_hw)
            auxiliary = frames.copy()
            t = rng.randrange(min(t_grid, len(donor.frames)//2))
            auxiliary[2*t+1] = donor.frames[2*t+1]
            item['auxiliary_video_pixels'], _ = patchify_video_qwen25vl(auxiliary, self.patch_size, 2, self.merge_size)
            item['auxiliary_temporal_mask'] = torch.zeros(t_grid)
            item['auxiliary_temporal_mask'][t] = 1
            item['auxiliary_pixel_residuals'] = compute_subtubelet_pixel_residuals(auxiliary, t_grid, gh, gw)
        return item


class DSVACollator:
    def __init__(self, tokenizer, video_token_id, forensic_token_id, context_token_id,
                 vision_start_token_id=None, vision_end_token_id=None,
                 num_forensic_queries=16, num_context_queries=16, merge_size=2,
                 max_text_tokens=768, include_labels=True, include_native_video_tokens=True,
                 vis_status_token_id=None):
        self.tokenizer = getattr(tokenizer, 'tokenizer', tokenizer)
        self.video_token_id, self.forensic_token_id, self.context_token_id = video_token_id, forensic_token_id, context_token_id
        self.vision_start_token_id, self.vision_end_token_id = vision_start_token_id, vision_end_token_id
        self.vis_status_token_id = vis_status_token_id
        self.num_forensic_queries, self.num_context_queries = num_forensic_queries, num_context_queries
        self.merge_size, self.max_text_tokens, self.include_labels = merge_size, max_text_tokens, include_labels
        self.include_native_video_tokens = include_native_video_tokens
        self.pad_token_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id
        self.eos_token_id = self.tokenizer.eos_token_id
        vocab = self.tokenizer.get_vocab() if hasattr(self.tokenizer, 'get_vocab') else {}
        self.use_chatml = '<|im_start|>' in vocab and '<|im_end|>' in vocab
        self.im_end_token_id = vocab.get('<|im_end|>')

    def _encode_text(self, text, max_len=None):
        ids = list(self.tokenizer.encode(text, add_special_tokens=False))
        return ids if max_len is None else ids[:max_len]

    def _build_prompt_ids(self, item, num_video_tokens):
        ids = self._encode_text('<|im_start|>user\n') if self.use_chatml else []
        if self.include_native_video_tokens:
            if self.vision_start_token_id is not None:
                ids.append(self.vision_start_token_id)
            ids += [self.video_token_id]*num_video_tokens
            if self.vision_end_token_id is not None:
                ids.append(self.vision_end_token_id)
        if self.num_context_queries:
            ids += self._encode_text('\n[CLEAN_SCENE_STREAM]: ') + [self.context_token_id]*self.num_context_queries

        vis_idx_rel = -1
        if item.get('text_visual_block') is not None and item.get('text_context_block') is not None:
            # Causal Block 1: clean scene + in-scene text + claim -> <|vis_status|>
            half_budget = max(128, self.max_text_tokens // 2)
            ids += self._encode_text('\n' + item['text_visual_block'], half_budget)
            if self.vis_status_token_id is not None:
                ids.append(int(self.vis_status_token_id))
                vis_idx_rel = len(ids) - 1
            # Causal Block 2: optional forensic stream + screen overlays + audio + external web evidence
            if self.num_forensic_queries:
                ids += self._encode_text('\n[FORENSIC_STREAM]: ') + [self.forensic_token_id]*self.num_forensic_queries
            rem_budget = max(128, self.max_text_tokens - half_budget)
            ids += self._encode_text(item['text_context_block'], rem_budget)
        else:
            # Backward-compatible path for items providing flat text_body
            if self.num_forensic_queries:
                ids += self._encode_text('\n[FORENSIC_STREAM]: ') + [self.forensic_token_id]*self.num_forensic_queries
            ids += self._encode_text('\n')
            ids += self._encode_text(item['text_body'], self.max_text_tokens)
            # Legacy flat prompts have no isolated visual boundary.
        return ids, vis_idx_rel

    def _target(self, item):
        payload = json.loads(item['target_text'])
        # Encode complete fields, not a truncated JSON prefix. Verdict comes first.
        payload = {'verdict': payload['verdict'], **{k: v for k, v in payload.items() if k != 'verdict'}}
        ids, verdict, explanation = [], [], []
        def append(text, is_verdict=False, weight=0.0):
            tokens = self._encode_text(text)
            ids.extend(tokens); verdict.extend([is_verdict and item.get('verdict_weight', 1.0) > 0]*len(tokens)); explanation.extend([weight]*len(tokens))
        append('{', True)
        for i, (key, value) in enumerate(payload.items()):
            if key == 'findings':
                value = str(value)[:600]
            weight = item.get('explanation_weight', 0.0) if key == 'findings' else (
                min(item.get('mechanism_weights', [1.0]*3)) if key == 'active_mechanisms' else 1.0)
            append((', ' if i else '') + json.dumps(key) + ': ' + json.dumps(value, ensure_ascii=False),
                   key == 'verdict', 0.0 if key == 'verdict' else weight)
        append('}', True)
        stop = self.im_end_token_id if self.im_end_token_id is not None else self.eos_token_id
        if stop is not None:
            ids.append(stop); verdict.append(item.get('verdict_weight', 1.0) > 0); explanation.append(0.0)
        return ids, verdict, explanation

    def __call__(self, items):
        if any(i.get('_deferred_selection') for i in items):
            if not all(i.get('_deferred_selection') for i in items):
                raise ValueError('Cannot mix deferred and prepared video inputs')
            return {'deferred_items': items}
        rows, label_rows, verdict_rows, explanation_rows, prompt_lengths, vis_rel_indices = [], [], [], [], [], []
        claim_id_list = []
        suffix = self._encode_text('<|im_end|>\n<|im_start|>assistant\n') if self.use_chatml else []
        for item in items:
            t, h, w = item['video_grid_thw'].tolist()
            prompt, vis_rel = self._build_prompt_ids(item, t*(h//self.merge_size)*(w//self.merge_size))
            prompt += suffix
            prompt_lengths.append(len(prompt))
            vis_rel_indices.append(vis_rel)
            c_txt = item.get('claim_text') or item.get('text_body', '')[:128]
            claim_id_list.append(torch.tensor(self._encode_text(c_txt, 96) or [self.pad_token_id], dtype=torch.long))
            target, vmask, eweights = self._target(item) if self.include_labels else ([], [], [])
            rows.append(prompt+target)
            label_rows.append([-100]*len(prompt)+target)
            verdict_rows.append([False]*len(prompt)+vmask)
            explanation_rows.append([0.0]*len(prompt)+eweights)
        length = max(map(len, rows))
        ids = torch.full((len(items), length), self.pad_token_id, dtype=torch.long)
        attention = torch.zeros_like(ids)
        labels = torch.full_like(ids, -100)
        verdict_mask = torch.zeros_like(ids, dtype=torch.bool)
        explanation_weights = torch.zeros_like(ids, dtype=torch.float32)
        last, vis_abs = [], []
        for i, row in enumerate(rows):
            start = 0 if self.include_labels else length-len(row)
            stop = start+len(row)
            ids[i, start:stop] = torch.tensor(row)
            attention[i, start:stop] = 1
            labels[i, start:stop] = torch.tensor(label_rows[i])
            verdict_mask[i, start:stop] = torch.tensor(verdict_rows[i])
            explanation_weights[i, start:stop] = torch.tensor(explanation_rows[i])
            last.append(start+prompt_lengths[i]-1)
            vis_abs.append(start + vis_rel_indices[i] if vis_rel_indices[i] >= 0 else -1)
        batch = {
            'input_ids': ids, 'attention_mask': attention,
            'mm_token_type_ids': (ids == self.video_token_id).to(torch.int32)*2,
            'prompt_last_indices': torch.tensor(last),
            'vis_status_indices': torch.tensor(vis_abs, dtype=torch.long),
            'claim_input_ids': claim_id_list,
            'pixel_values_videos': torch.cat([i['pixel_values_video'] for i in items]),
            'context_pixel_values_videos': torch.cat([i.get('context_pixel_values_video', i['pixel_values_video']) for i in items]),
            'video_grid_thw': torch.stack([i['video_grid_thw'] for i in items]),
            'second_per_grid_ts': torch.tensor([i['second_per_grid_t'] for i in items]),
            'pixel_residuals': [i.get('pixel_residuals') for i in items],
            'overlay_masks': [i.get('overlay_mask') for i in items],
            'adjacent_tubelets': [i.get('adjacent_tubelets') for i in items],
            'video_tubelet_times': [i.get('video_tubelet_times') for i in items],
            'scan_features': [i.get('scan_features') for i in items],
            'scan_times': [i.get('scan_times') for i in items],
            'scan_unmasked_ratios': [i.get('scan_unmasked_ratios') for i in items],
            'banner_paired_context_pixels': [i.get('banner_paired_context_pixels') for i in items],
            'banner_paired_overlay_masks': [i.get('banner_paired_overlay_mask') for i in items],
            'verdict_targets': torch.tensor([i['verdict_target'] for i in items]),
            'mechanism_targets': torch.tensor([i['mechanism_targets'] for i in items]),
            'mechanism_weights': torch.tensor([i.get('mechanism_weights', [float(x >= 0) for x in i['mechanism_targets']]) for i in items]),
            'visual_evidence_targets': torch.tensor([i.get('visual_evidence_targets', [-1.0, -1.0]) for i in items], dtype=torch.float32),
            'visual_evidence_weights': torch.tensor([i.get('visual_evidence_weights', [0.0, 0.0]) for i in items], dtype=torch.float32),
            'visual_targets': torch.tensor([i.get('visual_target', -1.0) for i in items]),
            'authentic_pixels': torch.tensor([-1.0 if i.get('authentic_pixels') is None else float(i['authentic_pixels']) for i in items]),
            'temporal_masks': [i.get('temporal_mask') for i in items],
            'auxiliary_video_pixels': [i.get('auxiliary_video_pixels') for i in items],
            'auxiliary_temporal_masks': [i.get('auxiliary_temporal_mask') for i in items],
            'auxiliary_pixel_residuals': [i.get('auxiliary_pixel_residuals') for i in items],
        }
        for key, field, default in (
            ('sample_ids', 'sample_id', None), ('datasets', 'dataset', 'unknown'),
            ('source_video_ids', 'source_video_id', None), ('expected_verdicts', 'expected_verdict', None),
            ('temporal_spans', 'temporal_spans', []), ('durations', 'duration_seconds', 0.0),
            ('tubelet_intervals', 'tubelet_intervals', None), ('frame_times', 'frame_times', []),
            ('mechanism_sources', 'mechanism_source', 'annotation'),
            ('mechanism_label_sources', 'mechanism_label_sources', ['annotation']*3),
            ('temporal_annotation_kinds', 'temporal_annotation_kind', None),
        ):
            batch[key] = [i.get(field, default) for i in items]
        if self.include_labels:
            batch.update(labels=labels, verdict_token_mask=verdict_mask,
                         explanation_token_weights=explanation_weights)
        return batch
