"""Disentangled Spatiotemporal Visual Adapter (DSVA) and structured learning modules."""

from .banner_detector import BannerClassifier, classify_ocr_boxes, compute_ocr_box_features
from .dsva_adapter import DSVAAdapter, DSVAConfig, DSVAOutputs
from .dsva_qwen_vl import (
    CONTEXT_PAD_TOKEN,
    FORENSIC_PAD_TOKEN,
    VIS_STATUS_TOKEN,
    DSVALossBreakdown,
    DSVAModelOutput,
    Qwen25VLWithDSVA,
    get_vis_status_token_id,
    parse_structured_prediction,
    register_dsva_special_tokens,
)
from .lora import LoRALinear, apply_lora, trainable_parameter_summary
from .temporal_selector import ClaimTemporalSelector, TemporalSelection

__all__ = [
    'BannerClassifier',
    'CONTEXT_PAD_TOKEN',
    'ClaimTemporalSelector',
    'FORENSIC_PAD_TOKEN',
    'VIS_STATUS_TOKEN',
    'DSVAAdapter',
    'DSVAConfig',
    'DSVALossBreakdown',
    'DSVAModelOutput',
    'DSVAOutputs',
    'LoRALinear',
    'Qwen25VLWithDSVA',
    'TemporalSelection',
    'apply_lora',
    'classify_ocr_boxes',
    'compute_ocr_box_features',
    'get_vis_status_token_id',
    'parse_structured_prediction',
    'register_dsva_special_tokens',
    'trainable_parameter_summary',
]
