"""
Quantization module for CLIP models.
"""

from .base import BaseQuantizer, QuantizationResult
from .fp16 import FP16Quantizer
from .int8 import INT8Quantizer
from .int4 import INT4Quantizer

__all__ = [
    "BaseQuantizer",
    "QuantizationResult",
    "FP16Quantizer",
    "INT8Quantizer",
    "INT4Quantizer",
]
