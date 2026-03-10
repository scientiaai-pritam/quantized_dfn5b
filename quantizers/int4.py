"""
INT4 Quantizer for CLIP models using bitsandbytes.

Reduces model size by ~87.5% with ~1-3% accuracy degradation.
"""

import torch
import torch.nn as nn
import time
import logging
from typing import Any, Optional, Dict, Tuple
from pathlib import Path
import os

from .base import BaseQuantizer, QuantizationResult

logger = logging.getLogger(__name__)

# Check for bitsandbytes availability
BNB_AVAILABLE = False
try:
    import bitsandbytes as bnb
    BNB_AVAILABLE = True
    logger.info("bitsandbytes is available")
except ImportError:
    logger.warning("bitsandbytes not available. INT4 quantization will be limited.")


class INT4Quantizer(BaseQuantizer):
    """
    INT4 quantization for CLIP models using bitsandbytes.
    
    Features:
    - Reduces model size by ~87.5% (from FP32)
    - Uses NF4 (NormalFloat4) or FP4 quantization
    - Double quantization for additional memory savings
    - Computation can be done in FP16/BF16
    
    Note: This quantizer loads the model with quantization applied at load time,
    rather than quantizing an existing model.
    """
    
    def __init__(
        self,
        output_dir: Path = Path("quantized_models"),
        device: str = "auto",
        quantization_method: str = "bnb",
        compute_dtype: str = "float16",
        use_double_quant: bool = True,
        quant_type: str = "nf4",
        enable_cpu_offload: bool = False,
        calibration_samples: int = 100,
        seed: int = 42,
    ):
        """
        Initialize INT4 quantizer.
        
        Args:
            output_dir: Directory to save quantized models
            device: Target device
            quantization_method: Quantization method ("bnb")
            compute_dtype: Data type for computation ("float16", "bfloat16")
            use_double_quant: Use nested quantization for memory savings
            quant_type: Quantization type ("nf4", "fp4")
            enable_cpu_offload: Enable fp32 CPU offload for constrained VRAM
            calibration_samples: Number of calibration samples
            seed: Random seed
        """
        super().__init__(
            output_dir=output_dir,
            device=device,
            calibration_samples=calibration_samples,
            seed=seed,
        )
        
        self.quantization_method = quantization_method
        self.compute_dtype = self._parse_dtype(compute_dtype)
        self.use_double_quant = use_double_quant
        self.quant_type = quant_type
        self.enable_cpu_offload = enable_cpu_offload
        
        # Validate settings
        if quantization_method == "bnb" and not BNB_AVAILABLE:
            raise RuntimeError(
                "bitsandbytes is not available. "
                "Install it with: pip install bitsandbytes"
            )
        
        if quant_type not in ["nf4", "fp4"]:
            raise ValueError(f"Unknown quant_type: {quant_type}. Use 'nf4' or 'fp4'.")
    
    def _parse_dtype(self, dtype_str: str) -> torch.dtype:
        """Parse dtype string to torch dtype."""
        dtype_map = {
            "float16": torch.float16,
            "fp16": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float32": torch.float32,
            "fp32": torch.float32,
        }
        return dtype_map.get(dtype_str.lower(), torch.float16)
    
    def get_precision(self) -> str:
        return "int4"
    
    def quantize(
        self,
        model: torch.nn.Module,
        processor: Any,
    ) -> QuantizationResult:
        """
        Load model directly with INT4 quantization using BitsAndBytesConfig.
        
        Args:
            model: The original FP32 model (for size comparison)
            processor: The CLIP processor
        
        Returns:
            QuantizationResult with quantized model
        """
        logger.info(f"Starting INT4 quantization ({self.quant_type})")
        start_time = time.time()
        
        try:
            from transformers import BitsAndBytesConfig, CLIPModel
            from config import MODEL_NAME
            
            # Get original model size
            original_size = self.get_model_size_mb(model)
            logger.info(f"Original model size: {original_size:.2f} MB")
            
            # Free the original model to save memory BEFORE loading INT4
            logger.info("Freeing FP32 model memory...")
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
            
            import gc
            gc.collect()
            
            # Configure quantization with CPU offload enabled for low-memory GPUs
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type=self.quant_type,
                bnb_4bit_compute_dtype=self.compute_dtype,
                bnb_4bit_use_double_quant=self.use_double_quant,
                llm_int8_enable_fp32_cpu_offload=self.enable_cpu_offload,
            )
            
            logger.info(f"Loading model with INT4 quantization ({self.quant_type})...")
            
            # In performance mode, keep all modules on GPU to avoid CPU/GPU transfer stalls.
            if self.enable_cpu_offload:
                quantized_model = CLIPModel.from_pretrained(
                    MODEL_NAME,
                    quantization_config=bnb_config,
                    local_files_only=True,
                    device_map="auto",
                    torch_dtype=self.compute_dtype,
                    max_memory={0: "3GB", "cpu": "8GB"},
                )
            else:
                quantized_model = CLIPModel.from_pretrained(
                    MODEL_NAME,
                    quantization_config=bnb_config,
                    local_files_only=True,
                    device_map={"": 0},
                    torch_dtype=self.compute_dtype,
                )
            
            quantized_model.eval()
            
            # Estimate quantized model size
            quantized_size = self._estimate_quantized_size(quantized_model)
            logger.info(f"Estimated quantized model size: {quantized_size:.2f} MB")
            
            # Calculate compression ratio
            compression_ratio = original_size / quantized_size if quantized_size > 0 else 0
            
            quantization_time = time.time() - start_time
            logger.info(f"Quantization completed in {quantization_time:.2f} seconds")
            
            return QuantizationResult(
                success=True,
                model=quantized_model,
                original_size_mb=original_size,
                quantized_size_mb=quantized_size,
                compression_ratio=compression_ratio,
                quantization_time_seconds=quantization_time,
                precision=self.get_precision(),
                metadata={
                    "quantization_method": self.quantization_method,
                    "quant_type": self.quant_type,
                    "compute_dtype": str(self.compute_dtype),
                    "use_double_quant": self.use_double_quant,
                    "enable_cpu_offload": self.enable_cpu_offload,
                },
            )
            
        except Exception as e:
            logger.error(f"INT4 quantization failed: {e}")
            import traceback
            traceback.print_exc()
            return QuantizationResult(
                success=False,
                error_message=str(e),
                precision=self.get_precision(),
            )
    
    def _estimate_quantized_size(self, model: torch.nn.Module) -> float:
        """
        Estimate the size of the quantized model.
        
        For INT4, each weight is stored in 4 bits (0.5 bytes),
        plus some overhead for quantization parameters.
        """
        total_params = 0
        quantized_params = 0
        
        for name, param in model.named_parameters():
            total_params += param.numel()
            # 4-bit params are stored differently
            if hasattr(param, 'quant_state'):
                quantized_params += param.numel()
        
        # INT4 weights: 0.5 bytes per parameter
        # Overhead for quantization scales: ~0.1 bytes per parameter
        bytes_per_param = 0.5 + 0.1
        
        # Add buffer sizes (usually small, kept in higher precision)
        buffer_size = sum(b.numel() * b.element_size() for b in model.buffers())
        
        size_mb = (total_params * bytes_per_param + buffer_size) / (1024 * 1024)
        return size_mb
    
    def save_quantized_model(
        self,
        model: torch.nn.Module,
        processor: Any,
        output_name: str = "clip-int4",
    ) -> Path:
        """
        Save the INT4 quantized model.
        
        Note: INT4 models saved via bitsandbytes can only be loaded
        with bitsandbytes on CUDA devices.
        
        Args:
            model: Quantized model
            processor: CLIP processor
            output_name: Output directory name
        
        Returns:
            Path to saved model
        """
        output_path = self.output_dir / output_name
        
        logger.info(f"Saving INT4 model to {output_path}")
        
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save model with quantization config preserved
        model.save_pretrained(output_path, safe_serialization=True)
        
        # Save processor
        if processor is not None and hasattr(processor, 'save_pretrained'):
            processor.save_pretrained(output_path)
        
        # Save metadata
        import json
        metadata = {
            "precision": "int4",
            "quantization_method": self.quantization_method,
            "quant_type": self.quant_type,
            "compute_dtype": str(self.compute_dtype),
            "use_double_quant": self.use_double_quant,
            "enable_cpu_offload": self.enable_cpu_offload,
            "quantizer": "INT4Quantizer",
            "requires_bitsandbytes": True,
        }
        with open(output_path / "quantization_metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)
        
        logger.info(f"Model saved to {output_path}")
        return output_path


def create_quantized_model_for_inference(
    model_name: str,
    precision: str = "int4",
    device: str = "cuda",
    quant_type: str = "nf4",
    use_double_quant: bool = True,
    enable_cpu_offload: bool = False,
) -> Tuple[torch.nn.Module, Any]:
    """
    Convenience function to create a quantized model for inference.
    
    Args:
        model_name: HuggingFace model name or path
        precision: Quantization precision ("fp16", "int8", "int4")
        device: Target device
    
    Returns:
        Tuple of (model, processor)
    """
    from transformers import CLIPModel, CLIPProcessor, BitsAndBytesConfig
    
    logger.info(f"Loading {model_name} with {precision} precision")
    
    if precision == "fp16":
        model = CLIPModel.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map="auto",
        )
    
    elif precision == "bf16":
        model = CLIPModel.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
    
    elif precision == "int8":
        bnb_config = BitsAndBytesConfig(
            load_in_8bit=True,
        )
        model = CLIPModel.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map="auto",
        )
    
    elif precision == "int4":
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=quant_type,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=use_double_quant,
            llm_int8_enable_fp32_cpu_offload=enable_cpu_offload,
        )
        device_map = {"": 0} if device == "cuda" and not enable_cpu_offload else "auto"
        model = CLIPModel.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map=device_map,
        )
    
    else:
        raise ValueError(f"Unknown precision: {precision}")
    
    model.eval()
    processor = CLIPProcessor.from_pretrained(model_name)
    
    return model, processor
