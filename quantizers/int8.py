"""
INT8 Quantizer for CLIP models.

Reduces model size by ~75% with typically <1% accuracy drop.
"""

import torch
import torch.nn as nn
import time
import logging
from typing import Any, Optional, Dict, List
from pathlib import Path
from collections import OrderedDict

from .base import BaseQuantizer, QuantizationResult

logger = logging.getLogger(__name__)


class INT8Quantizer(BaseQuantizer):
    """
    INT8 quantization for CLIP models.
    
    Features:
    - Reduces model size by ~75%
    - Typically <1% accuracy degradation
    - Supports both dynamic and static quantization
    - Per-channel quantization for better accuracy
    """
    
    # Layers to quantize for vision models
    QUANTIZABLE_LAYERS = [
        nn.Linear,
        nn.Conv2d,
    ]
    
    # Layers to skip (sensitive to quantization)
    SKIP_LAYERS = [
        "embedding",
        "embeddings",
        "position_embedding",
        "class_embedding",
        "patch_embedding",
    ]
    
    def __init__(
        self,
        output_dir: Path = Path("quantized_models"),
        device: str = "auto",
        quantization_type: str = "dynamic",
        per_channel: bool = True,
        calibration_samples: int = 256,
        seed: int = 42,
    ):
        """
        Initialize INT8 quantizer.
        
        Args:
            output_dir: Directory to save quantized models
            device: Target device
            quantization_type: "dynamic" or "static"
            per_channel: Use per-channel quantization
            calibration_samples: Number of calibration samples for static quantization
            seed: Random seed
        """
        super().__init__(
            output_dir=output_dir,
            device=device,
            calibration_samples=calibration_samples,
            seed=seed,
        )
        self.quantization_type = quantization_type
        self.per_channel = per_channel
        
        if quantization_type not in ["dynamic", "static"]:
            raise ValueError(f"Unknown quantization type: {quantization_type}")
        
        if quantization_type == "static" and device == "cuda":
            logger.warning(
                "Static quantization is primarily supported on CPU. "
                "Results on CUDA may vary."
            )
    
    def get_precision(self) -> str:
        return "int8"
    
    def quantize(
        self,
        model: torch.nn.Module,
        processor: Any,
    ) -> QuantizationResult:
        """
        Quantize model to INT8.
        
        Args:
            model: The CLIP model to quantize
            processor: The CLIP processor
        
        Returns:
            QuantizationResult with quantized model
        """
        logger.info(f"Starting INT8 {self.quantization_type} quantization")
        start_time = time.time()
        
        try:
            # Get original model size
            original_size = self.get_model_size_mb(model)
            logger.info(f"Original model size: {original_size:.2f} MB")
            
            if self.quantization_type == "dynamic":
                quantized_model = self._dynamic_quantize(model)
            else:
                quantized_model = self._static_quantize(model, processor)
            
            # Get quantized model size
            quantized_size = self.get_model_size_mb(quantized_model)
            logger.info(f"Quantized model size: {quantized_size:.2f} MB")
            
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
                    "quantization_type": self.quantization_type,
                    "per_channel": self.per_channel,
                    "device": str(self.device),
                },
            )
            
        except Exception as e:
            logger.error(f"INT8 quantization failed: {e}")
            import traceback
            traceback.print_exc()
            return QuantizationResult(
                success=False,
                error_message=str(e),
                precision=self.get_precision(),
            )
    
    def _dynamic_quantize(self, model: torch.nn.Module) -> torch.nn.Module:
        """
        Apply dynamic INT8 quantization.
        
        Dynamic quantization quantizes weights statically but 
        activations dynamically at runtime.
        """
        logger.info("Applying dynamic INT8 quantization")
        
        # Prepare model for quantization
        model = self._prepare_model_for_quantization(model)
        
        # Define quantization configuration
        qconfig = torch.quantization.get_default_qconfig('x86') if self.per_channel else \
                  torch.quantization.get_default_qconfig('default')
        
        # Get quantizable layer types
        qconfig_spec = {
            nn.Linear: qconfig,
            nn.Conv2d: qconfig,
        }
        
        # Apply dynamic quantization
        quantized_model = torch.quantization.quantize_dynamic(
            model,
            qconfig_spec=qconfig_spec,
            dtype=torch.qint8,
        )
        
        quantized_model.eval()
        
        return quantized_model
    
    def _static_quantize(
        self,
        model: torch.nn.Module,
        processor: Any,
    ) -> torch.nn.Module:
        """
        Apply static INT8 quantization.
        
        Static quantization quantizes both weights and activations
        using calibration data.
        """
        logger.info("Applying static INT8 quantization")
        
        # Move to CPU for static quantization
        model = model.cpu()
        
        # Prepare model for quantization
        model = self._prepare_model_for_quantization(model)
        
        # Set qconfig
        qconfig = torch.quantization.get_default_qconfig('x86')
        model.qconfig = qconfig
        
        # Fuse modules for better quantization
        model = self._fuse_modules(model)
        
        # Prepare for quantization
        torch.quantization.prepare(model, inplace=True)
        
        # Calibrate with data
        logger.info(f"Calibrating with {self.calibration_samples} samples")
        self._calibrate(model, processor)
        
        # Convert to quantized model
        torch.quantization.convert(model, inplace=True)
        
        model.eval()
        
        return model
    
    def _prepare_model_for_quantization(self, model: torch.nn.Module) -> torch.nn.Module:
        """Prepare model for quantization by setting eval mode and handling special cases."""
        model.eval()
        
        # Handle model architecture specifics
        # For CLIP models, we need to be careful with the vision and text encoders
        
        return model
    
    def _fuse_modules(self, model: torch.nn.Module) -> torch.nn.Module:
        """
        Fuse modules for better quantization performance.
        
        Common fusions:
        - Conv + BN + ReLU
        - Linear + ReLU
        """
        logger.info("Fusing modules for quantization")
        
        # For transformer models, fusion is typically limited
        # since most layers are separated by normalization
        
        return model
    
    def _calibrate(
        self,
        model: torch.nn.Module,
        processor: Any,
    ) -> None:
        """Run calibration to determine activation scales."""
        from model_loader import get_dummy_inputs
        from config import CALIBRATION_PROMPTS
        from PIL import Image
        import numpy as np
        
        model.eval()
        
        with torch.no_grad():
            for i in range(self.calibration_samples):
                # Create varied calibration inputs
                image = Image.fromarray(
                    np.random.randint(0, 255, (378, 378, 3), dtype=np.uint8)
                )
                text = CALIBRATION_PROMPTS[i % len(CALIBRATION_PROMPTS)]
                
                inputs = processor(
                    images=image,
                    text=text,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                )
                
                # Run forward pass for calibration
                _ = model(**inputs)
                
                if (i + 1) % 50 == 0:
                    logger.info(f"Calibration: {i + 1}/{self.calibration_samples}")
        
        logger.info("Calibration complete")
    
    def _get_quantizable_modules(
        self,
        model: torch.nn.Module,
    ) -> Dict[str, torch.nn.Module]:
        """Get dictionary of modules that can be quantized."""
        quantizable = OrderedDict()
        
        for name, module in model.named_modules():
            # Check if module is quantizable
            if any(isinstance(module, layer_type) for layer_type in self.QUANTIZABLE_LAYERS):
                # Check if module should be skipped
                if not any(skip in name.lower() for skip in self.SKIP_LAYERS):
                    quantizable[name] = module
        
        return quantizable
    
    def save_quantized_model(
        self,
        model: torch.nn.Module,
        processor: Any,
        output_name: str = "clip-int8",
    ) -> Path:
        """
        Save the INT8 quantized model.
        
        Args:
            model: Quantized model
            processor: CLIP processor
            output_name: Output directory name
        
        Returns:
            Path to saved model
        """
        output_path = self.output_dir / output_name
        
        logger.info(f"Saving INT8 model to {output_path}")
        
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save quantized model state dict
        torch.save(model.state_dict(), output_path / "pytorch_model.bin")
        
        # Save processor
        if processor is not None and hasattr(processor, 'save_pretrained'):
            processor.save_pretrained(output_path)
        
        # Save metadata
        import json
        metadata = {
            "precision": "int8",
            "quantization_type": self.quantization_type,
            "per_channel": self.per_channel,
            "quantizer": "INT8Quantizer",
        }
        with open(output_path / "quantization_metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)
        
        # Save config (needed for loading)
        if hasattr(model, 'config'):
            model.config.save_pretrained(output_path)
        
        logger.info(f"Model saved to {output_path}")
        return output_path


class TorchScriptINT8Quantizer(INT8Quantizer):
    """
    INT8 quantizer using TorchScript for optimized inference.
    
    This quantizer produces TorchScript models that are optimized
    for deployment on CPU with maximum performance.
    """
    
    def quantize(
        self,
        model: torch.nn.Module,
        processor: Any,
    ) -> QuantizationResult:
        """
        Quantize model to TorchScript INT8.
        """
        logger.info("Starting TorchScript INT8 quantization")
        start_time = time.time()
        
        try:
            original_size = self.get_model_size_mb(model)
            
            # Apply quantization
            if self.quantization_type == "dynamic":
                quantized_model = self._dynamic_quantize(model)
            else:
                quantized_model = self._static_quantize(model, processor)
            
            # Trace the model for TorchScript
            logger.info("Tracing model for TorchScript")
            quantized_model = self._trace_model(quantized_model, processor)
            
            quantized_size = self.get_model_size_mb(quantized_model)
            compression_ratio = original_size / quantized_size if quantized_size > 0 else 0
            
            quantization_time = time.time() - start_time
            
            return QuantizationResult(
                success=True,
                model=quantized_model,
                original_size_mb=original_size,
                quantized_size_mb=quantized_size,
                compression_ratio=compression_ratio,
                quantization_time_seconds=quantization_time,
                precision="int8_torchscript",
                metadata={
                    "quantization_type": self.quantization_type,
                    "per_channel": self.per_channel,
                    "torchscript": True,
                },
            )
            
        except Exception as e:
            logger.error(f"TorchScript INT8 quantization failed: {e}")
            return QuantizationResult(
                success=False,
                error_message=str(e),
                precision="int8_torchscript",
            )
    
    def _trace_model(
        self,
        model: torch.nn.Module,
        processor: Any,
    ) -> torch.jit.ScriptModule:
        """Trace the model to create TorchScript module."""
        from model_loader import get_dummy_inputs
        
        model.eval()
        
        # Get example inputs
        inputs = get_dummy_inputs(processor, "cpu", batch_size=1)
        
        # Create wrapper for tracing
        class ModelWrapper(nn.Module):
            def __init__(self, model):
                super().__init__()
                self.model = model
            
            def forward(
                self,
                input_ids: torch.Tensor,
                attention_mask: torch.Tensor,
                pixel_values: torch.Tensor,
            ):
                return self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    pixel_values=pixel_values,
                )
        
        wrapper = ModelWrapper(model)
        wrapper.eval()
        
        # Trace
        traced = torch.jit.trace(
            wrapper,
            (
                inputs["input_ids"],
                inputs["attention_mask"],
                inputs["pixel_values"],
            ),
        )
        
        return traced
