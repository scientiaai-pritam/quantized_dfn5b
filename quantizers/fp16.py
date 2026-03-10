"""
FP16 (Half Precision) Quantizer for CLIP models.

Reduces memory usage by ~50% with negligible accuracy loss.
"""

import torch
import time
import logging
from typing import Any, Optional
from pathlib import Path

from .base import BaseQuantizer, QuantizationResult

logger = logging.getLogger(__name__)


class FP16Quantizer(BaseQuantizer):
    """
    FP16 quantization for CLIP models.
    
    Features:
    - Reduces model size by ~50%
    - Minimal accuracy degradation (<0.1%)
    - Fast inference on modern GPUs with Tensor Cores
    - Compatible with most deployment scenarios
    """
    
    def __init__(
        self,
        output_dir: Path = Path("quantized_models"),
        device: str = "auto",
        use_bf16: bool = False,
        calibration_samples: int = 100,
        seed: int = 42,
    ):
        """
        Initialize FP16 quantizer.
        
        Args:
            output_dir: Directory to save quantized models
            device: Target device
            use_bf16: Use BFloat16 instead of FP16 (requires Ampere+ GPU)
            calibration_samples: Number of calibration samples (not used for FP16)
            seed: Random seed
        """
        super().__init__(
            output_dir=output_dir,
            device=device,
            calibration_samples=calibration_samples,
            seed=seed,
        )
        self.use_bf16 = use_bf16
        
        # Check device compatibility
        if use_bf16 and self.device == "cuda":
            if not torch.cuda.is_bf16_supported():
                logger.warning(
                    "BFloat16 not supported on this GPU. Falling back to FP16."
                )
                self.use_bf16 = False
    
    def get_precision(self) -> str:
        return "bf16" if self.use_bf16 else "fp16"
    
    def get_dtype(self) -> torch.dtype:
        return torch.bfloat16 if self.use_bf16 else torch.float16
    
    def quantize(
        self,
        model: torch.nn.Module,
        processor: Any,
    ) -> QuantizationResult:
        """
        Convert model to FP16/BF16 precision.
        
        Args:
            model: The CLIP model to quantize
            processor: The CLIP processor
        
        Returns:
            QuantizationResult with quantized model
        """
        logger.info(f"Starting FP16 quantization (bf16={self.use_bf16})")
        start_time = time.time()
        
        try:
            # Get original model size
            original_size = self.get_model_size_mb(model)
            logger.info(f"Original model size: {original_size:.2f} MB")
            
            # Convert to half precision
            dtype = self.get_dtype()
            logger.info(f"Converting to {dtype}")
            
            # Move to CPU first for safe conversion
            model = model.cpu()
            
            # Convert model to half precision
            model = model.to(dtype)
            
            # Move back to target device
            model = model.to(self.device)
            model.eval()
            
            # Get quantized model size
            quantized_size = self.get_model_size_mb(model)
            logger.info(f"Quantized model size: {quantized_size:.2f} MB")
            
            # Calculate compression ratio
            compression_ratio = original_size / quantized_size if quantized_size > 0 else 0
            
            quantization_time = time.time() - start_time
            logger.info(f"Quantization completed in {quantization_time:.2f} seconds")
            
            return QuantizationResult(
                success=True,
                model=model,
                original_size_mb=original_size,
                quantized_size_mb=quantized_size,
                compression_ratio=compression_ratio,
                quantization_time_seconds=quantization_time,
                precision=self.get_precision(),
                metadata={
                    "dtype": str(dtype),
                    "device": str(self.device),
                    "use_bf16": self.use_bf16,
                },
            )
            
        except Exception as e:
            logger.error(f"FP16 quantization failed: {e}")
            return QuantizationResult(
                success=False,
                error_message=str(e),
                precision=self.get_precision(),
            )
    
    def save_quantized_model(
        self,
        model: torch.nn.Module,
        processor: Any,
        output_name: str = "clip-fp16",
    ) -> Path:
        """
        Save the FP16 quantized model.
        
        Args:
            model: Quantized model
            processor: CLIP processor
            output_name: Output directory name
        
        Returns:
            Path to saved model
        """
        output_path = self.output_dir / output_name
        
        logger.info(f"Saving FP16 model to {output_path}")
        
        # Save model with dtype preservation
        model.save_pretrained(
            output_path,
            safe_serialization=True,
        )
        
        # Save processor
        if processor is not None:
            processor.save_pretrained(output_path)
        
        # Save metadata
        import json
        metadata = {
            "precision": self.get_precision(),
            "dtype": str(self.get_dtype()),
            "quantizer": "FP16Quantizer",
        }
        with open(output_path / "quantization_metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)
        
        logger.info(f"Model saved to {output_path}")
        return output_path
    
    @staticmethod
    def load_fp16_model(
        model_path: str,
        device: str = "auto",
        use_bf16: bool = False,
    ) -> tuple:
        """
        Load a previously saved FP16 model.
        
        Args:
            model_path: Path to the saved model
            device: Target device
            use_bf16: Whether to use BF16
        
        Returns:
            Tuple of (model, processor)
        """
        from transformers import CLIPModel, CLIPProcessor
        from config import get_device
        
        device = get_device(device)
        dtype = torch.bfloat16 if use_bf16 else torch.float16
        
        logger.info(f"Loading FP16 model from {model_path}")
        
        model = CLIPModel.from_pretrained(
            model_path,
            torch_dtype=dtype,
        )
        model = model.to(device)
        model.eval()
        
        processor = CLIPProcessor.from_pretrained(model_path)
        
        return model, processor
    
    def verify_conversion(
        self,
        original_model: torch.nn.Module,
        quantized_model: torch.nn.Module,
        processor: Any,
        num_samples: int = 10,
    ) -> dict:
        """
        Verify the FP16 conversion by comparing outputs.
        
        Args:
            original_model: Original FP32 model
            quantized_model: Quantized FP16 model
            processor: CLIP processor
            num_samples: Number of samples to test
        
        Returns:
            Dictionary with verification metrics
        """
        from model_loader import get_dummy_inputs
        import numpy as np
        
        logger.info(f"Verifying FP16 conversion with {num_samples} samples")
        
        original_model.eval()
        quantized_model.eval()
        
        # Store original dtype
        original_dtype = next(original_model.parameters()).dtype
        
        cosine_similarities = []
        l2_distances = []
        
        with torch.no_grad():
            for i in range(num_samples):
                # Get inputs
                inputs = get_dummy_inputs(processor, self.device, batch_size=1)
                
                # Original model output (ensure FP32)
                original_model = original_model.float()
                original_output = original_model(**inputs)
                original_embeds = original_output.image_embeds.cpu().float().numpy()
                
                # Quantized model output
                quantized_output = quantized_model(**inputs)
                quantized_embeds = quantized_output.image_embeds.cpu().float().numpy()
                
                # Calculate similarity
                from numpy.linalg import norm
                cosine_sim = np.dot(
                    original_embeds.flatten(), 
                    quantized_embeds.flatten()
                ) / (norm(original_embeds) * norm(quantized_embeds))
                cosine_similarities.append(cosine_sim)
                
                # L2 distance
                l2_dist = norm(original_embeds - quantized_embeds)
                l2_distances.append(l2_dist)
        
        results = {
            "mean_cosine_similarity": float(np.mean(cosine_similarities)),
            "std_cosine_similarity": float(np.std(cosine_similarities)),
            "mean_l2_distance": float(np.mean(l2_distances)),
            "std_l2_distance": float(np.std(l2_distances)),
        }
        
        logger.info(f"Cosine similarity: {results['mean_cosine_similarity']:.6f}")
        logger.info(f"L2 distance: {results['mean_l2_distance']:.6f}")
        
        return results
