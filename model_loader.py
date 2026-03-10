"""
Model loading utilities for DFN5B-CLIP-ViT-H-14-378.
"""

import torch
from typing import Optional, Tuple, Dict, Any
from pathlib import Path
from transformers import AutoModel, AutoProcessor, CLIPModel, CLIPProcessor
import logging

from config import MODEL_NAME, VISION_RESOLUTION, get_device

logger = logging.getLogger(__name__)


class ModelLoader:
    """Handles loading and management of the CLIP model."""
    
    def __init__(
        self,
        model_name: str = MODEL_NAME,
        device: str = "auto",
        torch_dtype: Optional[torch.dtype] = None,
    ):
        self.model_name = model_name
        self.device = get_device(device)
        self.torch_dtype = torch_dtype or torch.float32
        self.model: Optional[CLIPModel] = None
        self.processor: Optional[CLIPProcessor] = None
        self._original_state = None
    
    def load(self) -> Tuple[CLIPModel, CLIPProcessor]:
        """
        Load the model and processor.
        
        Returns:
            Tuple of (model, processor)
        """
        logger.info(f"Loading model {self.model_name} on {self.device}")
        
        try:
            # Load processor first
            try:
                self.processor = CLIPProcessor.from_pretrained(self.model_name)
            except Exception:
                logger.warning("Online processor load failed, retrying local cache only")
                self.processor = CLIPProcessor.from_pretrained(self.model_name, local_files_only=True)
            logger.info("Processor loaded successfully")
            
            # Load model with appropriate settings
            load_kwargs = {
                "pretrained_model_name_or_path": self.model_name,
                "torch_dtype": self.torch_dtype,
            }
            
            # Handle device mapping for large models
            if self.device == "cuda":
                load_kwargs["device_map"] = "auto"
                load_kwargs["low_cpu_mem_usage"] = True
            
            try:
                self.model = CLIPModel.from_pretrained(**load_kwargs)
            except Exception:
                logger.warning("Online model load failed, retrying local cache only")
                load_kwargs["local_files_only"] = True
                self.model = CLIPModel.from_pretrained(**load_kwargs)
            
            # Move to device if not using device_map
            if self.device != "cuda" or "device_map" not in load_kwargs:
                self.model = self.model.to(self.device)
            
            self.model.eval()
            
            # Store original state for comparison
            self._original_state = {
                "dtype": str(self.torch_dtype),
                "device": str(self.device),
            }
            
            logger.info(f"Model loaded successfully. Parameters: {self.count_parameters():,}")
            return self.model, self.processor
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    def load_for_quantization(self, dtype: str = "fp32") -> Tuple[CLIPModel, CLIPProcessor]:
        """
        Load model specifically for quantization pipeline.
        
        Args:
            dtype: Data type to load ("fp32", "fp16", "bf16")
        
        Returns:
            Tuple of (model, processor)
        """
        dtype_map = {
            "fp32": torch.float32,
            "fp16": torch.float16,
            "bf16": torch.bfloat16,
        }
        
        self.torch_dtype = dtype_map.get(dtype, torch.float32)
        return self.load()
    
    def count_parameters(self) -> int:
        """Count total model parameters."""
        if self.model is None:
            return 0
        return sum(p.numel() for p in self.model.parameters())
    
    def get_model_size_mb(self) -> float:
        """Get model size in megabytes."""
        if self.model is None:
            return 0.0
        
        # Calculate based on parameters and dtype
        param_size = 0
        for param in self.model.parameters():
            param_size += param.numel() * param.element_size()
        
        # Add buffer sizes
        buffer_size = 0
        for buffer in self.model.buffers():
            buffer_size += buffer.numel() * buffer.element_size()
        
        return (param_size + buffer_size) / (1024 * 1024)
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get detailed model information."""
        if self.model is None:
            return {"error": "Model not loaded"}
        
        info = {
            "model_name": self.model_name,
            "device": str(self.device),
            "dtype": str(self.torch_dtype),
            "total_parameters": self.count_parameters(),
            "model_size_mb": self.get_model_size_mb(),
            "vision_config": {
                "hidden_size": self.model.config.vision_config.hidden_size,
                "num_attention_heads": self.model.config.vision_config.num_attention_heads,
                "num_hidden_layers": self.model.config.vision_config.num_hidden_layers,
                "image_size": self.model.config.vision_config.image_size,
            },
            "text_config": {
                "hidden_size": self.model.config.text_config.hidden_size,
                "num_attention_heads": self.model.config.text_config.num_attention_heads,
                "num_hidden_layers": self.model.config.text_config.num_hidden_layers,
                "max_position_embeddings": self.model.config.text_config.max_position_embeddings,
            },
        }
        return info
    
    def save_model(
        self,
        output_path: Path,
        save_processor: bool = True,
        safe_serialization: bool = True,
    ) -> None:
        """Save the current model state."""
        if self.model is None:
            raise ValueError("No model loaded")
        
        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Saving model to {output_path}")
        
        self.model.save_pretrained(
            output_path,
            safe_serialization=safe_serialization,
        )
        
        if save_processor and self.processor is not None:
            self.processor.save_pretrained(output_path)
        
        logger.info("Model saved successfully")
    
    def free_memory(self) -> None:
        """Free model from memory."""
        if self.model is not None:
            del self.model
            self.model = None
        
        if self.processor is not None:
            del self.processor
            self.processor = None
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        import gc
        gc.collect()
        
        logger.info("Model memory freed")


def load_model(
    model_name: str = MODEL_NAME,
    device: str = "auto",
    dtype: str = "fp32",
) -> Tuple[CLIPModel, CLIPProcessor]:
    """
    Convenience function to load model.
    
    Args:
        model_name: HuggingFace model identifier
        device: Target device
        dtype: Data type ("fp32", "fp16", "bf16")
    
    Returns:
        Tuple of (model, processor)
    """
    loader = ModelLoader(model_name=model_name, device=device)
    return loader.load_for_quantization(dtype)


def get_dummy_inputs(
    processor: CLIPProcessor,
    device: str = "cuda",
    batch_size: int = 1,
) -> Dict[str, torch.Tensor]:
    """
    Create dummy inputs for testing/calibration.
    
    Args:
        processor: CLIP processor
        device: Target device
        batch_size: Batch size for inputs
    
    Returns:
        Dictionary of input tensors
    """
    from PIL import Image
    import numpy as np
    
    # Create dummy images
    images = [
        Image.fromarray(
            np.random.randint(0, 255, (VISION_RESOLUTION, VISION_RESOLUTION, 3), dtype=np.uint8)
        )
        for _ in range(batch_size)
    ]
    
    # Create dummy text
    texts = ["a photo of something"] * batch_size
    
    # Process inputs
    inputs = processor(
        images=images,
        text=texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
    )
    
    # Move to device
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    return inputs
