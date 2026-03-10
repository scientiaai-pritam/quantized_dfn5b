"""
Base quantizer interface for CLIP model quantization.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List, Tuple
from pathlib import Path
import torch
import time
import logging
import json

logger = logging.getLogger(__name__)


@dataclass
class QuantizationResult:
    """Result of a quantization operation."""
    success: bool
    model: Optional[torch.nn.Module] = None
    original_size_mb: float = 0.0
    quantized_size_mb: float = 0.0
    compression_ratio: float = 0.0
    quantization_time_seconds: float = 0.0
    precision: str = "unknown"
    output_path: Optional[Path] = None
    error_message: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "success": self.success,
            "original_size_mb": self.original_size_mb,
            "quantized_size_mb": self.quantized_size_mb,
            "compression_ratio": self.compression_ratio,
            "quantization_time_seconds": self.quantization_time_seconds,
            "precision": self.precision,
            "output_path": str(self.output_path) if self.output_path else None,
            "error_message": self.error_message,
            "metadata": self.metadata,
        }
    
    def save_report(self, path: Path) -> None:
        """Save quantization report to JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
        logger.info(f"Quantization report saved to {path}")


class BaseQuantizer(ABC):
    """Abstract base class for quantizers."""
    
    def __init__(
        self,
        output_dir: Path,
        device: str = "auto",
        calibration_samples: int = 100,
        seed: int = 42,
    ):
        from config import get_device
        
        self.output_dir = Path(output_dir)
        self.device = get_device(device)
        self.calibration_samples = calibration_samples
        self.seed = seed
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Set random seed for reproducibility
        torch.manual_seed(seed)
    
    @abstractmethod
    def quantize(
        self,
        model: torch.nn.Module,
        processor: Any,
    ) -> QuantizationResult:
        """
        Quantize the given model.
        
        Args:
            model: The model to quantize
            processor: The processor for the model
        
        Returns:
            QuantizationResult with quantized model and metadata
        """
        pass
    
    @abstractmethod
    def get_precision(self) -> str:
        """Return the precision identifier (e.g., 'fp16', 'int8', 'int4')."""
        pass
    
    def get_model_size_mb(self, model: torch.nn.Module) -> float:
        """Calculate model size in megabytes."""
        param_size = 0
        for param in model.parameters():
            param_size += param.numel() * param.element_size()
        
        buffer_size = 0
        for buffer in model.buffers():
            buffer_size += buffer.numel() * buffer.element_size()
        
        return (param_size + buffer_size) / (1024 * 1024)
    
    def save_model(
        self,
        model: torch.nn.Module,
        processor: Any,
        output_name: str,
        safe_serialization: bool = True,
    ) -> Path:
        """
        Save the quantized model.
        
        Args:
            model: Model to save
            processor: Processor to save
            output_name: Name for the output directory
            safe_serialization: Whether to use safe tensors format
        
        Returns:
            Path to saved model
        """
        output_path = self.output_dir / output_name
        output_path.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Saving quantized model to {output_path}")
        
        # Save model
        if hasattr(model, 'save_pretrained'):
            model.save_pretrained(
                output_path,
                safe_serialization=safe_serialization,
            )
        else:
            # Fallback for generic torch models
            torch.save(model.state_dict(), output_path / "pytorch_model.bin")
        
        # Save processor
        if processor is not None and hasattr(processor, 'save_pretrained'):
            processor.save_pretrained(output_path)
        
        # Save quantization metadata
        metadata = {
            "precision": self.get_precision(),
            "quantizer": self.__class__.__name__,
            "device": str(self.device),
        }
        with open(output_path / "quantization_metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)
        
        logger.info(f"Model saved successfully to {output_path}")
        return output_path
    
    def load_quantized_model(
        self,
        model_path: Path,
        processor_path: Optional[Path] = None,
    ) -> Tuple[torch.nn.Module, Any]:
        """
        Load a previously quantized model.
        
        Args:
            model_path: Path to the saved model
            processor_path: Path to the saved processor (defaults to model_path)
        
        Returns:
            Tuple of (model, processor)
        """
        model_path = Path(model_path)
        processor_path = processor_path or model_path
        
        logger.info(f"Loading quantized model from {model_path}")
        
        # Load based on precision
        precision = self.get_precision()
        
        if precision == "fp16":
            from model_loader import ModelLoader
            loader = ModelLoader(device=self.device)
            loader.torch_dtype = torch.float16
            model, processor = loader.load()
        else:
            # For other precisions, use the appropriate loading method
            raise NotImplementedError(f"Loading {precision} models not yet implemented")
        
        return model, processor
    
    def create_calibration_inputs(
        self,
        processor: Any,
        num_samples: int = 100,
    ) -> List[Dict[str, torch.Tensor]]:
        """
        Create calibration inputs for static quantization.
        
        Args:
            processor: Model processor
            num_samples: Number of calibration samples
        
        Returns:
            List of input dictionaries
        """
        from PIL import Image
        import numpy as np
        
        logger.info(f"Creating {num_samples} calibration samples")
        
        calibration_inputs = []
        
        for i in range(num_samples):
            # Create random image
            image = Image.fromarray(
                np.random.randint(0, 255, (378, 378, 3), dtype=np.uint8)
            )
            
            # Create text from calibration prompts
            from config import CALIBRATION_PROMPTS
            text = CALIBRATION_PROMPTS[i % len(CALIBRATION_PROMPTS)]
            
            # Process
            inputs = processor(
                images=image,
                text=text,
                return_tensors="pt",
                padding=True,
                truncation=True,
            )
            
            calibration_inputs.append(inputs)
        
        return calibration_inputs
    
    def benchmark_inference(
        self,
        model: torch.nn.Module,
        processor: Any,
        num_runs: int = 10,
        warmup_runs: int = 3,
        batch_size: int = 1,
    ) -> Dict[str, float]:
        """
        Benchmark inference speed.
        
        Args:
            model: Model to benchmark
            processor: Model processor
            num_runs: Number of benchmark runs
            warmup_runs: Number of warmup runs
            batch_size: Batch size for inference
        
        Returns:
            Dictionary with timing statistics
        """
        from model_loader import get_dummy_inputs
        
        logger.info(f"Benchmarking inference with {num_runs} runs")
        
        model.eval()
        
        # Create dummy inputs
        inputs = get_dummy_inputs(processor, self.device, batch_size)
        
        # Warmup
        logger.info(f"Running {warmup_runs} warmup iterations")
        with torch.no_grad():
            for _ in range(warmup_runs):
                _ = model(**inputs)
                
                if self.device == "cuda":
                    torch.cuda.synchronize()
        
        # Benchmark
        latencies = []
        logger.info(f"Running {num_runs} benchmark iterations")
        
        with torch.no_grad():
            for _ in range(num_runs):
                if self.device == "cuda":
                    torch.cuda.synchronize()
                
                start_time = time.perf_counter()
                _ = model(**inputs)
                
                if self.device == "cuda":
                    torch.cuda.synchronize()
                
                end_time = time.perf_counter()
                latencies.append((end_time - start_time) * 1000)  # Convert to ms
        
        # Calculate statistics
        import numpy as np
        latencies = np.array(latencies)
        
        results = {
            "mean_latency_ms": float(np.mean(latencies)),
            "std_latency_ms": float(np.std(latencies)),
            "min_latency_ms": float(np.min(latencies)),
            "max_latency_ms": float(np.max(latencies)),
            "p50_latency_ms": float(np.percentile(latencies, 50)),
            "p95_latency_ms": float(np.percentile(latencies, 95)),
            "p99_latency_ms": float(np.percentile(latencies, 99)),
            "throughput_items_per_sec": float(1000 / np.mean(latencies) * batch_size),
        }
        
        logger.info(f"Mean latency: {results['mean_latency_ms']:.2f}ms")
        return results
