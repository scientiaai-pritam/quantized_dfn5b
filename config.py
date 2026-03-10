"""
Configuration for DFN5B-CLIP-ViT-H-14-378 quantization pipeline.
"""

from dataclasses import dataclass, field
from typing import List, Optional
from pathlib import Path
import os

# Project root directory
PROJECT_ROOT = Path(__file__).parent.absolute()

# Model configuration
MODEL_NAME = "apple/DFN5B-CLIP-ViT-H-14-378"
MODEL_DIM = 1024  # Hidden dimension for ViT-H
VISION_RESOLUTION = 378
TEXT_CONTEXT_LENGTH = 77

# Cache directory for downloaded models (in project directory)
MODEL_CACHE_DIR = PROJECT_ROOT / "model_cache"
os.environ["HF_HOME"] = str(MODEL_CACHE_DIR)
os.environ["TRANSFORMERS_CACHE"] = str(MODEL_CACHE_DIR)
os.environ["HUGGINGFACE_HUB_CACHE"] = str(MODEL_CACHE_DIR)

# Output directories
OUTPUT_DIR = PROJECT_ROOT / "quantized_models"
BENCHMARK_DIR = PROJECT_ROOT / "benchmarks"
CALIBRATION_DATA_DIR = PROJECT_ROOT / "calibration_data"

# Quantization configurations
@dataclass
class QuantizationConfig:
    """Base configuration for quantization."""
    output_dir: Path = OUTPUT_DIR
    device: str = "auto"  # auto, cuda, cpu
    calibration_samples: int = 100
    seed: int = 42


@dataclass
class FP16Config(QuantizationConfig):
    """FP16 quantization configuration."""
    output_name: str = "clip-fp16"
    use_bf16: bool = False  # Use bfloat16 if supported


@dataclass
class INT8Config(QuantizationConfig):
    """INT8 quantization configuration."""
    output_name: str = "clip-int8"
    quantization_type: str = "dynamic"  # dynamic, static
    per_channel: bool = True
    calibration_samples: int = 256


@dataclass
class INT4Config(QuantizationConfig):
    """INT4 quantization configuration (via bitsandbytes or GPTQ)."""
    output_name: str = "clip-int4"
    quantization_method: str = "bnb"  # bnb (bitsandbytes), gptq
    compute_dtype: str = "float16"
    use_double_quant: bool = True  # Nested quantization for additional memory savings
    quant_type: str = "nf4"  # nf4, fp4
    enable_cpu_offload: bool = False  # Offload to CPU if VRAM is insufficient


@dataclass
class BenchmarkConfig:
    """Benchmark configuration."""
    warmup_runs: int = 3
    benchmark_runs: int = 10
    batch_sizes: List[int] = field(default_factory=lambda: [1, 4, 8])
    image_sizes: List[int] = field(default_factory=lambda: [378])
    test_prompts: List[str] = field(default_factory=lambda: [
        "a photo of a cat",
        "a dog running in the park",
        "a beautiful sunset over mountains",
        "a person riding a bicycle",
        "a red sports car",
    ])


# Calibration data - using COCO-like samples
CALIBRATION_PROMPTS = [
    "a photo of a dog",
    "a picture of a cat",
    "a bird flying in the sky",
    "a person walking down the street",
    "a car on the road",
    "a boat on the water",
    "a train on the tracks",
    "a bicycle parked outside",
    "a horse in a field",
    "a sheep grazing",
    "a cow in the pasture",
    "an elephant in the savanna",
    "a bear in the forest",
    "a zebra at the zoo",
    "a giraffe eating leaves",
    "a backpack on the ground",
    "an umbrella in the rain",
    "a handbag on the table",
    "a tie around a neck",
    "a suitcase at the airport",
    "a frisbee in the park",
    "skis on the snow",
    "a snowboard going downhill",
    "a sports ball on the field",
    "a kite in the wind",
    "a baseball bat",
    "a baseball glove",
    "a skateboard on the ramp",
    "a surfboard on the waves",
    "a tennis racket",
    "a bottle of water",
    "a wine glass on the table",
    "a cup of coffee",
    "a fork and knife",
    "a spoon in a bowl",
    "a banana",
    "an apple",
    "a sandwich",
    "an orange",
    "broccoli on a plate",
    "a carrot",
    "a hot dog",
    "a pizza",
    "a donut",
    "a cake",
    "a chair in the room",
    "a couch in the living room",
    "a potted plant",
    "a bed in the bedroom",
    "a dining table",
    "a toilet in the bathroom",
    "a television screen",
    "a laptop on a desk",
    "a mouse next to a keyboard",
    "a remote control",
    "a keyboard",
    "a cell phone",
    "a microwave in the kitchen",
    "an oven",
    "a toaster",
    "a sink in the bathroom",
    "a refrigerator",
    "a book on a shelf",
    "a clock on the wall",
    "a vase with flowers",
    "scissors on the table",
    "a teddy bear",
    "a hair drier",
    "a toothbrush",
]

# Expected model sizes (approximate)
EXPECTED_SIZES = {
    "fp32": 3.9,  # GB
    "fp16": 2.0,  # GB
    "int8": 1.0,  # GB
    "int4": 0.5,  # GB
}

# Accuracy thresholds (maximum acceptable degradation)
ACCURACY_THRESHOLDS = {
    "fp16": 0.001,  # 0.1% max degradation
    "int8": 0.01,   # 1% max degradation
    "int4": 0.03,   # 3% max degradation
}


def get_device(device: str = "auto") -> str:
    """Determine the best available device."""
    import torch
    
    if device == "auto":
        if torch.cuda.is_available():
            return "cuda"
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return "mps"
        else:
            return "cpu"
    return device


def ensure_directories():
    """Create necessary directories."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)
    CALIBRATION_DATA_DIR.mkdir(parents=True, exist_ok=True)
