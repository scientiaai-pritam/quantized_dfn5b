# CLIP-H Quantization Pipeline

A comprehensive pipeline for quantizing the **DFN5B-CLIP-ViT-H-14-378** model (Apple's 5B parameter CLIP model) for efficient inference with minimal accuracy degradation.

---

## Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Quantization Methods](#quantization-methods)
- [Usage Guide](#usage-guide)
- [Results & Benchmarks](#results--benchmarks)
- [API Reference](#api-reference)
- [Hardware Requirements](#hardware-requirements)
- [Troubleshooting](#troubleshooting)

---

## Overview

### What is CLIP?

CLIP (Contrastive Language-Image Pre-Training) is a neural network trained on a variety of (image, text) pairs. It can be instructed in natural language to predict the most relevant text snippet, given an image, without directly optimizing for the task.

### About DFN5B-CLIP-ViT-H-14-378

This project focuses on Apple's **DFN5B-CLIP-ViT-H-14-378** model:
- **Parameters**: ~2.5B (Vision) + ~2.5B (Text) = ~5B total
- **Architecture**: Vision Transformer (ViT-H/14) with 378×378 resolution
- **Embedding Dimension**: 1024
- **Original Size**: ~3.9 GB (FP32)

### Why Quantization?

| Precision | Model Size | Memory Usage | Typical Use Case |
|-----------|------------|--------------|------------------|
| FP32 | ~3.9 GB | High | Research, baseline |
| FP16 | ~2.0 GB | Medium | GPU inference |
| INT8 | ~1.0 GB | Low | CPU/GPU deployment |
| INT4 | ~560 MB | Very Low | Edge devices, memory-constrained |

---

## Project Structure

```
CLIP_H/
├── config.py                    # Configuration, paths, constants
├── model_loader.py              # Model loading utilities
│
├── quantizers/                  # Quantization implementations
│   ├── __init__.py
│   ├── base.py                  # Base quantizer interface
│   ├── fp16.py                  # FP16 quantization
│   ├── int8.py                  # INT8 (dynamic/static) quantization
│   └── int4.py                  # INT4 via bitsandbytes (NF4/FP4)
│
├── quantize.py                  # Main CLI for quantization
├── generate_embeddings.py       # Inference script for embedding generation
├── inference.py                 # General inference utilities
│
├── benchmark.py                 # Model benchmarking utilities
├── validate.py                  # Accuracy validation pipeline
├── compare_models.py            # Model comparison tools
│
├── export.py                    # Export to ONNX, TorchScript
├── export_to_onnx.py            # ONNX-specific export utilities
│
├── quickstart.py                # Quick start examples
├── requirements.txt             # Python dependencies
│
├── quantized_models/            # Output: Quantized models (gitignored)
├── embeddings/                  # Output: Generated embeddings (gitignored)
├── benchmarks/                  # Output: Benchmark results (gitignored)
└── model_cache/                 # HuggingFace cache (gitignored)
```

---

## Installation

### Prerequisites

- Python 3.10+
- CUDA-capable GPU (recommended) or CPU
- 8GB+ RAM (16GB+ recommended)

### Setup

```bash
# Clone the repository
git clone <repository-url>
cd CLIP_H

# Create virtual environment
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Activate (Linux/macOS)
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# For INT4 quantization (requires CUDA)
pip install bitsandbytes

# For ONNX export
pip install onnx onnxruntime onnx-simplifier
```

### Requirements

```
torch>=2.0.0
transformers>=4.36.0
accelerate>=0.25.0
bitsandbytes>=0.41.0
numpy>=1.24.0
Pillow>=10.0.0
onnx>=1.15.0
onnxruntime>=1.16.0
```

---

## Quick Start

### 1. Quantize the Model

```bash
# INT4 quantization (recommended for memory efficiency)
python quantize.py --precision int4 --quant-type nf4

# FP16 quantization (recommended for GPU inference)
python quantize.py --precision fp16

# Quantize to all precisions
python quantize.py --all
```

### 2. Generate Embeddings

```bash
# Generate embeddings for images in a directory
python generate_embeddings.py \
    --image-dir /path/to/images \
    --output-dir ./embeddings \
    --batch-size 4
```

### 3. Run Inference

```python
from inference import CLIPInference

# Load quantized INT4 model
clip = CLIPInference(
    model_path="quantized_models/clip-int4",
    precision="int4",
    device="cuda"
)

# Get image embeddings
from PIL import Image
image = Image.open("test.jpg")
embeddings = clip.get_image_features(image)
```

---

## Quantization Methods

### FP16 (Half Precision)

**Description**: Direct casting of weights to 16-bit floating point.

**Method**:
```python
model = model.half()  # or torch.float16
```

**Characteristics**:
- Size reduction: ~50%
- Accuracy loss: Negligible (<0.1%)
- Best for: Most GPU deployments

### INT8 (8-bit Integer)

**Description**: Quantizes weights and activations to 8-bit integers.

**Methods**:
1. **Dynamic Quantization**: Quantization happens at runtime
2. **Static Quantization**: Requires calibration data, better CPU performance

**Characteristics**:
- Size reduction: ~75%
- Accuracy loss: <1%
- Best for: CPU inference, balanced deployment

### INT4 (4-bit via bitsandbytes)

**Description**: Uses NormalFloat4 (NF4) or Float4 (FP4) quantization with double quantization.

**Method**:
```python
from transformers import BitsAndBytesConfig

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)
```

**Characteristics**:
- Size reduction: ~87.5%
- Accuracy loss: 1-3%
- Best for: Edge devices, extreme memory constraints
- **Requires**: CUDA GPU + bitsandbytes

---

## Usage Guide

### Quantization CLI

```bash
# Basic usage
python quantize.py --precision <fp16|int8|int4>

# INT4 options
python quantize.py --precision int4 \
    --quant-type nf4 \
    --compute-dtype float16 \
    --double-quant

# INT8 options
python quantize.py --precision int8 \
    --type dynamic \
    --calibration-samples 256

# Output options
python quantize.py --precision fp16 \
    --output-dir ./my_models \
    --output-name my-clip-fp16
```

### Generate Embeddings

```bash
python generate_embeddings.py \
    --image-dir /path/to/images \
    --output-dir ./embeddings \
    --model-path quantized_models/clip-int4 \
    --batch-size 4 \
    --max-images 1000
```

**Output Files**:
- `image_embeddings.npy` - Embedding matrix (N × 1024)
- `image_embeddings_filenames.npy` - Corresponding filenames
- `image_embeddings_metadata.json` - Generation metadata

### Python API

```python
from model_loader import ModelLoader
from quantizers import INT4Quantizer
from generate_embeddings import load_int4_model, generate_embeddings

# Load and quantize
loader = ModelLoader()
model, processor = loader.load()

quantizer = INT4Quantizer(
    quant_type="nf4",
    compute_dtype="float16",
    use_double_quant=True,
)
result = quantizer.quantize(model, processor)
quantizer.save_quantized_model(result.model, processor, "clip-int4")

# Generate embeddings
model, processor, device = load_int4_model("quantized_models/clip-int4")
embeddings, latencies = generate_embeddings(
    model, processor, images, batch_size=4
)
```

---

## Results & Benchmarks

### Model Size Comparison

| Precision | Disk Size | Memory (Inference) | Compression Ratio |
|-----------|-----------|-------------------|-------------------|
| FP32 | ~3.9 GB | ~8 GB | 1.0x (baseline) |
| FP16 | ~2.0 GB | ~4 GB | 2.0x |
| INT8 | ~1.0 GB | ~2 GB | 4.0x |
| **INT4** | **~560 MB** | **~1 GB** | **~7x** |

### Accuracy Metrics (INT4 vs FP32)

Based on validation with 6 test images and 5 text prompts each (30 total comparisons):

| Metric | Image Embeddings | Text Embeddings |
|--------|------------------|-----------------|
| Mean Cosine Similarity | 0.9924 | 0.9939 |
| Std Cosine Similarity | 0.0024 | 0.0032 |
| Min Cosine Similarity | 0.9878 | 0.9882 |
| Max Cosine Similarity | 0.9944 | 0.9970 |
| Mean L2 Distance | 0.1218 | 0.1068 |
| Mean MSE | 1.48e-05 | 1.19e-05 |
| **Accuracy Degradation** | **0.76%** | **0.61%** |

### Inference Performance

**Test Environment**: NVIDIA GeForce GTX 1650 (4GB VRAM)

| Precision | Batch Size | Latency (ms/image) | Throughput (img/s) |
|-----------|------------|-------------------|-------------------|
| FP32 | 1 | 9,249 | 0.108 |
| INT4 | 1 | 9,504 | 0.105 |
| INT4 | 4 | 10,123 | 0.099 |
| INT4 | 8 | 10,875 | 0.092 |

**Note**: The relatively high latency on GTX 1650 is due to:
- Limited VRAM (4GB) causing memory pressure
- INT4 dequantization overhead on older GPU architectures
- Better performance expected on modern GPUs (RTX 30/40 series)

### Key Findings

1. **Memory Efficiency**: INT4 quantization reduces model size by ~87%, enabling deployment on memory-constrained devices.

2. **Accuracy Preservation**: Mean cosine similarity >0.99 between FP32 and INT4 embeddings, indicating excellent semantic preservation.

3. **Semantic Integrity**: The L2 distances and MSE values are extremely low, confirming that quantized embeddings maintain the same semantic relationships as the original model.

4. **Inference Speed**: On memory-limited GPUs, INT4 may not provide speed improvements due to dequantization overhead. Speed benefits are more pronounced on:
   - Modern GPUs with INT4 tensor core support
   - CPU inference (via optimized runtimes)
   - Scenarios where memory bandwidth is the bottleneck

---

## API Reference

### INT4Quantizer

```python
from quantizers.int4 import INT4Quantizer

quantizer = INT4Quantizer(
    output_dir=Path("quantized_models"),
    quantization_method="bnb",
    compute_dtype="float16",
    use_double_quant=True,
    quant_type="nf4",  # or "fp4"
    enable_cpu_offload=False,
)

result = quantizer.quantize(model, processor)
quantizer.save_quantized_model(result.model, processor, "clip-int4")
```

### CLIPInference

```python
from inference import CLIPInference

clip = CLIPInference(
    model_path="quantized_models/clip-int4",
    precision="int4",
    device="auto",
)

# Get embeddings
image_features = clip.get_image_features(image)
text_features = clip.get_text_features(["a photo of a cat"])

# Zero-shot classification
predicted, confidence, scores = clip.classify(image, ["cat", "dog", "bird"])

# Find best match
best_text, score = clip.find_best_match(image, ["cat", "dog", "bird"])
```

### generate_embeddings.py

```bash
Usage: generate_embeddings.py [OPTIONS]

Options:
  --image-dir, -i     Directory containing images (required)
  --output-dir, -o    Output directory for embeddings (default: ./embeddings)
  --model-path, -m    Path to quantized model (default: quantized_models/clip-int4)
  --batch-size, -b    Batch size for inference (default: 1)
  --max-images        Maximum images to process (default: all)
  --device, -d        Device: auto, cuda, cpu (default: auto)
  --output-name       Base name for output files (default: image_embeddings)
  --no-normalize      Disable L2 normalization
  --verbose, -v       Enable verbose logging
```

---

## Hardware Requirements

### Minimum Requirements

| Precision | RAM | GPU VRAM | Storage |
|-----------|-----|----------|---------|
| FP32 | 16 GB | 8 GB | 8 GB |
| FP16 | 8 GB | 4 GB | 4 GB |
| INT8 | 4 GB | 2 GB | 2 GB |
| INT4 | 4 GB | 4 GB | 1 GB |

### Recommended Configurations

| Use Case | Precision | Hardware |
|----------|-----------|----------|
| Development | FP16 | RTX 3060 or better |
| Production Server | FP16/INT8 | T4, A10, or better |
| Edge Deployment | INT4 | Jetson Orin, or CPU with ONNX |
| CPU Inference | INT8 | Modern x86 CPU (AVX2+) |

---

## Troubleshooting

### CUDA Out of Memory

```bash
# Use CPU for quantization
python quantize.py --precision fp16 --device cpu

# Enable CPU offload for INT4
python quantize.py --precision int4 --enable-cpu-offload

# Reduce batch size
python generate_embeddings.py --batch-size 1
```

### bitsandbytes Issues (Windows)

```bash
# Install Windows-compatible wheel
pip install https://github.com/jllllll/bitsandbytes-windows-webui/releases/download/wheels/bitsandbytes-0.41.1-py3-none-win_amd64.whl
```

### Slow Inference

1. **Warmup**: First inference is always slower. Include warmup runs.
2. **Batch Size**: Experiment with batch sizes (1, 4, 8) for your hardware.
3. **GPU Utilization**: Monitor with `nvidia-smi` to check for memory bottlenecks.

### Import Errors

```bash
# Ensure all dependencies are installed
pip install -r requirements.txt --upgrade

# For transformer issues
pip install transformers accelerate --upgrade
```

---

## References

- [DFN5B-CLIP-ViT-H-14-378 Model](https://huggingface.co/apple/DFN5B-CLIP-ViT-H-14-378)
- [PyTorch Quantization](https://pytorch.org/docs/stable/quantization.html)
- [bitsandbytes](https://github.com/TimDettmers/bitsandbytes)
- [ONNX Runtime](https://onnxruntime.ai/)
- [HuggingFace Transformers](https://huggingface.co/docs/transformers/)

---

## License

This quantization pipeline is provided for educational and research purposes. The DFN5B-CLIP model is subject to its own license terms from Apple.

---

## Changelog

### v1.0.0 (March 2026)

- Initial release
- FP16, INT8 (dynamic/static), INT4 quantization support
- Embedding generation pipeline
- Comprehensive benchmarking and validation
- ONNX export capabilities
- Detailed documentation and examples
