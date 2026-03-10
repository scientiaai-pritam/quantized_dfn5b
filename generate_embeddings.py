#!/usr/bin/env python3
"""
Generate image embeddings using quantized CLIP INT4 model.

This script loads the quantized CLIP int4 model and generates embeddings
for all images in a specified directory, saving them in .npy format.

Usage:
    python generate_embeddings.py --image-dir /path/to/images --output-dir ./embeddings
    python generate_embeddings.py -i /path/to/images -o ./embeddings --batch-size 8
"""

import argparse
import logging
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

# Setup logging
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
logger = logging.getLogger(__name__)


def setup_logging(output_dir: Path, verbose: bool = False):
    """Setup logging with file and console handlers."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    level = logging.DEBUG if verbose else logging.INFO
    
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(output_dir / f"embedding_generation_{timestamp}.log", encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )


def get_model_size_mb(model: torch.nn.Module) -> float:
    """Get model size in MB."""
    param_size = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_size = sum(b.numel() * b.element_size() for b in model.buffers())
    return (param_size + buffer_size) / (1024**2)


def load_int4_model(model_path: str, device: str = "auto") -> Tuple[torch.nn.Module, any, str]:
    """
    Load the quantized CLIP INT4 model.
    
    Args:
        model_path: Path to the quantized model directory
        device: Target device ("auto", "cuda", "cpu")
    
    Returns:
        Tuple of (model, processor, device_str)
    """
    from transformers import CLIPModel, CLIPProcessor, BitsAndBytesConfig
    
    logger.info(f"Loading quantized INT4 model from: {model_path}")
    load_start = time.perf_counter()
    
    # Load processor
    processor = CLIPProcessor.from_pretrained(model_path)
    logger.info("Processor loaded successfully")
    
    # Determine device
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        else:
            device = "cpu"
    
    # Configure INT4 quantization
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    
    # Load model with quantization config
    if device == "cuda":
        model = CLIPModel.from_pretrained(
            model_path,
            quantization_config=bnb_config,
            device_map="auto",
            local_files_only=True,
        )
    else:
        # For CPU, load without quantization config (INT4 requires CUDA)
        logger.warning("INT4 quantization requires CUDA. Loading model on CPU without quantization.")
        model = CLIPModel.from_pretrained(
            model_path,
            local_files_only=True,
            device_map="cpu",
        )
    
    model.eval()
    load_time = time.perf_counter() - load_start
    
    # Get actual device
    actual_device = next(model.parameters()).device
    
    logger.info(f"Model loaded in {load_time:.2f}s")
    logger.info(f"Model device: {actual_device}")
    logger.info(f"Estimated model size: {get_model_size_mb(model):.2f} MB")
    
    if device == "cuda":
        logger.info(f"GPU memory allocated: {torch.cuda.memory_allocated()/1024**2:.2f} MB")
    
    return model, processor, str(actual_device)


def load_images_from_directory(
    image_dir: str,
    extensions: List[str] = None,
    max_images: Optional[int] = None,
) -> List[Tuple[str, Image.Image]]:
    """
    Load all images from a directory.
    
    Args:
        image_dir: Path to image directory
        extensions: List of valid file extensions
        max_images: Maximum number of images to load (None for all)
    
    Returns:
        List of (filename, PIL Image) tuples
    """
    if extensions is None:
        extensions = [".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"]
    
    image_dir = Path(image_dir)
    
    if not image_dir.exists():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")
    
    # Find all image files
    files = []
    for ext in extensions:
        files.extend(image_dir.glob(f"*{ext}"))
        files.extend(image_dir.glob(f"*{ext.upper()}"))
    
    # Remove duplicates (for case-insensitive filesystems like Windows)
    files = list(set(files))
    
    # Sort for reproducibility
    files = sorted(files)
    
    if max_images is not None:
        files = files[:max_images]
    
    # Load images
    images = []
    for f in files:
        try:
            img = Image.open(f).convert("RGB")
            images.append((f.name, img))
            logger.debug(f"Loaded: {f.name}")
        except Exception as e:
            logger.warning(f"Failed to load {f.name}: {e}")
    
    logger.info(f"Loaded {len(images)} images from {image_dir}")
    return images


@torch.no_grad()
def generate_embeddings(
    model: torch.nn.Module,
    processor: any,
    images: List[Tuple[str, Image.Image]],
    batch_size: int = 1,
    normalize: bool = True,
    device: str = "cuda",
) -> Tuple[Dict[str, np.ndarray], List[float]]:
    """
    Generate embeddings for a list of images.
    
    Args:
        model: CLIP model
        processor: CLIP processor
        images: List of (filename, PIL Image) tuples
        batch_size: Batch size for inference
        normalize: Whether to L2-normalize embeddings
        device: Device for inference
    
    Returns:
        Tuple of (embeddings dict, latencies list)
    """
    logger.info(f"Generating embeddings for {len(images)} images (batch_size={batch_size})")
    
    embeddings = {}
    latencies = []
    
    # Process in batches
    for i in range(0, len(images), batch_size):
        batch = images[i:i + batch_size]
        batch_names = [name for name, _ in batch]
        batch_images = [img for _, img in batch]
        
        # Synchronize for accurate timing
        if device == "cuda" or "cuda" in device:
            torch.cuda.synchronize()
        
        # Inference
        start = time.perf_counter()
        
        # Process with dummy text (required by CLIP model for shared embedding space)
        # Use empty string as dummy text to get image embeddings in shared space
        inputs = processor(
            images=batch_images,
            text=[''] * len(batch_images),  # Dummy text for each image
            return_tensors="pt",
            padding=True,
            truncation=True,
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        # Use model forward pass to get image embeddings
        outputs = model(**inputs)
        
        # Extract image embeddings from model output
        if hasattr(outputs, 'image_embeds'):
            features = outputs.image_embeds
        elif hasattr(outputs, 'pooler_output'):
            features = outputs.pooler_output
        else:
            raise ValueError("Could not extract image embeddings from model output")
        
        if device == "cuda" or "cuda" in device:
            torch.cuda.synchronize()
        
        latency = (time.perf_counter() - start) * 1000  # ms
        
        # Normalize embeddings
        if normalize:
            features = features / features.norm(dim=-1, keepdim=True)
        
        # Convert to numpy and store
        batch_embeddings = features.cpu().numpy()
        
        for j, name in enumerate(batch_names):
            embeddings[name] = batch_embeddings[j]
            latencies.append(latency / len(batch))  # Per-image latency
        
        logger.info(f"  Processed batch {i//batch_size + 1}/{(len(images)-1)//batch_size + 1} - "
                    f"Latency: {latency:.2f}ms ({latency/len(batch):.2f}ms per image)")
    
    return embeddings, latencies


def save_embeddings(
    embeddings: Dict[str, np.ndarray],
    output_dir: Path,
    output_name: str = "embeddings",
    save_metadata: bool = True,
    metadata: Optional[Dict] = None,
) -> Tuple[Path, Path]:
    """
    Save embeddings in .npy format.
    
    Args:
        embeddings: Dictionary mapping filenames to embeddings
        output_dir: Output directory
        output_name: Base name for output files
        save_metadata: Whether to save metadata JSON
        metadata: Optional metadata dictionary
    
    Returns:
        Tuple of (embeddings_path, metadata_path)
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Stack all embeddings into a single array
    filenames = sorted(embeddings.keys())
    embedding_matrix = np.stack([embeddings[f] for f in filenames], axis=0)
    
    # Save embeddings as .npy
    embeddings_path = output_dir / f"{output_name}.npy"
    np.save(embeddings_path, embedding_matrix)
    logger.info(f"Saved embeddings to: {embeddings_path}")
    logger.info(f"  Shape: {embedding_matrix.shape}")
    logger.info(f"  Dtype: {embedding_matrix.dtype}")
    logger.info(f"  Size: {embedding_matrix.nbytes / 1024:.2f} KB")
    
    # Save filenames mapping
    filenames_path = output_dir / f"{output_name}_filenames.npy"
    np.save(filenames_path, np.array(filenames))
    logger.info(f"Saved filenames to: {filenames_path}")
    
    # Save metadata
    metadata_path = None
    if save_metadata:
        import json
        
        meta = {
            "timestamp": timestamp,
            "num_images": len(filenames),
            "embedding_dim": embedding_matrix.shape[1],
            "embedding_shape": list(embedding_matrix.shape),
            "filenames": filenames,
        }
        
        if metadata:
            meta.update(metadata)
        
        metadata_path = output_dir / f"{output_name}_metadata.json"
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        logger.info(f"Saved metadata to: {metadata_path}")
    
    return embeddings_path, metadata_path


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Generate image embeddings using quantized CLIP INT4 model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Generate embeddings for all images in a directory
    python generate_embeddings.py --image-dir ./images --output-dir ./embeddings
    
    # Use custom batch size and model path
    python generate_embeddings.py -i ./images -o ./embeddings --batch-size 8 --model-path ./quantized_models/clip-int4
    
    # Limit number of images and enable verbose logging
    python generate_embeddings.py -i ./images -o ./embeddings --max-images 100 --verbose
""",
    )
    
    parser.add_argument(
        "--image-dir", "-i",
        required=True,
        help="Directory containing images to process",
    )
    parser.add_argument(
        "--output-dir", "-o",
        default="./embeddings",
        help="Output directory for embeddings (default: ./embeddings)",
    )
    parser.add_argument(
        "--model-path", "-m",
        default="quantized_models/clip-int4",
        help="Path to quantized CLIP INT4 model (default: quantized_models/clip-int4)",
    )
    parser.add_argument(
        "--batch-size", "-b",
        type=int,
        default=1,
        help="Batch size for inference (default: 1)",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Maximum number of images to process (default: all)",
    )
    parser.add_argument(
        "--device", "-d",
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Device for inference (default: auto)",
    )
    parser.add_argument(
        "--output-name",
        default="image_embeddings",
        help="Base name for output files (default: image_embeddings)",
    )
    parser.add_argument(
        "--no-normalize",
        action="store_true",
        help="Disable L2 normalization of embeddings",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging",
    )
    
    args = parser.parse_args()
    
    # Setup
    output_dir = Path(args.output_dir)
    setup_logging(output_dir, args.verbose)
    
    logger.info("=" * 70)
    logger.info("CLIP INT4 EMBEDDING GENERATION")
    logger.info("=" * 70)
    logger.info(f"Image directory: {args.image_dir}")
    logger.info(f"Output directory: {args.output_dir}")
    logger.info(f"Model path: {args.model_path}")
    logger.info(f"Batch size: {args.batch_size}")
    logger.info(f"Device: {args.device}")
    logger.info(f"Normalize: {not args.no_normalize}")
    logger.info("")
    
    # Check PyTorch and CUDA
    logger.info(f"PyTorch version: {torch.__version__}")
    logger.info(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        logger.info(f"CUDA device: {torch.cuda.get_device_name(0)}")
        logger.info(f"CUDA version: {torch.version.cuda}")
    logger.info("")
    
    # Load model
    logger.info("Loading model...")
    model, processor, device = load_int4_model(args.model_path, args.device)
    logger.info("")
    
    # Load images
    logger.info("Loading images...")
    images = load_images_from_directory(
        args.image_dir,
        max_images=args.max_images,
    )
    
    if len(images) == 0:
        logger.error("No images found in the specified directory!")
        return 1
    
    logger.info("")
    
    # Warmup
    logger.info("Running warmup...")
    dummy_image = Image.fromarray(
        np.random.randint(0, 255, (378, 378, 3), dtype=np.uint8)
    )
    warmup_inputs = processor(images=[dummy_image], return_tensors="pt", padding=True)
    warmup_inputs = {k: v.to(device) for k, v in warmup_inputs.items()}
    
    if "cuda" in device:
        torch.cuda.synchronize()
    
    with torch.no_grad():
        _ = model.get_image_features(**warmup_inputs)
    
    if "cuda" in device:
        torch.cuda.synchronize()
    
    logger.info("Warmup complete")
    logger.info("")
    
    # Generate embeddings
    logger.info("Generating embeddings...")
    total_start = time.perf_counter()
    
    embeddings, latencies = generate_embeddings(
        model=model,
        processor=processor,
        images=images,
        batch_size=args.batch_size,
        normalize=not args.no_normalize,
        device=device,
    )
    
    total_time = time.perf_counter() - total_start
    
    # Statistics
    latencies = np.array(latencies)
    
    logger.info("")
    logger.info("=" * 70)
    logger.info("SUMMARY")
    logger.info("=" * 70)
    logger.info(f"Total images processed: {len(images)}")
    logger.info(f"Total time: {total_time:.2f}s")
    logger.info(f"Throughput: {len(images) / total_time:.3f} images/s")
    logger.info(f"Mean latency: {np.mean(latencies):.2f}ms")
    logger.info(f"Std latency: {np.std(latencies):.2f}ms")
    logger.info(f"Min latency: {np.min(latencies):.2f}ms")
    logger.info(f"Max latency: {np.max(latencies):.2f}ms")
    logger.info("")
    
    # Save embeddings
    logger.info("Saving embeddings...")
    embeddings_path, metadata_path = save_embeddings(
        embeddings=embeddings,
        output_dir=output_dir,
        output_name=args.output_name,
        save_metadata=True,
        metadata={
            "model_path": args.model_path,
            "batch_size": args.batch_size,
            "device": device,
            "normalized": not args.no_normalize,
            "total_time_s": total_time,
            "throughput_imgs_per_s": len(images) / total_time,
            "mean_latency_ms": float(np.mean(latencies)),
            "std_latency_ms": float(np.std(latencies)),
            "min_latency_ms": float(np.min(latencies)),
            "max_latency_ms": float(np.max(latencies)),
        },
    )
    
    logger.info("")
    logger.info("=" * 70)
    logger.info("COMPLETED SUCCESSFULLY")
    logger.info("=" * 70)
    logger.info(f"Embeddings saved to: {embeddings_path}")
    logger.info(f"Filenames saved to: {output_dir / args.output_name}_filenames.npy")
    logger.info(f"Metadata saved to: {metadata_path}")
    
    # Cleanup
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
