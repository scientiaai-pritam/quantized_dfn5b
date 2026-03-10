#!/usr/bin/env python3
"""
Export CLIP Vision Encoder to ONNX format.

Supports:
- Dynamic batch dimensions
- Fixed input resolution (378x378)
- Numerical verification against PyTorch

NOTE: Must export from FP16/FP32 model, not INT4 quantized model.
      INT4 models use bitsandbytes custom ops that can't be traced to ONNX.
      TensorRT will apply its own FP16/INT8 optimization at the engine level.
"""

import torch
import numpy as np
from pathlib import Path
import argparse
import logging
from datetime import datetime

# Setup logging
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
output_dir = Path("onnx_models")
output_dir.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

# Constants
INPUT_RESOLUTION = 378
MODEL_DIM = 1024

# Default model paths
DEFAULT_FP16_MODEL = "apple/DFN5B-CLIP-ViT-H-14-378"
DEFAULT_LOCAL_MODEL = "quantized_models/clip-fp16"  # If we have a local FP16 copy


class CLIPVisionEncoderWrapper(torch.nn.Module):
    """
    Wrapper to extract image embeddings from CLIP vision model.
    
    Handles the full pipeline from pixel_values to normalized embeddings.
    """
    
    def __init__(self, model):
        super().__init__()
        self.vision_model = model.vision_model
        self.visual_projection = model.visual_projection
    
    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pixel_values: (batch, channels, height, width) - normalized image tensor
        
        Returns:
            image_embeds: (batch, hidden_dim) - normalized image embeddings
        """
        # Vision encoder
        vision_outputs = self.vision_model(pixel_values=pixel_values)
        pooled_output = vision_outputs.pooler_output  # (batch, hidden_dim)
        
        # Project to embedding dimension
        image_embeds = self.visual_projection(pooled_output)  # (batch, embed_dim)
        
        # Normalize embeddings
        image_embeds = image_embeds / image_embeds.norm(dim=-1, keepdim=True)
        
        return image_embeds


def export_to_onnx(
    model_path: str,
    output_path: str,
    opset_version: int = 17,
    batch_size: int = 1,
    use_fp16: bool = True,
    verify: bool = True,
) -> dict:
    """
    Export CLIP vision encoder to ONNX format.
    
    Args:
        model_path: Path to the CLIP model (HuggingFace format)
        output_path: Output path for ONNX file
        opset_version: ONNX opset version
        batch_size: Batch size for export (1 for dynamic, or fixed size)
        use_fp16: Load model in FP16 for export
        verify: Verify numerical correctness after export
    
    Returns:
        Dictionary with export results and verification metrics
    
    Raises:
        ValueError: If model_path points to an INT4 quantized model
    """
    from transformers import CLIPModel, CLIPProcessor
    import json
    
    # Check if this is an INT4 model (which can't be exported to ONNX)
    model_config_path = Path(model_path) / "config.json"
    if model_config_path.exists():
        with open(model_config_path) as f:
            config = json.load(f)
        quantization_config = config.get("quantization_config", {})
        if quantization_config.get("quant_method") == "bitsandbytes":
            raise ValueError(
                f"Cannot export INT4 quantized model to ONNX. "
                f"The model at '{model_path}' uses bitsandbytes quantization "
                f"which has custom ops that can't be traced.\n"
                f"Use the original FP16 model instead: {DEFAULT_FP16_MODEL}"
            )
    
    logger.info("=" * 70)
    logger.info("EXPORTING CLIP VISION ENCODER TO ONNX")
    logger.info("=" * 70)
    logger.info(f"Model path: {model_path}")
    logger.info(f"Output path: {output_path}")
    logger.info(f"Opset version: {opset_version}")
    logger.info(f"Batch size: {batch_size}")
    logger.info(f"FP16: {use_fp16}")
    
    # Load model
    logger.info("Loading model...")
    dtype = torch.float16 if use_fp16 else torch.float32
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Try loading locally first, then from HuggingFace Hub
    try:
        model = CLIPModel.from_pretrained(
            model_path,
            local_files_only=True,
            torch_dtype=dtype,
        )
        model = model.to(device)
        logger.info(f"Loaded from local cache: {model_path}")
    except Exception as e:
        logger.info(f"Local load failed: {e}")
        logger.info(f"Loading from HuggingFace Hub: {model_path}")
        model = CLIPModel.from_pretrained(
            model_path,
            torch_dtype=dtype,
        )
        model = model.to(device)
    
    model.eval()
    
    # Create wrapper
    wrapper = CLIPVisionEncoderWrapper(model)
    wrapper.eval()
    
    # Determine device from model
    model_device = next(model.parameters()).device
    logger.info(f"Model loaded on: {model_device}")
    
    # Create dummy input on the same device
    dummy_input = torch.randn(
        batch_size, 3, INPUT_RESOLUTION, INPUT_RESOLUTION,
        dtype=dtype,
        device=model_device,
    )
    
    # Get reference output
    logger.info("Computing reference output...")
    with torch.no_grad():
        reference_output = wrapper(dummy_input)
    
    logger.info(f"Reference output shape: {reference_output.shape}")
    logger.info(f"Reference output range: [{reference_output.min():.4f}, {reference_output.max():.4f}]")
    
    # Export to ONNX
    logger.info("Exporting to ONNX...")
    
    torch.onnx.export(
        wrapper,
        (dummy_input,),
        output_path,
        opset_version=opset_version,
        input_names=["pixel_values"],
        output_names=["image_embeds"],
        dynamic_axes={
            "pixel_values": {0: "batch"},
            "image_embeds": {0: "batch"},
        },
        do_constant_folding=True,
        export_params=True,
    )
    
    logger.info(f"ONNX model saved to: {output_path}")
    
    # Get file size
    onnx_size_mb = Path(output_path).stat().st_size / (1024 * 1024)
    logger.info(f"ONNX model size: {onnx_size_mb:.2f} MB")
    
    results = {
        "output_path": str(output_path),
        "opset_version": opset_version,
        "batch_size": batch_size,
        "input_resolution": INPUT_RESOLUTION,
        "output_dim": reference_output.shape[-1],
        "onnx_size_mb": onnx_size_mb,
        "dtype": "fp16" if use_fp16 else "fp32",
    }
    
    # Verify with ONNX Runtime
    if verify:
        logger.info("")
        logger.info("Verifying ONNX model with ONNX Runtime...")
        
        try:
            import onnxruntime as ort
            
            # Create ONNX Runtime session
            sess_options = ort.SessionOptions()
            sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            
            session = ort.InferenceSession(
                output_path,
                sess_options,
                providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
            )
            
            # Get input/output info
            input_info = session.get_inputs()[0]
            output_info = session.get_outputs()[0]
            logger.info(f"ONNX input: {input_info.name}, shape: {input_info.shape}")
            logger.info(f"ONNX output: {output_info.name}, shape: {output_info.shape}")
            
            # Run inference (move to CPU for numpy if needed)
            dummy_input_np = dummy_input.cpu().numpy() if dummy_input.is_cuda else dummy_input.numpy()
            onnx_output = session.run(
                None,
                {input_info.name: dummy_input_np},
            )[0]
            
            # Compare outputs (move to CPU for numpy if needed)
            pytorch_np = reference_output.cpu().numpy() if reference_output.is_cuda else reference_output.numpy()
            max_diff = np.max(np.abs(pytorch_np - onnx_output))
            mean_diff = np.mean(np.abs(pytorch_np - onnx_output))
            cos_sim = np.dot(pytorch_np.flatten(), onnx_output.flatten()) / (
                np.linalg.norm(pytorch_np) * np.linalg.norm(onnx_output)
            )
            
            logger.info(f"Max absolute difference: {max_diff:.6f}")
            logger.info(f"Mean absolute difference: {mean_diff:.6f}")
            logger.info(f"Cosine similarity: {cos_sim:.6f}")
            
            if cos_sim >= 0.9999:
                logger.info("✓ ONNX export verified successfully!")
            else:
                logger.warning(f"⚠ Cosine similarity below threshold: {cos_sim:.6f}")
            
            results["verification"] = {
                "max_diff": float(max_diff),
                "mean_diff": float(mean_diff),
                "cosine_similarity": float(cos_sim),
                "passed": bool(cos_sim >= 0.9999),
            }
            
        except ImportError:
            logger.warning("ONNX Runtime not installed, skipping verification")
            results["verification"] = {"error": "onnxruntime not installed"}
    
    logger.info("")
    logger.info("Export complete!")
    
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Export CLIP vision encoder to ONNX",
        epilog="NOTE: Use FP16/FP32 models only. INT4 quantized models cannot be exported to ONNX."
    )
    parser.add_argument(
        "--model-path",
        default=DEFAULT_FP16_MODEL,
        help=f"Path to CLIP model (default: {DEFAULT_FP16_MODEL}). Use FP16/FP32, NOT INT4.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output ONNX file path",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=17,
        help="ONNX opset version",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Batch size for export",
    )
    parser.add_argument(
        "--fp16",
        action="store_true",
        default=True,
        help="Export with FP16 precision",
    )
    parser.add_argument(
        "--fp32",
        action="store_true",
        help="Export with FP32 precision (overrides --fp16)",
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip ONNX verification",
    )
    
    args = parser.parse_args()
    
    # Determine output path
    if args.output:
        output_path = args.output
    else:
        precision = "fp32" if args.fp32 else "fp16"
        output_path = str(output_dir / f"clip_vision_{precision}_{timestamp}.onnx")
    
    # Determine dtype
    use_fp16 = not args.fp32
    
    # Export
    results = export_to_onnx(
        model_path=args.model_path,
        output_path=output_path,
        opset_version=args.opset,
        batch_size=args.batch_size,
        use_fp16=use_fp16,
        verify=not args.no_verify,
    )
    
    # Save results
    import json
    results_path = Path(output_path).with_suffix(".json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Export results saved to: {results_path}")


if __name__ == "__main__":
    main()
