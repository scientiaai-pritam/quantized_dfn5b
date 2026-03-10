"""
Export utilities for quantized CLIP models.

Supports exporting to ONNX, TorchScript, and other formats for deployment.
"""

import torch
import torch.nn as nn
import logging
from typing import Any, Dict, Optional, Tuple
from pathlib import Path
import json

logger = logging.getLogger(__name__)


class ModelExporter:
    """
    Export CLIP models to various formats for deployment.
    """
    
    def __init__(self, output_dir: Path = Path("exported_models")):
        """
        Initialize exporter.
        
        Args:
            output_dir: Directory to save exported models
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def export_to_onnx(
        self,
        model: nn.Module,
        processor: Any,
        output_name: str = "clip",
        opset_version: int = 14,
        dynamic_axes: bool = True,
        simplify: bool = True,
    ) -> Path:
        """
        Export model to ONNX format.
        
        Args:
            model: Model to export
            processor: Model processor
            output_name: Name for output files
            opset_version: ONNX opset version
            dynamic_axes: Use dynamic axes for variable batch size
            simplify: Simplify the ONNX model using onnx-simplifier
        
        Returns:
            Path to exported ONNX model
        """
        logger.info(f"Exporting model to ONNX (opset={opset_version})")
        
        model.eval()
        output_path = self.output_dir / output_name
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Create dummy inputs
        dummy_inputs = self._create_dummy_inputs(processor, model.device)
        
        # Define dynamic axes
        if dynamic_axes:
            dynamic_axes_config = {
                "input_ids": {0: "batch_size"},
                "attention_mask": {0: "batch_size"},
                "pixel_values": {0: "batch_size"},
                "image_embeds": {0: "batch_size"},
                "text_embeds": {0: "batch_size"},
            }
        else:
            dynamic_axes_config = None
        
        # Export vision model
        vision_path = output_path / "vision_model.onnx"
        logger.info(f"Exporting vision model to {vision_path}")
        
        class VisionModelWrapper(nn.Module):
            def __init__(self, clip_model):
                super().__init__()
                self.model = clip_model
            
            def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
                return self.model.get_image_features(pixel_values=pixel_values)
        
        vision_wrapper = VisionModelWrapper(model)
        vision_wrapper.eval()
        
        torch.onnx.export(
            vision_wrapper,
            (dummy_inputs["pixel_values"],),
            vision_path,
            input_names=["pixel_values"],
            output_names=["image_embeds"],
            dynamic_axes={"pixel_values": {0: "batch_size"}, "image_embeds": {0: "batch_size"}} if dynamic_axes else None,
            opset_version=opset_version,
            do_constant_folding=True,
        )
        
        # Export text model
        text_path = output_path / "text_model.onnx"
        logger.info(f"Exporting text model to {text_path}")
        
        class TextModelWrapper(nn.Module):
            def __init__(self, clip_model):
                super().__init__()
                self.model = clip_model
            
            def forward(
                self,
                input_ids: torch.Tensor,
                attention_mask: torch.Tensor,
            ) -> torch.Tensor:
                return self.model.get_text_features(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                )
        
        text_wrapper = TextModelWrapper(model)
        text_wrapper.eval()
        
        torch.onnx.export(
            text_wrapper,
            (dummy_inputs["input_ids"], dummy_inputs["attention_mask"]),
            text_path,
            input_names=["input_ids", "attention_mask"],
            output_names=["text_embeds"],
            dynamic_axes=dynamic_axes_config if dynamic_axes else None,
            opset_version=opset_version,
            do_constant_folding=True,
        )
        
        # Simplify if requested
        if simplify:
            try:
                import onnx
                from onnxsim import simplify as onnx_simplify
                
                for onnx_file in [vision_path, text_path]:
                    logger.info(f"Simplifying {onnx_file}")
                    onnx_model = onnx.load(str(onnx_file))
                    simplified, _ = onnx_simplify(onnx_model)
                    onnx.save(simplified, str(onnx_file))
                    
            except ImportError:
                logger.warning("onnx-simplifier not available. Skipping simplification.")
        
        # Save processor configuration
        if processor is not None:
            processor.save_pretrained(output_path)
        
        # Save export metadata
        metadata = {
            "format": "onnx",
            "opset_version": opset_version,
            "dynamic_axes": dynamic_axes,
            "files": ["vision_model.onnx", "text_model.onnx"],
        }
        with open(output_path / "export_metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)
        
        logger.info(f"ONNX export complete: {output_path}")
        return output_path
    
    def export_to_torchscript(
        self,
        model: nn.Module,
        processor: Any,
        output_name: str = "clip",
        method: str = "trace",
    ) -> Path:
        """
        Export model to TorchScript format.
        
        Args:
            model: Model to export
            processor: Model processor
            output_name: Name for output files
            method: Export method ("trace" or "script")
        
        Returns:
            Path to exported TorchScript model
        """
        logger.info(f"Exporting model to TorchScript (method={method})")
        
        model.eval()
        output_path = self.output_dir / output_name
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Create wrapper for TorchScript
        class CLIPWrapper(nn.Module):
            def __init__(self, clip_model):
                super().__init__()
                self.model = clip_model
            
            def forward(
                self,
                input_ids: torch.Tensor,
                attention_mask: torch.Tensor,
                pixel_values: torch.Tensor,
            ) -> Tuple[torch.Tensor, torch.Tensor]:
                image_embeds = self.model.get_image_features(pixel_values=pixel_values)
                text_embeds = self.model.get_text_features(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                )
                return image_embeds, text_embeds
        
        wrapper = CLIPWrapper(model)
        wrapper.eval()
        
        # Create dummy inputs
        dummy_inputs = self._create_dummy_inputs(processor, "cpu")
        
        if method == "trace":
            scripted_model = torch.jit.trace(
                wrapper,
                (
                    dummy_inputs["input_ids"],
                    dummy_inputs["attention_mask"],
                    dummy_inputs["pixel_values"],
                ),
            )
        else:
            scripted_model = torch.jit.script(wrapper)
        
        # Save model
        model_path = output_path / "model.pt"
        scripted_model.save(str(model_path))
        
        # Save processor configuration
        if processor is not None:
            processor.save_pretrained(output_path)
        
        # Save export metadata
        metadata = {
            "format": "torchscript",
            "method": method,
            "files": ["model.pt"],
        }
        with open(output_path / "export_metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)
        
        logger.info(f"TorchScript export complete: {output_path}")
        return output_path
    
    def export_to_openvino(
        self,
        model: nn.Module,
        processor: Any,
        output_name: str = "clip",
    ) -> Path:
        """
        Export model to OpenVINO IR format.
        
        Args:
            model: Model to export
            processor: Model processor
            output_name: Name for output files
        
        Returns:
            Path to exported OpenVINO model
        """
        try:
            import openvino as ov
        except ImportError:
            logger.error("OpenVINO not installed. Install with: pip install openvino")
            raise
        
        logger.info("Exporting model to OpenVINO IR format")
        
        # First export to ONNX
        onnx_path = self.export_to_onnx(
            model, processor, f"{output_name}_onnx", simplify=False
        )
        
        output_path = self.output_dir / output_name
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Convert vision model
        logger.info("Converting vision model to OpenVINO")
        ov_vision_model = ov.convert_model(
            str(onnx_path / "vision_model.onnx"),
            compress_to_fp16=True,
        )
        ov.save_model(ov_vision_model, str(output_path / "vision_model.xml"))
        
        # Convert text model
        logger.info("Converting text model to OpenVINO")
        ov_text_model = ov.convert_model(
            str(onnx_path / "text_model.onnx"),
            compress_to_fp16=True,
        )
        ov.save_model(ov_text_model, str(output_path / "text_model.xml"))
        
        # Save processor configuration
        if processor is not None:
            processor.save_pretrained(output_path)
        
        # Save export metadata
        metadata = {
            "format": "openvino",
            "files": ["vision_model.xml", "vision_model.bin", "text_model.xml", "text_model.bin"],
        }
        with open(output_path / "export_metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)
        
        logger.info(f"OpenVINO export complete: {output_path}")
        return output_path
    
    def _create_dummy_inputs(
        self,
        processor: Any,
        device: str,
        batch_size: int = 1,
    ) -> Dict[str, torch.Tensor]:
        """Create dummy inputs for export."""
        from PIL import Image
        import numpy as np
        
        images = [
            Image.fromarray(
                np.random.randint(0, 255, (378, 378, 3), dtype=np.uint8)
            )
            for _ in range(batch_size)
        ]
        
        texts = ["a photo of a cat"] * batch_size
        
        inputs = processor(
            images=images,
            text=texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
        )
        
        return inputs


def export_for_deployment(
    model: nn.Module,
    processor: Any,
    output_dir: Path,
    formats: list = None,
) -> Dict[str, Path]:
    """
    Export model to multiple formats for deployment.
    
    Args:
        model: Model to export
        processor: Model processor
        output_dir: Output directory
        formats: List of formats to export ("onnx", "torchscript", "openvino")
    
    Returns:
        Dictionary mapping format to output path
    """
    formats = formats or ["onnx", "torchscript"]
    exporter = ModelExporter(output_dir)
    
    results = {}
    
    if "onnx" in formats:
        try:
            results["onnx"] = exporter.export_to_onnx(model, processor, "clip_onnx")
        except Exception as e:
            logger.error(f"ONNX export failed: {e}")
    
    if "torchscript" in formats:
        try:
            results["torchscript"] = exporter.export_to_torchscript(
                model, processor, "clip_torchscript"
            )
        except Exception as e:
            logger.error(f"TorchScript export failed: {e}")
    
    if "openvino" in formats:
        try:
            results["openvino"] = exporter.export_to_openvino(
                model, processor, "clip_openvino"
            )
        except Exception as e:
            logger.error(f"OpenVINO export failed: {e}")
    
    return results


def load_onnx_model(model_path: Path) -> Tuple[Any, Any]:
    """
    Load ONNX model for inference.
    
    Args:
        model_path: Path to the ONNX model directory
    
    Returns:
        Tuple of (vision_session, text_session)
    """
    try:
        import onnxruntime as ort
    except ImportError:
        raise ImportError("onnxruntime not installed. Install with: pip install onnxruntime")
    
    model_path = Path(model_path)
    
    vision_session = ort.InferenceSession(
        str(model_path / "vision_model.onnx"),
        providers=['CPUExecutionProvider', 'CUDAExecutionProvider'],
    )
    
    text_session = ort.InferenceSession(
        str(model_path / "text_model.onnx"),
        providers=['CPUExecutionProvider', 'CUDAExecutionProvider'],
    )
    
    return vision_session, text_session


def load_torchscript_model(model_path: Path) -> torch.jit.ScriptModule:
    """
    Load TorchScript model for inference.
    
    Args:
        model_path: Path to the TorchScript model file
    
    Returns:
        Loaded TorchScript model
    """
    model = torch.jit.load(str(model_path / "model.pt"))
    model.eval()
    return model
