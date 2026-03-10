#!/usr/bin/env python3
"""
Inference script for quantized CLIP models.

Usage:
    python inference.py --model-path quantized_models/clip-fp16 --image test.jpg
    python inference.py --precision int4 --image test.jpg --text "a photo of a cat"
"""

import argparse
import logging
from pathlib import Path
from typing import List, Optional, Tuple
import torch
import numpy as np
from PIL import Image

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CLIPInference:
    """
    Inference wrapper for CLIP models with various precisions.
    """
    
    def __init__(
        self,
        model_path: str = "apple/DFN5B-CLIP-ViT-H-14-378",
        precision: str = "fp32",
        device: str = "auto",
    ):
        """
        Initialize CLIP inference.
        
        Args:
            model_path: Path to quantized model or HuggingFace model name
            precision: Model precision ("fp32", "fp16", "int8", "int4")
            device: Target device
        """
        from config import get_device
        
        self.model_path = model_path
        self.precision = precision
        self.device = get_device(device)
        
        self.model = None
        self.processor = None
        
        self._load_model()
    
    def _load_model(self):
        """Load model based on precision."""
        logger.info(f"Loading model from {self.model_path} with {self.precision} precision")
        
        if self.precision == "fp32":
            self._load_fp32_model()
        elif self.precision == "fp16":
            self._load_fp16_model()
        elif self.precision == "bf16":
            self._load_bf16_model()
        elif self.precision == "int8":
            self._load_int8_model()
        elif self.precision == "int4":
            self._load_int4_model()
        else:
            raise ValueError(f"Unknown precision: {self.precision}")
        
        self.model.eval()
        logger.info("Model loaded successfully")
    
    def _load_fp32_model(self):
        """Load FP32 model."""
        from transformers import CLIPModel, CLIPProcessor
        
        self.model = CLIPModel.from_pretrained(self.model_path)
        self.model = self.model.to(self.device)
        self.processor = CLIPProcessor.from_pretrained(self.model_path)
    
    def _load_fp16_model(self):
        """Load FP16 model."""
        from transformers import CLIPModel, CLIPProcessor
        
        self.model = CLIPModel.from_pretrained(
            self.model_path,
            torch_dtype=torch.float16,
        )
        self.model = self.model.to(self.device)
        self.processor = CLIPProcessor.from_pretrained(self.model_path)
    
    def _load_bf16_model(self):
        """Load BF16 model."""
        from transformers import CLIPModel, CLIPProcessor
        
        self.model = CLIPModel.from_pretrained(
            self.model_path,
            torch_dtype=torch.bfloat16,
        )
        self.model = self.model.to(self.device)
        self.processor = CLIPProcessor.from_pretrained(self.model_path)
    
    def _load_int8_model(self):
        """Load INT8 quantized model."""
        from transformers import BitsAndBytesConfig, CLIPModel, CLIPProcessor
        
        bnb_config = BitsAndBytesConfig(load_in_8bit=True)
        
        self.model = CLIPModel.from_pretrained(
            self.model_path,
            quantization_config=bnb_config,
            device_map="auto",
        )
        self.processor = CLIPProcessor.from_pretrained(self.model_path)
    
    def _load_int4_model(self):
        """Load INT4 quantized model."""
        from transformers import BitsAndBytesConfig, CLIPModel, CLIPProcessor
        
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        
        self.model = CLIPModel.from_pretrained(
            self.model_path,
            quantization_config=bnb_config,
            device_map="auto",
        )
        self.processor = CLIPProcessor.from_pretrained(self.model_path)
    
    @torch.no_grad()
    def get_image_features(self, image: Image.Image) -> np.ndarray:
        """
        Get image embeddings.
        
        Args:
            image: PIL Image
        
        Returns:
            Image features as numpy array
        """
        inputs = self.processor(images=image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        features = self.model.get_image_features(**inputs)
        features = features / features.norm(dim=-1, keepdim=True)
        
        return features.cpu().numpy()
    
    @torch.no_grad()
    def get_text_features(self, texts: List[str]) -> np.ndarray:
        """
        Get text embeddings.
        
        Args:
            texts: List of text strings
        
        Returns:
            Text features as numpy array
        """
        inputs = self.processor(text=texts, return_tensors="pt", padding=True, truncation=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        features = self.model.get_text_features(**inputs)
        features = features / features.norm(dim=-1, keepdim=True)
        
        return features.cpu().numpy()
    
    @torch.no_grad()
    def compute_similarity(
        self,
        image: Image.Image,
        texts: List[str],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute similarity between image and texts.
        
        Args:
            image: PIL Image
            texts: List of text strings
        
        Returns:
            Tuple of (image_features, text_features, similarity_scores)
        """
        # Get features
        image_features = self.get_image_features(image)
        text_features = self.get_text_features(texts)
        
        # Compute similarity
        similarity = (image_features @ text_features.T)[0]
        
        return image_features, text_features, similarity
    
    def classify(
        self,
        image: Image.Image,
        class_names: List[str],
        template: str = "a photo of a {}",
    ) -> Tuple[str, float, List[Tuple[str, float]]]:
        """
        Zero-shot classification of an image.
        
        Args:
            image: PIL Image
            class_names: List of possible class names
            template: Text template for classification
        
        Returns:
            Tuple of (predicted_class, confidence, all_scores)
        """
        # Create text prompts
        prompts = [template.format(name) for name in class_names]
        
        # Compute similarity
        _, _, similarity = self.compute_similarity(image, prompts)
        
        # Apply softmax
        probs = torch.softmax(torch.from_numpy(similarity), dim=0).numpy()
        
        # Get results
        scores = [(class_names[i], float(probs[i])) for i in range(len(class_names))]
        scores.sort(key=lambda x: x[1], reverse=True)
        
        return scores[0][0], scores[0][1], scores
    
    def find_best_match(
        self,
        image: Image.Image,
        candidates: List[str],
    ) -> Tuple[str, float]:
        """
        Find the best matching text for an image.
        
        Args:
            image: PIL Image
            candidates: List of candidate text descriptions
        
        Returns:
            Tuple of (best_match, similarity_score)
        """
        _, _, similarity = self.compute_similarity(image, candidates)
        
        best_idx = np.argmax(similarity)
        return candidates[best_idx], float(similarity[best_idx])


def main():
    """Main entry point for inference script."""
    parser = argparse.ArgumentParser(description="CLIP model inference")
    
    parser.add_argument(
        "--model-path", "-m",
        default="apple/DFN5B-CLIP-ViT-H-14-378",
        help="Path to model or HuggingFace model name",
    )
    parser.add_argument(
        "--precision", "-p",
        choices=["fp32", "fp16", "bf16", "int8", "int4"],
        default="fp16",
        help="Model precision",
    )
    parser.add_argument(
        "--device", "-d",
        default="auto",
        help="Target device",
    )
    parser.add_argument(
        "--image", "-i",
        required=True,
        help="Path to input image",
    )
    parser.add_argument(
        "--text", "-t",
        nargs="+",
        default=["a photo of a cat", "a photo of a dog", "a photo of a bird"],
        help="Text descriptions to compare with image",
    )
    parser.add_argument(
        "--classify",
        action="store_true",
        help="Run zero-shot classification mode",
    )
    parser.add_argument(
        "--classes", "-c",
        nargs="+",
        default=["cat", "dog", "bird", "car", "person", "tree", "house", "flower"],
        help="Class names for zero-shot classification",
    )
    
    args = parser.parse_args()
    
    # Load model
    logger.info(f"Loading model with {args.precision} precision...")
    clip = CLIPInference(
        model_path=args.model_path,
        precision=args.precision,
        device=args.device,
    )
    
    # Load image
    logger.info(f"Loading image: {args.image}")
    image = Image.open(args.image).convert("RGB")
    
    if args.classify:
        # Zero-shot classification
        logger.info(f"Running zero-shot classification with classes: {args.classes}")
        predicted_class, confidence, all_scores = clip.classify(image, args.classes)
        
        print("\n" + "=" * 50)
        print("ZERO-SHOT CLASSIFICATION RESULTS")
        print("=" * 50)
        print(f"\nPredicted class: {predicted_class}")
        print(f"Confidence: {confidence:.2%}")
        print("\nAll scores:")
        for class_name, score in all_scores:
            print(f"  {class_name}: {score:.2%}")
        print("=" * 50)
    
    else:
        # Image-text similarity
        logger.info(f"Computing similarity with texts: {args.text}")
        best_match, score, similarity = clip.compute_similarity(image, args.text)
        
        print("\n" + "=" * 50)
        print("IMAGE-TEXT SIMILARITY RESULTS")
        print("=" * 50)
        print(f"\nImage: {args.image}")
        print("\nSimilarity scores:")
        for i, text in enumerate(args.text):
            print(f"  {text}: {similarity[i]:.4f}")
        
        print(f"\nBest match: '{best_match}' (score: {score:.4f})")
        print("=" * 50)
    
    # Print model info
    param_count = sum(p.numel() for p in clip.model.parameters())
    print(f"\nModel parameters: {param_count:,}")
    print(f"Precision: {args.precision}")
    print(f"Device: {clip.device}")


if __name__ == "__main__":
    main()
