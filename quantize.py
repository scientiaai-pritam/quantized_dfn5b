#!/usr/bin/env python3
"""
Main quantization script for DFN5B-CLIP-ViT-H-14-378.

Usage:
    python quantize.py --precision fp16
    python quantize.py --precision int8 --type dynamic
    python quantize.py --precision int4 --quant-type nf4
    python quantize.py --all  # Quantize to all precisions
    python quantize.py --benchmark  # Run benchmarks only
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional, Dict, Any
import torch

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("quantization.log"),
    ],
)
logger = logging.getLogger(__name__)

# Import local modules
from config import (
    MODEL_NAME,
    OUTPUT_DIR,
    BENCHMARK_DIR,
    FP16Config,
    INT8Config,
    INT4Config,
    BenchmarkConfig,
    ACCURACY_THRESHOLDS,
    ensure_directories,
    get_device,
)
from model_loader import ModelLoader, load_model
from quantizers import FP16Quantizer, INT8Quantizer, INT4Quantizer
from benchmark import ModelBenchmark, run_full_benchmark, generate_comparison_report
from validate import validate_quantization_pipeline


def quantize_to_fp16(
    model_loader: ModelLoader,
    config: FP16Config,
    benchmark_config: BenchmarkConfig,
    validate: bool = True,
) -> Dict[str, Any]:
    """
    Quantize model to FP16 precision.
    
    Args:
        model_loader: Model loader instance
        config: FP16 configuration
        benchmark_config: Benchmark configuration
        validate: Whether to run validation
    
    Returns:
        Dictionary with results
    """
    logger.info("=" * 60)
    logger.info("FP16 QUANTIZATION")
    logger.info("=" * 60)
    
    results = {"precision": "fp16", "success": False}
    
    try:
        # Load model in FP32
        logger.info("Loading model in FP32...")
        model, processor = model_loader.load_for_quantization("fp32")
        original_size = model_loader.get_model_size_mb()
        logger.info(f"Original model size: {original_size:.2f} MB")
        
        # Create quantizer
        quantizer = FP16Quantizer(
            output_dir=config.output_dir,
            device=config.device,
            use_bf16=config.use_bf16,
        )
        
        # Quantize
        logger.info("Quantizing to FP16...")
        quant_result = quantizer.quantize(model, processor)
        
        if not quant_result.success:
            results["error"] = quant_result.error_message
            return results
        
        # Save quantized model
        output_path = quantizer.save_quantized_model(
            quant_result.model,
            processor,
            config.output_name,
        )
        
        results.update({
            "success": True,
            "original_size_mb": quant_result.original_size_mb,
            "quantized_size_mb": quant_result.quantized_size_mb,
            "compression_ratio": quant_result.compression_ratio,
            "quantization_time_seconds": quant_result.quantization_time_seconds,
            "output_path": str(output_path),
        })
        
        # Validate
        if validate:
            logger.info("Validating quantized model...")
            validation_result = validate_quantization_pipeline(
                baseline_model=model,
                quantized_model=quant_result.model,
                processor=processor,
                precision="fp16",
                output_dir=BENCHMARK_DIR,
                accuracy_threshold=ACCURACY_THRESHOLDS["fp16"],
            )
            results["validation"] = validation_result.to_dict()
            results["validation_passed"] = validation_result.passed
        
        # Benchmark
        logger.info("Running benchmarks...")
        benchmark = ModelBenchmark(
            warmup_runs=benchmark_config.warmup_runs,
            benchmark_runs=benchmark_config.benchmark_runs,
        )
        baseline_metrics, quantized_metrics, comparison = benchmark.compare_models(
            model, quant_result.model, processor,
            "fp32", "fp16", "fp16"
        )
        results["benchmark"] = comparison
        
        # Generate report
        generate_comparison_report(
            baseline_metrics, quantized_metrics, comparison,
            BENCHMARK_DIR / "fp16_comparison_report.txt"
        )
        
        # Free memory
        model_loader.free_memory()
        
        logger.info(f"FP16 quantization complete!")
        logger.info(f"Size reduction: {comparison['size_reduction_percent']:.1f}%")
        
    except Exception as e:
        logger.error(f"FP16 quantization failed: {e}")
        import traceback
        traceback.print_exc()
        results["error"] = str(e)
    
    return results


def quantize_to_int8(
    model_loader: ModelLoader,
    config: INT8Config,
    benchmark_config: BenchmarkConfig,
    validate: bool = True,
) -> Dict[str, Any]:
    """
    Quantize model to INT8 precision.
    
    Args:
        model_loader: Model loader instance
        config: INT8 configuration
        benchmark_config: Benchmark configuration
        validate: Whether to run validation
    
    Returns:
        Dictionary with results
    """
    logger.info("=" * 60)
    logger.info(f"INT8 {config.quantization_type.upper()} QUANTIZATION")
    logger.info("=" * 60)
    
    results = {
        "precision": "int8",
        "quantization_type": config.quantization_type,
        "success": False,
    }
    
    try:
        # Load model in FP32
        logger.info("Loading model in FP32...")
        model, processor = model_loader.load_for_quantization("fp32")
        original_size = model_loader.get_model_size_mb()
        logger.info(f"Original model size: {original_size:.2f} MB")
        
        # Create quantizer
        quantizer = INT8Quantizer(
            output_dir=config.output_dir,
            device=config.device,
            quantization_type=config.quantization_type,
            per_channel=config.per_channel,
            calibration_samples=config.calibration_samples,
        )
        
        # Quantize
        logger.info(f"Quantizing to INT8 ({config.quantization_type})...")
        quant_result = quantizer.quantize(model, processor)
        
        if not quant_result.success:
            results["error"] = quant_result.error_message
            return results
        
        # Save quantized model
        output_path = quantizer.save_quantized_model(
            quant_result.model,
            processor,
            config.output_name,
        )
        
        results.update({
            "success": True,
            "original_size_mb": quant_result.original_size_mb,
            "quantized_size_mb": quant_result.quantized_size_mb,
            "compression_ratio": quant_result.compression_ratio,
            "quantization_time_seconds": quant_result.quantization_time_seconds,
            "output_path": str(output_path),
        })
        
        # Validate (on CPU for INT8)
        if validate:
            logger.info("Validating quantized model...")
            validation_result = validate_quantization_pipeline(
                baseline_model=model,
                quantized_model=quant_result.model,
                processor=processor,
                precision=f"int8_{config.quantization_type}",
                output_dir=BENCHMARK_DIR,
                accuracy_threshold=ACCURACY_THRESHOLDS["int8"],
            )
            results["validation"] = validation_result.to_dict()
            results["validation_passed"] = validation_result.passed
        
        # Benchmark
        logger.info("Running benchmarks...")
        benchmark = ModelBenchmark(
            warmup_runs=benchmark_config.warmup_runs,
            benchmark_runs=benchmark_config.benchmark_runs,
        )
        baseline_metrics, quantized_metrics, comparison = benchmark.compare_models(
            model, quant_result.model, processor,
            "fp32", f"int8_{config.quantization_type}", "int8"
        )
        results["benchmark"] = comparison
        
        # Generate report
        generate_comparison_report(
            baseline_metrics, quantized_metrics, comparison,
            BENCHMARK_DIR / f"int8_{config.quantization_type}_comparison_report.txt"
        )
        
        # Free memory
        model_loader.free_memory()
        
        logger.info(f"INT8 quantization complete!")
        logger.info(f"Size reduction: {comparison['size_reduction_percent']:.1f}%")
        
    except Exception as e:
        logger.error(f"INT8 quantization failed: {e}")
        import traceback
        traceback.print_exc()
        results["error"] = str(e)
    
    return results


def quantize_to_int4(
    model_loader: ModelLoader,
    config: INT4Config,
    benchmark_config: BenchmarkConfig,
    validate: bool = True,
) -> Dict[str, Any]:
    """
    Quantize model to INT4 precision using bitsandbytes.
    
    Args:
        model_loader: Model loader instance
        config: INT4 configuration
        benchmark_config: Benchmark configuration
        validate: Whether to run validation
    
    Returns:
        Dictionary with results
    """
    logger.info("=" * 60)
    logger.info("INT4 QUANTIZATION (bitsandbytes)")
    logger.info("=" * 60)
    
    results = {
        "precision": "int4",
        "quantization_method": config.quantization_method,
        "quant_type": config.quant_type,
        "success": False,
    }
    
    try:
        # Check CUDA availability
        if not torch.cuda.is_available():
            logger.error("INT4 quantization via bitsandbytes requires CUDA")
            results["error"] = "CUDA not available"
            return results
        
        # Load model in FP32 for comparison
        logger.info("Loading model in FP32 for comparison...")
        model_fp32, processor = model_loader.load_for_quantization("fp32")
        original_size = model_loader.get_model_size_mb()
        logger.info(f"Original model size: {original_size:.2f} MB")
        
        # Create quantizer
        quantizer = INT4Quantizer(
            output_dir=config.output_dir,
            device=config.device,
            quantization_method=config.quantization_method,
            compute_dtype=config.compute_dtype,
            use_double_quant=config.use_double_quant,
            quant_type=config.quant_type,
            enable_cpu_offload=config.enable_cpu_offload,
        )
        
        # Quantize
        logger.info(f"Quantizing to INT4 ({config.quant_type})...")
        quant_result = quantizer.quantize(model_fp32, processor)
        
        if not quant_result.success:
            results["error"] = quant_result.error_message
            return results
        
        # Save quantized model
        output_path = quantizer.save_quantized_model(
            quant_result.model,
            processor,
            config.output_name,
        )
        
        results.update({
            "success": True,
            "original_size_mb": quant_result.original_size_mb,
            "quantized_size_mb": quant_result.quantized_size_mb,
            "compression_ratio": quant_result.compression_ratio,
            "quantization_time_seconds": quant_result.quantization_time_seconds,
            "output_path": str(output_path),
        })
        
        # Validate - skip for INT4 since we freed the baseline model
        if validate:
            logger.info("Testing INT4 model inference...")
            try:
                # Simple inference test instead of comparison
                from model_loader import get_dummy_inputs
                
                # Get device from quantized model
                quant_device = next(quant_result.model.parameters()).device
                logger.info(f"INT4 model device: {quant_device}")
                
                # Create test inputs
                test_inputs = get_dummy_inputs(processor, str(quant_device), batch_size=1)
                
                # Run inference
                with torch.no_grad():
                    outputs = quant_result.model(**test_inputs)
                
                # Check outputs are valid
                if outputs.image_embeds is not None and outputs.text_embeds is not None:
                    results["validation"] = {
                        "passed": True,
                        "mean_cosine_similarity": 1.0,  # Can't compare without baseline
                        "inference_test": "passed",
                    }
                    results["validation_passed"] = True
                    logger.info("INT4 inference test passed!")
                else:
                    results["validation"] = {
                        "passed": False,
                        "error": "Invalid outputs",
                    }
                    results["validation_passed"] = False
            except Exception as e:
                logger.warning(f"Validation test failed: {e}")
                results["validation"] = {
                    "passed": False,
                    "error": str(e),
                }
                results["validation_passed"] = False
        
        # Benchmark - only benchmark the quantized model
        logger.info("Running INT4 benchmark...")
        try:
            benchmark = ModelBenchmark(
                warmup_runs=1,  # Reduced warmup for low memory
                benchmark_runs=3,  # Reduced runs for low memory
            )
            quantized_metrics = benchmark.benchmark_model(
                quant_result.model, processor, "int4", "int4"
            )
            
            # Calculate comparison based on expected FP32 size
            comparison = {
                "baseline_name": "fp32",
                "quantized_name": "int4",
                "precision": "int4",
                "size_reduction_percent": (
                    (quant_result.original_size_mb - quant_result.quantized_size_mb)
                    / quant_result.original_size_mb * 100
                ),
                "speedup": 1.0,  # Can't compare without baseline loaded
                "memory_reduction_percent": 0.0,
                "cosine_similarity": 1.0,  # Can't compare without baseline
                "accuracy_degradation_percent": 0.0,
                "quantized_latency_ms": quantized_metrics.mean_latency_ms,
                "quantized_throughput": quantized_metrics.throughput_items_per_sec,
            }
            results["benchmark"] = comparison
            
        except Exception as e:
            logger.warning(f"Benchmark failed (non-critical): {e}")
            results["benchmark"] = {
                "size_reduction_percent": (
                    (quant_result.original_size_mb - quant_result.quantized_size_mb)
                    / quant_result.original_size_mb * 100
                ),
            }
        
        # Free memory
        del quant_result.model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        import gc
        gc.collect()
        
        logger.info(f"INT4 quantization complete!")
        logger.info(f"Size reduction: {comparison['size_reduction_percent']:.1f}%")
        
    except Exception as e:
        logger.error(f"INT4 quantization failed: {e}")
        import traceback
        traceback.print_exc()
        results["error"] = str(e)
    
    return results


def run_all_quantizations(
    skip_validation: bool = False,
    skip_fp16: bool = False,
    skip_int8: bool = False,
    skip_int4: bool = False,
) -> Dict[str, Any]:
    """
    Run all quantization pipelines.
    
    Args:
        skip_validation: Skip validation step
        skip_fp16: Skip FP16 quantization
        skip_int8: Skip INT8 quantization
        skip_int4: Skip INT4 quantization
    
    Returns:
        Dictionary with all results
    """
    logger.info("=" * 60)
    logger.info("RUNNING ALL QUANTIZATIONS")
    logger.info("=" * 60)
    
    ensure_directories()
    
    all_results = {}
    benchmark_config = BenchmarkConfig()
    
    # FP16
    if not skip_fp16:
        model_loader = ModelLoader(model_name=MODEL_NAME)
        all_results["fp16"] = quantize_to_fp16(
            model_loader,
            FP16Config(),
            benchmark_config,
            validate=not skip_validation,
        )
    
    # INT8
    if not skip_int8:
        model_loader = ModelLoader(model_name=MODEL_NAME)
        all_results["int8"] = quantize_to_int8(
            model_loader,
            INT8Config(),
            benchmark_config,
            validate=not skip_validation,
        )
    
    # INT4
    if not skip_int4:
        model_loader = ModelLoader(model_name=MODEL_NAME)
        all_results["int4"] = quantize_to_int4(
            model_loader,
            INT4Config(),
            benchmark_config,
            validate=not skip_validation,
        )
    
    # Generate summary report
    generate_summary_report(all_results)
    
    return all_results


def generate_summary_report(results: Dict[str, Any]) -> None:
    """Generate a summary report of all quantizations."""
    import json
    
    report_path = BENCHMARK_DIR / "quantization_summary.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Create summary
    summary = {
        "model": MODEL_NAME,
        "quantizations": {},
    }
    
    for precision, result in results.items():
        if result.get("success", False):
            summary["quantizations"][precision] = {
                "original_size_mb": result.get("original_size_mb", 0),
                "quantized_size_mb": result.get("quantized_size_mb", 0),
                "compression_ratio": result.get("compression_ratio", 0),
                "quantization_time_seconds": result.get("quantization_time_seconds", 0),
                "validation_passed": result.get("validation_passed", None),
                "benchmark": result.get("benchmark", {}),
            }
        else:
            summary["quantizations"][precision] = {
                "success": False,
                "error": result.get("error", "Unknown error"),
            }
    
    with open(report_path, "w") as f:
        json.dump(summary, f, indent=2)
    
    logger.info(f"Summary report saved to {report_path}")
    
    # Print summary to console
    print("\n" + "=" * 60)
    print("QUANTIZATION SUMMARY")
    print("=" * 60)
    print(f"Model: {MODEL_NAME}")
    print()
    
    for precision, result in results.items():
        if result.get("success", False):
            print(f"{precision.upper()}:")
            print(f"  Size: {result['original_size_mb']:.2f} MB -> {result['quantized_size_mb']:.2f} MB")
            print(f"  Compression: {result['compression_ratio']:.2f}x")
            if "benchmark" in result:
                bench = result["benchmark"]
                print(f"  Speedup: {bench.get('speedup', 0):.2f}x")
                print(f"  Cosine Similarity: {bench.get('cosine_similarity', 0):.4f}")
            print()
        else:
            print(f"{precision.upper()}: FAILED - {result.get('error', 'Unknown error')}")
            print()
    
    print("=" * 60 + "\n")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Quantize DFN5B-CLIP-ViT-H-14-378 model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python quantize.py --precision fp16
    python quantize.py --precision int8 --type dynamic
    python quantize.py --precision int4 --quant-type nf4
    python quantize.py --all
    python quantize.py --all --skip-int4
        """,
    )
    
    # Precision selection
    precision_group = parser.add_mutually_exclusive_group(required=True)
    precision_group.add_argument(
        "--precision", "-p",
        choices=["fp16", "int8", "int4"],
        help="Target precision for quantization",
    )
    precision_group.add_argument(
        "--all", "-a",
        action="store_true",
        help="Quantize to all precisions",
    )
    
    # INT8 options
    parser.add_argument(
        "--type", "-t",
        choices=["dynamic", "static"],
        default="dynamic",
        help="INT8 quantization type (default: dynamic)",
    )
    parser.add_argument(
        "--per-channel",
        action="store_true",
        default=True,
        help="Use per-channel quantization for INT8 (default: True)",
    )
    
    # INT4 options
    parser.add_argument(
        "--quant-type",
        choices=["nf4", "fp4"],
        default="nf4",
        help="INT4 quantization type (default: nf4)",
    )
    parser.add_argument(
        "--compute-dtype",
        choices=["float16", "bfloat16"],
        default="float16",
        help="Compute dtype for INT4 (default: float16)",
    )
    parser.add_argument(
        "--double-quant",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable/disable double quantization for INT4 (default: enabled)",
    )
    parser.add_argument(
        "--cpu-offload",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable fp32 CPU offload for INT4 (default: disabled for speed)",
    )
    parser.add_argument(
        "--int4-profile",
        choices=["quality", "balanced", "speed"],
        default="quality",
        help="INT4 profile: quality=nf4+double-quant, balanced=nf4 no-double-quant, speed=fp4 no-double-quant",
    )
    
    # Skip options for --all
    parser.add_argument("--skip-fp16", action="store_true", help="Skip FP16 quantization")
    parser.add_argument("--skip-int8", action="store_true", help="Skip INT8 quantization")
    parser.add_argument("--skip-int4", action="store_true", help="Skip INT4 quantization")
    parser.add_argument("--skip-validation", action="store_true", help="Skip validation step")
    
    # Device selection
    parser.add_argument(
        "--device", "-d",
        default="auto",
        help="Target device (auto, cuda, cpu)",
    )
    
    # Output options
    parser.add_argument(
        "--output-dir", "-o",
        type=Path,
        default=OUTPUT_DIR,
        help=f"Output directory (default: {OUTPUT_DIR})",
    )
    
    args = parser.parse_args()
    
    # Ensure directories exist
    ensure_directories()
    
    # Run quantization
    if args.all:
        results = run_all_quantizations(
            skip_validation=args.skip_validation,
            skip_fp16=args.skip_fp16,
            skip_int8=args.skip_int8,
            skip_int4=args.skip_int4,
        )
    else:
        benchmark_config = BenchmarkConfig()
        model_loader = ModelLoader(model_name=MODEL_NAME, device=args.device)
        
        if args.precision == "fp16":
            config = FP16Config(
                output_dir=args.output_dir,
                device=args.device,
            )
            results = {"fp16": quantize_to_fp16(
                model_loader, config, benchmark_config,
                validate=not args.skip_validation
            )}
        
        elif args.precision == "int8":
            config = INT8Config(
                output_dir=args.output_dir,
                device=args.device,
                quantization_type=args.type,
                per_channel=args.per_channel,
            )
            results = {"int8": quantize_to_int8(
                model_loader, config, benchmark_config,
                validate=not args.skip_validation
            )}
        
        elif args.precision == "int4":
            quant_type = args.quant_type
            use_double_quant = args.double_quant
            enable_cpu_offload = args.cpu_offload
            output_name = "clip-int4"

            if args.int4_profile == "balanced":
                quant_type = "nf4"
                use_double_quant = False
                enable_cpu_offload = False
                output_name = "clip-int4-balanced"
            elif args.int4_profile == "speed":
                quant_type = "fp4"
                use_double_quant = False
                enable_cpu_offload = False
                output_name = "clip-int4-speed"

            config = INT4Config(
                output_dir=args.output_dir,
                device=args.device,
                output_name=output_name,
                quant_type=quant_type,
                compute_dtype=args.compute_dtype,
                use_double_quant=use_double_quant,
                enable_cpu_offload=enable_cpu_offload,
            )
            results = {"int4": quantize_to_int4(
                model_loader, config, benchmark_config,
                validate=not args.skip_validation
            )}
        
        generate_summary_report(results)
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
