"""Phase 4B.1 Latency Audit: Synchronized CUDA Execution Benchmark.

Strictly adheres to frozen Veylix benchmarking protocol:
- Hardware: Fixed NVIDIA GPU (same device)
- Audio Input: Identical 64,600-sample (4.04s) audio fixture
- Explicit GPU synchronization: torch.cuda.synchronize() before and after every timing interval
- Warmup: 50 full warmup iterations
- Timed repetitions: 200 iterations
- Independent measurement of:
  * Preprocessing latency
  * Model forward inference latency
  * Total end-to-end pipeline latency
- Statistical distribution: Mean, Std, p50 (Median), p90, p95, p99
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.services.aasist_detector import AASISTDetector
from backend.app.services.rawgat_detector import RawGATDetector

N_WARMUP = 50
N_REPS = 200
SAMPLE_LEN = 64_600


def benchmark_model_latency() -> dict:
    print("=== Phase 4B.1 Synchronized CUDA Latency Benchmark ===", flush=True)

    # 1. Setup deterministic test audio
    rng = np.random.default_rng(2026)
    raw_audio = rng.standard_normal(SAMPLE_LEN).astype(np.float32)

    # 2. Instantiate detectors
    print("Instantiating detectors on CUDA...", flush=True)
    aasist = AASISTDetector()
    rawgat = RawGATDetector()

    results = {
        "hardware": {
            "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "cuda_available": torch.cuda.is_available(),
            "n_warmup": N_WARMUP,
            "n_repetitions": N_REPS,
            "sample_length_samples": SAMPLE_LEN,
            "sample_duration_s": round(SAMPLE_LEN / 16000.0, 3),
        }
    }

    # =====================================================================
    # Benchmark AASIST (ONNX Runtime / CUDAExecutionProvider)
    # =====================================================================
    print("\n--- Benchmarking AASIST (ONNX Runtime CUDA) ---", flush=True)

    # Warmup
    for _ in range(N_WARMUP):
        _ = aasist.analyze(raw_audio)
    torch.cuda.synchronize()

    prep_times_a = []
    infer_times_a = []
    total_times_a = []

    for _ in range(N_REPS):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        inp = aasist.prepare_audio(raw_audio)
        torch.cuda.synchronize()
        t1 = time.perf_counter()

        _ = aasist.session.run([aasist.output_name], {aasist.input_name: inp})
        torch.cuda.synchronize()
        t2 = time.perf_counter()

        prep_times_a.append((t1 - t0) * 1000.0)
        infer_times_a.append((t2 - t1) * 1000.0)
        total_times_a.append((t2 - t0) * 1000.0)

    results["aasist"] = {
        "preprocessing_ms": {
            "mean": round(float(np.mean(prep_times_a)), 3),
            "std": round(float(np.std(prep_times_a)), 3),
            "p50": round(float(np.median(prep_times_a)), 3),
            "p95": round(float(np.percentile(prep_times_a, 95)), 3),
            "p99": round(float(np.percentile(prep_times_a, 99)), 3),
        },
        "inference_ms": {
            "mean": round(float(np.mean(infer_times_a)), 3),
            "std": round(float(np.std(infer_times_a)), 3),
            "p50": round(float(np.median(infer_times_a)), 3),
            "p90": round(float(np.percentile(infer_times_a, 90)), 3),
            "p95": round(float(np.percentile(infer_times_a, 95)), 3),
            "p99": round(float(np.percentile(infer_times_a, 99)), 3),
        },
        "total_window_ms": {
            "mean": round(float(np.mean(total_times_a)), 3),
            "std": round(float(np.std(total_times_a)), 3),
            "p50": round(float(np.median(total_times_a)), 3),
            "p95": round(float(np.percentile(total_times_a, 95)), 3),
            "p99": round(float(np.percentile(total_times_a, 99)), 3),
        },
    }
    print(f"AASIST: Median Inference = {results['aasist']['inference_ms']['p50']} ms | Total Window = {results['aasist']['total_window_ms']['p50']} ms")

    # =====================================================================
    # Benchmark RawGAT-ST (PyTorch Native CUDA)
    # =====================================================================
    print("\n--- Benchmarking RawGAT-ST (PyTorch Native CUDA) ---", flush=True)

    # Warmup
    for _ in range(N_WARMUP):
        _ = rawgat.analyze(raw_audio)
    torch.cuda.synchronize()

    prep_times_r = []
    infer_times_r = []
    total_times_r = []

    from backend.app.services.rawgat_detector import _prepare_audio

    for _ in range(N_REPS):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        inp_np = _prepare_audio(raw_audio)
        tensor = torch.from_numpy(inp_np).unsqueeze(0).to(rawgat._device)
        torch.cuda.synchronize()
        t1 = time.perf_counter()

        with torch.no_grad():
            _ = rawgat._model(tensor)
        torch.cuda.synchronize()
        t2 = time.perf_counter()

        prep_times_r.append((t1 - t0) * 1000.0)
        infer_times_r.append((t2 - t1) * 1000.0)
        total_times_r.append((t2 - t0) * 1000.0)

    results["rawgat_st"] = {
        "preprocessing_ms": {
            "mean": round(float(np.mean(prep_times_r)), 3),
            "std": round(float(np.std(prep_times_r)), 3),
            "p50": round(float(np.median(prep_times_r)), 3),
            "p95": round(float(np.percentile(prep_times_r, 95)), 3),
            "p99": round(float(np.percentile(prep_times_r, 99)), 3),
        },
        "inference_ms": {
            "mean": round(float(np.mean(infer_times_r)), 3),
            "std": round(float(np.std(infer_times_r)), 3),
            "p50": round(float(np.median(infer_times_r)), 3),
            "p90": round(float(np.percentile(infer_times_r, 90)), 3),
            "p95": round(float(np.percentile(infer_times_r, 95)), 3),
            "p99": round(float(np.percentile(infer_times_r, 99)), 3),
        },
        "total_window_ms": {
            "mean": round(float(np.mean(total_times_r)), 3),
            "std": round(float(np.std(total_times_r)), 3),
            "p50": round(float(np.median(total_times_r)), 3),
            "p95": round(float(np.percentile(total_times_r, 95)), 3),
            "p99": round(float(np.percentile(total_times_r, 99)), 3),
        },
    }
    print(f"RawGAT-ST: Median Inference = {results['rawgat_st']['inference_ms']['p50']} ms | Total Window = {results['rawgat_st']['total_window_ms']['p50']} ms")

    # Ratio comparison
    ratio_infer = results["rawgat_st"]["inference_ms"]["p50"] / results["aasist"]["inference_ms"]["p50"]
    ratio_total = results["rawgat_st"]["total_window_ms"]["p50"] / results["aasist"]["total_window_ms"]["p50"]
    results["comparison"] = {
        "median_inference_ratio_rawgat_over_aasist": round(ratio_infer, 3),
        "median_total_ratio_rawgat_over_aasist": round(ratio_total, 3),
        "speedup_aasist_over_rawgat": round(ratio_infer, 2),
    }
    print(f"\nSpeedup (AASIST over RawGAT-ST inference): {results['comparison']['speedup_aasist_over_rawgat']}x")

    out_file = PROJECT_ROOT / "research" / "results" / "phase4b" / "synchronized_latency_audit.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved synchronized latency audit to: {out_file}")
    return results


if __name__ == "__main__":
    benchmark_model_latency()
