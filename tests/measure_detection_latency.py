"""
VoxShield Real Detection Latency Measurement Script
Phase 3D - Step 4

Measures real execution latencies:
1. Backend inference latency (analysis_start -> analysis_end)
2. End-to-end WebSocket roundtrip latency (triggering chunk sent -> analysis frame received)
3. Component breakdown (AASIST, Speaker Verification, Fusion Engine)
4. Runtime hardware environment (CUDA GPU vs CPU fallback)

Uses real audio: audio/identity_clone_eval/identity_clone_02.wav
"""

import asyncio
import json
import math
from pathlib import Path
import statistics
import sys
import time
from typing import Any, Dict, List, Optional

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import librosa
import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch
import websockets


def get_runtime_environment() -> Dict[str, Any]:
    """Detect actual execution device and ONNX providers."""
    cuda_available = torch.cuda.is_available()
    device_name = torch.cuda.get_device_name(0) if cuda_available else "CPU"
    providers = ort.get_available_providers()
    onnx_cuda = "CUDAExecutionProvider" in providers

    runtime_desc = "CUDA" if (cuda_available and onnx_cuda) else "CPU"
    return {
        "device": device_name,
        "runtime": runtime_desc,
        "torch_cuda": cuda_available,
        "onnx_cuda": onnx_cuda,
        "onnx_providers": providers,
    }


def compute_descriptive_stats(data: List[float]) -> Dict[str, float]:
    if not data:
        return {"count": 0, "mean": 0.0, "median": 0.0, "min": 0.0, "max": 0.0, "std": 0.0}
    return {
        "count": len(data),
        "mean": round(statistics.mean(data), 2),
        "median": round(statistics.median(data), 2),
        "min": round(min(data), 2),
        "max": round(max(data), 2),
        "std": round(statistics.stdev(data), 2) if len(data) > 1 else 0.0,
    }


async def run_latency_benchmark(
    ws_url: str = "ws://127.0.0.1:8000/ws/stream?context_risk=0.8",
    target_windows: int = 5,
) -> Dict[str, Any]:
    env_info = get_runtime_environment()

    # 1. Load real audio test file
    audio_path = PROJECT_ROOT / "audio" / "identity_clone_eval" / "identity_clone_02.wav"
    if not audio_path.exists():
        raise FileNotFoundError(f"Test sample not found at: {audio_path}")

    audio_raw, sr = sf.read(str(audio_path), dtype="float32")
    if audio_raw.ndim > 1:
        audio_raw = np.mean(audio_raw, axis=1)
    if sr != 16000:
        audio_raw = librosa.resample(audio_raw, orig_sr=sr, target_sr=16000).astype(np.float32)
        sr = 16000

    print("=" * 70)
    print("VOXSHIELD REAL-TIME LATENCY BENCHMARK")
    print("=" * 70)
    print(f"Sample: {audio_path.name}")
    print(f"Sample Rate: {sr} Hz | Audio Length: {len(audio_raw)} samples ({len(audio_raw)/sr:.2f}s)")
    print(f"Runtime Environment: {env_info['runtime']} ({env_info['device']})")
    print(f"Target Warm Windows: {target_windows}")
    print("=" * 70)

    # 2. Warm-up Phase
    print("\n[Phase 1] Warm-up: Initializing pipeline & executing cold-start analysis...")
    cold_start_timing: Optional[Dict[str, Any]] = None
    async with websockets.connect(ws_url) as ws_warmup:
        await ws_warmup.recv()  # status
        warmup_chunk = audio_raw[:64600].tobytes()
        t_trigger = time.perf_counter()
        await ws_warmup.send(warmup_chunk)
        res_raw = await asyncio.wait_for(ws_warmup.recv(), timeout=10.0)
        t_recv = time.perf_counter()
        warmup_frame = json.loads(res_raw)
        cold_e2e = round((t_recv - t_trigger) * 1000.0, 2)
        cold_backend = warmup_frame.get("timing", {}).get("backend_inference_ms", 0.0)
        cold_start_timing = {
            "cold_backend_ms": cold_backend,
            "cold_e2e_ms": cold_e2e,
            "timing": warmup_frame.get("timing", {}),
        }
        print(f"  Warm-up completed: Backend = {cold_backend} ms | End-to-end = {cold_e2e} ms")

    # 3. Measurement Phase (Warm Inference across multiple windows)
    print(f"\n[Phase 2] Streaming measurement across {target_windows} warm analysis windows...")
    window_results: List[Dict[str, Any]] = []

    async with websockets.connect(ws_url) as ws:
        status_msg = await ws.recv()
        status_data = json.loads(status_msg)
        session_id = status_data.get("session_id", "unknown")
        print(f"  Session established: {session_id[:16]}...")

        # We will stream in 16,000-sample chunks (1.0s steps)
        # Window size is 64,600 samples (~4.04s)
        # To get >= 5 windows, we cycle the audio
        step_samples = 16000
        total_audio_stream = np.tile(audio_raw, 3)  # repeat to ensure sufficient continuous stream

        offset = 0
        total_sent = 0
        window_idx = 0

        # Background task to stream chunks and record trigger timestamps
        trigger_timestamps: Dict[int, float] = {}

        while window_idx < target_windows and offset + step_samples <= len(total_audio_stream):
            chunk = total_audio_stream[offset : offset + step_samples]
            chunk_bytes = chunk.tobytes()
            total_sent += len(chunk)
            offset += step_samples

            # Record timestamp when sending chunk that meets or advances window
            sent_time = time.perf_counter()
            await ws.send(chunk_bytes)

            # Check if this chunk triggers a window (first window at 64600, then every 16000)
            if total_sent >= 64600:
                expected_seq = 1 + (total_sent - 64600) // step_samples
                if expected_seq not in trigger_timestamps:
                    trigger_timestamps[expected_seq] = sent_time

            # Small inter-chunk sleep to simulate real-time ingestion
            await asyncio.sleep(0.05)

            # Check for incoming analysis frames
            try:
                msg = await asyncio.wait_for(ws.recv(), timeout=0.8)
                t_recv = time.perf_counter()
                frame = json.loads(msg)

                if frame.get("type") == "analysis":
                    window_idx += 1
                    seq = frame["sequence"]
                    t_trigger = trigger_timestamps.get(seq, t_recv - 0.05)
                    e2e_ms = round((t_recv - t_trigger) * 1000.0, 2)
                    backend_ms = frame.get("timing", {}).get("backend_inference_ms", 0.0)
                    aasist_ms = frame.get("timing", {}).get("aasist_ms", 0.0)
                    speaker_ms = frame.get("timing", {}).get("speaker_ms", 0.0)
                    fusion_ms = frame.get("timing", {}).get("fusion_ms", 0.0)

                    entry = {
                        "window_index": window_idx,
                        "sequence": seq,
                        "audio_duration": frame["audio_duration"],
                        "backend_ms": backend_ms,
                        "e2e_ms": e2e_ms,
                        "aasist_ms": aasist_ms,
                        "speaker_ms": speaker_ms,
                        "fusion_ms": fusion_ms,
                        "risk_score": frame["risk"]["score"],
                        "risk_level": frame["risk"]["level"],
                    }
                    window_results.append(entry)
                    print(f"  Captured Window #{window_idx} (Seq #{seq}): Backend = {backend_ms} ms | E2E = {e2e_ms} ms | Risk = {entry['risk_score']:.1f} ({entry['risk_level']})")
            except asyncio.TimeoutError:
                pass

        # Drain any remaining frames
        while window_idx < target_windows:
            try:
                msg = await asyncio.wait_for(ws.recv(), timeout=2.0)
                t_recv = time.perf_counter()
                frame = json.loads(msg)
                if frame.get("type") == "analysis":
                    window_idx += 1
                    seq = frame["sequence"]
                    t_trigger = trigger_timestamps.get(seq, t_recv - 0.05)
                    e2e_ms = round((t_recv - t_trigger) * 1000.0, 2)
                    backend_ms = frame.get("timing", {}).get("backend_inference_ms", 0.0)
                    entry = {
                        "window_index": window_idx,
                        "sequence": seq,
                        "audio_duration": frame["audio_duration"],
                        "backend_ms": backend_ms,
                        "e2e_ms": e2e_ms,
                        "aasist_ms": frame.get("timing", {}).get("aasist_ms", 0.0),
                        "speaker_ms": frame.get("timing", {}).get("speaker_ms", 0.0),
                        "fusion_ms": frame.get("timing", {}).get("fusion_ms", 0.0),
                        "risk_score": frame["risk"]["score"],
                        "risk_level": frame["risk"]["level"],
                    }
                    window_results.append(entry)
                    print(f"  Captured Window #{window_idx} (Seq #{seq}): Backend = {backend_ms} ms | E2E = {e2e_ms} ms | Risk = {entry['risk_score']:.1f} ({entry['risk_level']})")
            except asyncio.TimeoutError:
                break

    # =========================================================================
    # CALCULATE DESCRIPTIVE STATISTICS
    # =========================================================================
    backend_latencies = [w["backend_ms"] for w in window_results]
    e2e_latencies = [w["e2e_ms"] for w in window_results]
    aasist_times = [w["aasist_ms"] for w in window_results]
    speaker_times = [w["speaker_ms"] for w in window_results]
    fusion_times = [w["fusion_ms"] for w in window_results]

    backend_stats = compute_descriptive_stats(backend_latencies)
    e2e_stats = compute_descriptive_stats(e2e_latencies)
    aasist_stats = compute_descriptive_stats(aasist_times)
    speaker_stats = compute_descriptive_stats(speaker_times)
    fusion_stats = compute_descriptive_stats(fusion_times)

    # =========================================================================
    # FORMATTED BENCHMARK OUTPUT
    # =========================================================================
    print("\n" + "=" * 60)
    print("VOXSHIELD REAL-TIME LATENCY BENCHMARK")
    print("=" * 60)
    print(f"Sample:\n{audio_path.name}\n")
    print(f"Windows analyzed:\n{len(window_results)}\n")
    print(f"Execution Hardware / Runtime:\n{env_info['runtime']} ({env_info['device']})\n")

    print("BACKEND INFERENCE LATENCY")
    print(f"Mean:     {backend_stats['mean']:.2f} ms")
    print(f"Median:   {backend_stats['median']:.2f} ms")
    print(f"Min:      {backend_stats['min']:.2f} ms")
    print(f"Max:      {backend_stats['max']:.2f} ms")
    print(f"Std Dev:  {backend_stats['std']:.2f} ms\n")

    print("END-TO-END LATENCY")
    print(f"Mean:     {e2e_stats['mean']:.2f} ms")
    print(f"Median:   {e2e_stats['median']:.2f} ms")
    print(f"Min:      {e2e_stats['min']:.2f} ms")
    print(f"Max:      {e2e_stats['max']:.2f} ms")
    print(f"Std Dev:  {e2e_stats['std']:.2f} ms\n")

    print("COMPONENT BREAKDOWN (Average warm inference):")
    print(f"  AASIST Inference       : {aasist_stats['mean']:.2f} ms ({aasist_stats['mean']/backend_stats['mean']*100:.1f}%)")
    print(f"  Speaker Verification   : {speaker_stats['mean']:.2f} ms ({speaker_stats['mean']/backend_stats['mean']*100:.1f}%)")
    print(f"  Multi-signal Fusion    : {fusion_stats['mean']:.2f} ms ({fusion_stats['mean']/backend_stats['mean']*100:.1f}%)\n")

    if cold_start_timing:
        print("COLD-START / WARM-UP LATENCY:")
        print(f"  First Window Backend Inference : {cold_start_timing['cold_backend_ms']} ms")
        print(f"  First Window End-to-End Latency: {cold_start_timing['cold_e2e_ms']} ms\n")

    print("Per-window:\n")
    for w in window_results:
        print(f"Window #{w['window_index']}")
        print(f"Backend:    {w['backend_ms']:.2f} ms")
        print(f"End-to-end: {w['e2e_ms']:.2f} ms")
        print(f"AASIST:     {w['aasist_ms']:.2f} ms | Speaker: {w['speaker_ms']:.2f} ms | Fusion: {w['fusion_ms']:.2f} ms")
        print(f"Risk:       {w['risk_score']:.2f}")
        print(f"Level:      {w['risk_level']}\n")

    print("=" * 60)
    print("CLAIM SAFETY STATEMENT:")
    print(f"Under the tested local development environment ({env_info['device']}),")
    print(f"the observed median end-to-end latency was {e2e_stats['median']:.2f} ms")
    print(f"(median backend inference latency was {backend_stats['median']:.2f} ms).")
    print("These measurements reflect local prototype performance on developer hardware")
    print("and do NOT represent a guaranteed SLA or production network latency.")
    print("=" * 60)

    return {
        "sample": audio_path.name,
        "runtime": env_info,
        "windows_count": len(window_results),
        "backend_stats": backend_stats,
        "e2e_stats": e2e_stats,
        "component_stats": {
            "aasist": aasist_stats,
            "speaker": speaker_stats,
            "fusion": fusion_stats,
        },
        "windows": window_results,
    }


if __name__ == "__main__":
    asyncio.run(run_latency_benchmark())
