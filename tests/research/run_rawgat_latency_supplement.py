"""Phase 2B STEP 7 supplement: apples-to-apples ASIST vs RawGAT warm latency.

Corrects the Phase 2A headline latency comparison (which pit AASIST's GPU-
synchronized ORT latency against RawGAT's CPU-side, unsynchronized launch cost).
Research-only. No production writes.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import adapter as AASIST_AD
import rawgat_st_adapter as RG_AD

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEV = "cuda"
WIN = 64600
AUDIO_PATH = str(_PROJECT_ROOT / "audio" / "genuine_dev" / "genuine_dev_01.wav")

def _summary(ms):
    ms = np.asarray(ms, dtype=float)
    return {
        "n": int(ms.size),
        "median": float(np.median(ms)),
        "p95": float(np.percentile(ms, 95)),
        "p99": float(np.percentile(ms, 99)),
        "mean": float(np.mean(ms)),
    }

def main():
    y = AASIST_AD.load_mono_16k(AUDIO_PATH)
    audio = y[:WIN]
    if len(audio) < WIN:
        audio = np.tile(audio, WIN // len(audio) + 1)[:WIN]

    # ---- AASIST warm (onnxruntime; session.run returns after GPU work) ----
    aasist = AASIST_AD.AASISTAdapter().load()
    aasist_times = []
    for _ in range(5):  # warmup
        aasist.predict(audio)
    for _ in range(60):
        t = time.perf_counter()
        aasist.predict(audio)
        aasist_times.append((time.perf_counter() - t) * 1000.0)
    aasist_s = _summary(aasist_times)

    # ---- RawGAT warm, synchronized (true GPU latency) ----
    rg = RG_AD.RawGATAdapter().load()
    rg_sync = []
    for _ in range(5):
        torch.cuda.synchronize()
        rg.predict(audio)
    for _ in range(60):
        torch.cuda.synchronize()
        t = time.perf_counter()
        rg.predict(audio)
        torch.cuda.synchronize()
        rg_sync.append((time.perf_counter() - t) * 1000.0)
    rg_sync_s = _summary(rg_sync)
    rg_sync_steady = _summary(rg_sync[10:])

    # ---- RawGAT unsynchronized, exactly as predict() measures infer_ms ----
    rg_async = []
    for _ in range(60):
        t0 = time.perf_counter()
        x = torch.tensor(audio, dtype=torch.float32).unsqueeze(0).to(DEV)
        with torch.no_grad():
            _ = rg._model(x)
        rg_async.append((time.perf_counter() - t0) * 1000.0)
    rg_async_s = _summary(rg_async)

    lines = [
        "APPLE-TO-APPLE LATENCY SUPPLEMENT (STEP 7) - RTX 2050",
        "=" * 80,
        f"input: genuine_dev_01.wav pre-padded/truncated 16k mono {WIN} samples",
        f"loop: warm calls only (5 warmup discarded), onnxruntime CUDA vs torch CUDA",
        "",
        f"AASIST  warm n={aasist_s['n']}: median {aasist_s['median']:.2f} ms | "
        f"p95 {aasist_s['p95']:.2f} | p99 {aasist_s['p99']:.2f} | mean {aasist_s['mean']:.2f}",
        f"RawGAT warm n={rg_sync_s['n']}: median {rg_sync_s['median']:.2f} ms | "
        f"p95 {rg_sync_s['p95']:.2f} | p99 {rg_sync_s['p99']:.2f} | mean {rg_sync_s['mean']:.2f}",
        f"RawGAT warm steady-state (drop first 10): median {rg_sync_steady['median']:.2f} ms | "
        f"p95 {rg_sync_steady['p95']:.2f} | p99 {rg_sync_steady['p99']:.2f}",
        f"RawGAT ASYNC launch+copy (Phase 2A method, no sync): median {rg_async_s['median']:.2f} ms",
        "",
        "CORRECTION NOTICE: the Phase 2A headline '10.82 ms' for RawGAT was the",
        "CPU-side cost of tensor creation + kernel launch WITHOUT GPU sync; it does",
        "NOT equal the onnxruntime '87.27 ms' (which is GPU-synchronized). True",
        "apples-to-apples ratio is RawGAT ~" + f"{rg_sync_s['median']/aasist_s['median']:.2f}x" +
        " the AASIST warm latency, not 8.1x. RawGAT true median " +
        f"{rg_sync_steady['median']:.1f}-{rg_sync_s['median']:.1f} ms vs AASIST " +
        f"{aasist_s['median']:.1f} ms - still faster, same order of magnitude.",
    ]
    txt = "\n".join(lines) + "\n"
    (_PROJECT_ROOT / "tests" / "results" / "rawgat_latency_apples_to_apples.txt").write_text(txt, encoding="utf-8")
    print(txt)

if __name__ == "__main__":
    main()