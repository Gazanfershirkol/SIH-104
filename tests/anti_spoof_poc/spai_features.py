"""Spectral-Prosodic Artifact Index (SPAI) — Option B Second Anti-Spoof Signal POC.

A-priori design (declared before any data was examined):

Option B: feature-based detector using signal representations that differ from
AASIST's learned sinc+graph-attention front-end. SPAI measures prosodic
micro-dynamics (F0 stability, harmonics-to-noise ratio) and spectral
structure (high-frequency energy, tonal flatness, spectral flux) that
vocoder artifacts and reconstruction pipelines tend to alter relative
to natural human speech.

Five independent flags, each with a pre-declared absolute cutoff motivated
by published acoustic signal ranges (not tuned to this data):

  1. PITCH_STATIC   — F0 coefficient-of-variation < 0.10 over voiced frames
                       (natural read speech typically has F0 CV > 0.12)
  2. LOW_HNR        — mean harmonics-to-noise proxy < 6.0 dB over voiced frames
                       (natural voiced speech: ~10-25 dB)
  3. BANDLIMITED    — high-frequency energy (6-8 kHz) < 0.5% of total energy
                       (vocoder/conversion artifacts and heavy codecs roll off)
  4. TONAL_LOW_FLAT — spectral flatness (geometric/arithmetic of power) mean
                       over active frames < 0.08 (natural speech shows more
                       spectral variation; very tonal / buzzy signals lower)
  5. STATIC_FLUX    — relative spectral flux mean < 0.04 over active frames
                       (natural speech carries constant spectral movement)

Composite: second_signal_score = count of active flags (0..5).
second_signal_status = "FLAGGED" if score >= 2, else "OK".

SILENT / NEAR-SILENT windows (active frame fraction < 0.10) receive
status "INSUFFICIENT" and an empty score (treated as missing in
analysis — not as OK, not as FLAGGED).

No thresholds were optimized on the clone or the real set; the cutoffs
are absolute published-motivated heuristics applied uniformly.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Tuple

import librosa
import numpy as np

SR = 16000
N_FFT = 2048
HOP = 512
ACTIVE_RMS = 0.005

PITCH_STATIC_CUTOFF = 0.10
LOW_HNR_CUTOFF_DB = 6.0
BANDLIMITED_CUTOFF = 0.005
TONAL_FLAT_CUTOFF = 0.08
STATIC_FLUX_CUTOFF = 0.04

FLAGGED_THRESHOLD = 2
ACTIVE_FRAC_MIN = 0.10

VOICED_RHO_MIN = 0.30
F0_LAG_MIN = SR // 400
F0_LAG_MAX = SR // 65

FLAG_NAMES = ["PITCH_STATIC", "LOW_HNR", "BANDLIMITED", "TONAL_LOW_FLAT", "STATIC_FLUX"]


def _frame_rms(frames: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean(frames ** 2, axis=1))


def _stft_active_mask(w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    S = librosa.stft(w, n_fft=N_FFT, hop_length=HOP, win_length=N_FFT, window="hann")
    mag = np.abs(S).astype(np.float32)
    pad = N_FFT // 2
    wp = np.pad(w, (pad, pad))
    frames = librosa.util.frame(wp, frame_length=N_FFT, hop_length=HOP).T.astype(np.float32)
    rms = _frame_rms(frames)
    active = rms > ACTIVE_RMS
    return mag, active


def _hf_ratio(mag: np.ndarray, active: np.ndarray) -> float:
    freqs = librosa.fft_frequencies(sr=SR, n_fft=N_FFT)
    hf = freqs >= 6000
    total = float(np.sum(mag[:, active] ** 2))
    hf_en = float(np.sum(mag[hf][:, active] ** 2))
    return hf_en / total if total > 1e-12 else np.nan


def _spectral_flatness(mag: np.ndarray, active: np.ndarray) -> float:
    powers = mag[:, active] ** 2 + 1e-12
    geo = np.exp(np.mean(np.log(powers), axis=1))
    ari = np.mean(powers, axis=1)
    flat = geo / ari
    flat = flat[np.isfinite(flat)]
    return float(np.mean(flat)) if len(flat) else np.nan


def _spectral_flux(mag: np.ndarray, active: np.ndarray) -> float:
    if mag.shape[1] < 2 or active.sum() < 2:
        return np.nan
    diff = np.abs(np.diff(mag[:, active], axis=1))
    denom = np.sum(mag[:, active][:, :-1], axis=0) + np.sum(mag[:, active][:, 1:], axis=0)
    denom[denom < 1e-12] = 1.0
    flux = np.mean(np.sum(diff, axis=0) / denom)
    return float(flux)


def _pitch_and_hnr(w: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    nfft = 1024
    hop = HOP
    pad = nfft // 2
    wp = np.pad(w, (pad, pad))
    frames = librosa.util.frame(wp, frame_length=nfft, hop_length=hop).T.astype(np.float32)
    lags = np.arange(F0_LAG_MIN, F0_LAG_MAX + 1, dtype=np.int64)
    fs: list[float] = []
    hnr: list[float] = []
    n_frames = len(frames)
    for fr in frames:
        x = fr - np.mean(fr)
        r0 = float(np.sum(x ** 2))
        if r0 < 1e-9:
            continue
        rho = np.correlate(x, x, mode="full")[nfft - 1 + lags] / r0
        pk = int(np.argmax(rho))
        r = float(np.clip(rho[pk], 0.0, 0.999))
        if r > VOICED_RHO_MIN:
            fs.append(SR / lags[pk])
            hnr.append(10.0 * math.log10(r / (1.0 - r) + 1e-12))
    voiced_ratio = len(fs) / n_frames if n_frames else 0.0
    return np.array(fs, dtype=np.float32), np.array(hnr, dtype=np.float32), voiced_ratio


def compute_spai(window: np.ndarray) -> Dict[str, Any]:
    w = np.asarray(window, dtype=np.float32).ravel()
    total_rms = float(np.sqrt(np.mean(w ** 2)))
    if total_rms < 1e-6:
        return dict(
            score="", status="INSUFFICIENT",
            f0_cv=np.nan, hnr_db=np.nan, hf_ratio=np.nan,
            flatness_mean=np.nan, flux_mean=np.nan,
            voiced_ratio=0.0, active_frac=0.0,
            flags={f: False for f in FLAG_NAMES},
        )

    fs, hnr_arr, voiced_ratio = _pitch_and_hnr(w)
    f0_cv = float(np.std(fs) / np.mean(fs)) if len(fs) >= 2 else np.nan
    pitch_static = (not np.isnan(f0_cv)) and f0_cv < PITCH_STATIC_CUTOFF

    hnr_db = float(np.mean(hnr_arr)) if len(hnr_arr) >= 3 else np.nan
    low_hnr = (not np.isnan(hnr_db)) and hnr_db < LOW_HNR_CUTOFF_DB

    mag, active = _stft_active_mask(w)
    active_frac = float(np.mean(active))

    if active_frac < ACTIVE_FRAC_MIN:
        return dict(
            score="", status="INSUFFICIENT",
            f0_cv=f0_cv if np.isfinite(f0_cv) else np.nan,
            hnr_db=hnr_db if np.isfinite(hnr_db) else np.nan,
            hf_ratio=np.nan, flatness_mean=np.nan, flux_mean=np.nan,
            voiced_ratio=voiced_ratio, active_frac=active_frac,
            flags={f: False for f in FLAG_NAMES},
        )

    hf = _hf_ratio(mag, active)
    bandlimited = (not np.isnan(hf)) and hf < BANDLIMITED_CUTOFF

    flat = _spectral_flatness(mag, active)
    tonal = (not np.isnan(flat)) and flat < TONAL_FLAT_CUTOFF

    flux = _spectral_flux(mag, active)
    static_flux = (not np.isnan(flux)) and flux < STATIC_FLUX_CUTOFF

    flags = dict(PITCH_STATIC=pitch_static, LOW_HNR=low_hnr, BANDLIMITED=bandlimited,
                 TONAL_LOW_FLAT=tonal, STATIC_FLUX=static_flux)
    score = sum(flags.values())
    status = "FLAGGED" if score >= FLAGGED_THRESHOLD else "OK"

    return dict(
        score=score, status=status,
        f0_cv=f0_cv if np.isfinite(f0_cv) else np.nan,
        hnr_db=hnr_db if np.isfinite(hnr_db) else np.nan,
        hf_ratio=hf, flatness_mean=flat, flux_mean=flux,
        voiced_ratio=voiced_ratio, active_frac=active_frac,
        flags=flags,
    )