"""
VoxShield Prosody and Behavioral Analysis Service
Phase 3D - Step 2 (SIH Problem Statement 26104)

Extracts interpretable speech-behavior features from an audio waveform:
1. Pitch statistics & fundamental frequency (F0) variability
2. Frame-level RMS energy and dynamic range (dB)
3. Pause and silence distribution
4. Speech rate proxy (events/second of active speech)
5. Prosody anomaly score (0-100 bounded prototype heuristic)

IMPORTANT DISCLAIMER:
Prosody features are prototype behavioral indicators and are not individually
sufficient to classify synthetic speech. Modern neural TTS and voice conversion
models can produce natural-sounding pitch contours and realistic pauses.
This module provides behavioral telemetry intended for multi-signal fusion,
not standalone classification.
"""

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import librosa
import numpy as np
import soundfile as sf


class ProsodyAnalyzer:
    """
    Lightweight DSP-based prosody and speech-behavior analyzer for 16 kHz mono audio.
    """

    TARGET_SR: int = 16000
    FRAME_LEN: int = 512
    HOP_LEN: int = 256
    MIN_F0: float = 65.0
    MAX_F0: float = 400.0

    def __init__(self, baseline: Optional[Dict[str, Any]] = None, sample_rate: int = 16000):
        self.sample_rate = sample_rate
        self.baseline = baseline

    @staticmethod
    def load_audio(audio_path: Union[Path, str]) -> Tuple[np.ndarray, int]:
        """Load audio, convert to mono float32, and resample to 16 kHz if required."""
        path = Path(audio_path)
        if not path.exists():
            raise FileNotFoundError(f"Audio file not found: {path}")

        audio, sr = sf.read(str(path), dtype="float32")
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)

        audio = np.nan_to_num(audio.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)

        if sr != 16000:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=16000).astype(np.float32)
            sr = 16000

        return audio, sr

    def _extract_frames(self, audio: np.ndarray) -> np.ndarray:
        """Extract overlapping frames using sliding window view."""
        if len(audio) < self.FRAME_LEN:
            padded = np.pad(audio, (0, self.FRAME_LEN - len(audio)))
            return padded[np.newaxis, :]
        return np.lib.stride_tricks.sliding_window_view(audio, self.FRAME_LEN)[::self.HOP_LEN]

    def _estimate_f0(self, frames: np.ndarray, sr: int) -> Tuple[List[float], int]:
        """
        Lightweight FFT-based autocorrelation pitch tracker for each frame.
        Restricted to human fundamental frequency bounds [MIN_F0, MAX_F0].
        """
        min_lag = max(1, int(sr / self.MAX_F0))
        max_lag = min(self.FRAME_LEN - 1, int(sr / self.MIN_F0))

        voiced_f0s: List[float] = []
        for frame in frames:
            mean_val = float(np.mean(frame))
            f_norm = frame - mean_val
            std_val = float(np.std(f_norm))
            if std_val < 1e-4:
                continue

            r = np.correlate(f_norm, f_norm, mode="full")
            r = r[len(f_norm) - 1 :]
            if len(r) <= min_lag:
                continue

            lag_region = r[min_lag : min(len(r), max_lag)]
            if len(lag_region) > 0:
                peak_idx = int(np.argmax(lag_region))
                peak_lag = min_lag + peak_idx
                # Voicing threshold: normalized correlation peak > 0.35
                if r[0] > 1e-6 and (r[peak_lag] / r[0]) > 0.35:
                    f0 = float(sr / peak_lag)
                    if self.MIN_F0 <= f0 <= self.MAX_F0:
                        voiced_f0s.append(f0)

        return voiced_f0s, len(voiced_f0s)

    def analyze_audio(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
    ) -> Dict[str, Any]:
        """
        Extract prosody and behavioral features from a mono float32 audio waveform.
        Returns a clean, JSON-serializable dictionary.
        """
        notes: List[str] = [
            "Prosody features are prototype behavioral indicators and are not individually sufficient to classify synthetic speech."
        ]

        # Handle edge cases: empty or non-array
        if audio is None or len(audio) == 0:
            return self._empty_result(["Input audio is empty or null."])

        # Preprocess: sanitize and mono conversion
        audio = np.asarray(audio, dtype=np.float32)
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)

        # Resample if needed
        if sample_rate != self.TARGET_SR and len(audio) > 0:
            audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=self.TARGET_SR).astype(np.float32)
            sample_rate = self.TARGET_SR

        duration_sec = float(len(audio) / sample_rate)
        if duration_sec < 0.15:
            notes.append("Audio duration is very short (<150ms); prosody statistics may have high variance.")

        # Check for near-total silence
        peak_amp = float(np.max(np.abs(audio))) if len(audio) > 0 else 0.0
        if peak_amp < 1e-4:
            res = self._empty_result(notes + ["Audio signal is silent or near zero amplitude."])
            res["pauses"]["total_duration_sec"] = round(duration_sec, 4)
            res["pauses"]["pause_duration_sec"] = round(duration_sec, 4)
            res["pauses"]["pause_ratio"] = 1.0
            return res

        # 1. Frame-level Energy Analysis
        frames = self._extract_frames(audio)
        rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-12)
        rms_db = 20.0 * np.log10(np.maximum(rms, 1e-6))

        mean_db = float(np.mean(rms_db))
        median_db = float(np.median(rms_db))
        std_db = float(np.std(rms_db))
        min_db = float(np.min(rms_db))
        max_db = float(np.max(rms_db))
        dynamic_range_db = float(max_db - min_db)

        # 2. Pause & Silence Analysis (Adaptive Energy Threshold)
        # Using 95th percentile peak energy minus 30 dB as adaptive speech/pause cutoff
        high_energy_db = float(np.percentile(rms_db, 95))
        adaptive_silence_threshold = max(high_energy_db - 30.0, -60.0)
        is_pause_frame = rms_db < adaptive_silence_threshold

        pause_frame_count = int(np.sum(is_pause_frame))
        total_frames = len(rms_db)
        pause_ratio = float(pause_frame_count / total_frames) if total_frames > 0 else 0.0
        pause_ratio = max(0.0, min(1.0, pause_ratio))

        pause_duration_sec = round(duration_sec * pause_ratio, 4)
        voiced_duration_sec = round(duration_sec * (1.0 - pause_ratio), 4)

        # Calculate contiguous pause segments (>= 100ms)
        pause_segments: List[float] = []
        current_len = 0
        hop_sec = self.HOP_LEN / sample_rate
        for p in is_pause_frame:
            if p:
                current_len += 1
            else:
                if current_len > 0:
                    seg_sec = current_len * hop_sec
                    if seg_sec >= 0.08:  # at least 80ms
                        pause_segments.append(seg_sec)
                    current_len = 0
        if current_len > 0:
            seg_sec = current_len * hop_sec
            if seg_sec >= 0.08:
                pause_segments.append(seg_sec)

        pause_count = len(pause_segments)
        median_pause = float(np.median(pause_segments)) if pause_segments else 0.0
        max_pause = float(np.max(pause_segments)) if pause_segments else 0.0

        # 3. Fundamental Frequency (F0) / Pitch Estimation
        f0_list, voiced_frames = self._estimate_f0(frames, sample_rate)
        if voiced_frames > 0:
            f0_arr = np.array(f0_list, dtype=np.float32)
            f0_mean = float(np.mean(f0_arr))
            f0_median = float(np.median(f0_arr))
            f0_std = float(np.std(f0_arr))
            f0_min = float(np.min(f0_arr))
            f0_max = float(np.max(f0_arr))
            f0_range = float(f0_max - f0_min)
            f0_cv = float(f0_std / f0_mean) if f0_mean > 0 else 0.0
        else:
            f0_mean = 0.0
            f0_median = 0.0
            f0_std = 0.0
            f0_min = 0.0
            f0_max = 0.0
            f0_range = 0.0
            f0_cv = 0.0
            notes.append("No sustained voiced pitch frames detected above correlation threshold.")

        # 4. Speech Rate Proxy (Onset Energy Peaks per Active Second)
        try:
            onset_env = librosa.onset.onset_strength(y=audio, sr=sample_rate, hop_length=self.HOP_LEN)
            peaks = librosa.util.peak_pick(
                onset_env,
                pre_max=3,
                post_max=3,
                pre_avg=3,
                post_avg=3,
                delta=0.5,
                wait=3,
            )
            estimated_speech_events = int(len(peaks))
        except Exception:
            estimated_speech_events = 0

        active_dur = max(voiced_duration_sec, 0.4)
        speech_rate_proxy = round(float(estimated_speech_events / active_dur), 2)

        # 5. Prosody Anomaly Score Computation
        anomaly_score = self._compute_anomaly_score(
            f0_std=f0_std,
            f0_cv=f0_cv,
            energy_std_db=std_db,
            dynamic_range_db=dynamic_range_db,
            pause_ratio=pause_ratio,
            speech_rate_proxy=speech_rate_proxy,
            voiced_frames=voiced_frames,
            notes=notes,
        )

        return {
            "prosody_anomaly_score": round(anomaly_score, 2),
            "pitch": {
                "voiced_frames": int(voiced_frames),
                "mean_hz": round(f0_mean, 2),
                "median_hz": round(f0_median, 2),
                "std_hz": round(f0_std, 2),
                "min_hz": round(f0_min, 2),
                "max_hz": round(f0_max, 2),
                "range_hz": round(f0_range, 2),
                "cv": round(f0_cv, 4),
            },
            "energy": {
                "mean_db": round(mean_db, 2),
                "median_db": round(median_db, 2),
                "std_db": round(std_db, 2),
                "min_db": round(min_db, 2),
                "max_db": round(max_db, 2),
                "dynamic_range_db": round(dynamic_range_db, 2),
            },
            "pauses": {
                "total_duration_sec": round(duration_sec, 4),
                "voiced_duration_sec": round(voiced_duration_sec, 4),
                "pause_duration_sec": round(pause_duration_sec, 4),
                "pause_ratio": round(pause_ratio, 4),
                "pause_count": int(pause_count),
                "median_pause_seconds": round(median_pause, 4),
                "max_pause_seconds": round(max_pause, 4),
            },
            "speech_rate_proxy": round(speech_rate_proxy, 2),
            "estimated_speech_events": int(estimated_speech_events),
            "notes": notes,
        }

    def _compute_anomaly_score(
        self,
        f0_std: float,
        f0_cv: float,
        energy_std_db: float,
        dynamic_range_db: float,
        pause_ratio: float,
        speech_rate_proxy: float,
        voiced_frames: int,
        notes: List[str],
    ) -> float:
        """
        Conservative prototype prosody anomaly score (0-100).
        Evaluates deviation from baseline distribution or intrinsic monotonicity.
        """
        # If genuine baseline is provided, evaluate Mahalanobis/Z-score distance
        if self.baseline and self.baseline.get("count", 0) >= 3:
            z_f0 = abs(f0_std - self.baseline["f0_std_mean"]) / max(self.baseline["f0_std_std"], 5.0)
            z_energy = abs(energy_std_db - self.baseline["energy_std_mean"]) / max(self.baseline["energy_std_std"], 2.0)
            z_pause = abs(pause_ratio - self.baseline["pause_ratio_mean"]) / max(self.baseline["pause_ratio_std"], 0.05)
            z_rate = abs(speech_rate_proxy - self.baseline["rate_mean"]) / max(self.baseline["rate_std"], 1.0)

            # Weight deviations: pitch and energy variability are primary indicators
            avg_z = 0.35 * z_f0 + 0.30 * z_energy + 0.20 * z_pause + 0.15 * z_rate
            score = float(100.0 * (1.0 - math.exp(-0.45 * max(0.0, avg_z - 0.5))))
            score = max(0.0, min(100.0, score))
            notes.append(f"Anomaly score evaluated against genuine reference baseline (z-distance: {avg_z:.2f}).")
            return score

        # Intrinsic heuristic fallback (when no baseline is present)
        penalty: float = 0.0

        if voiced_frames < 10:
            penalty += 15.0
            notes.append("Limited voiced frames available for pitch continuity analysis.")

        # Pitch monotonicity check
        if 0 < f0_cv < 0.10 or (voiced_frames >= 10 and f0_std < 18.0):
            penalty += 25.0
            notes.append("Unusually low fundamental frequency variability detected (potential monotonic synthesis).")
        elif f0_cv > 0.45:
            penalty += 15.0
            notes.append("Elevated pitch instability detected.")

        # Energy dynamic range check
        if dynamic_range_db < 35.0:
            penalty += 20.0
            notes.append("Compressed dynamic range detected.")
        elif energy_std_db < 12.0:
            penalty += 15.0
            notes.append("Unusually constant energy profile detected.")

        # Pause structure check
        if pause_ratio < 0.05:
            penalty += 15.0
            notes.append("Near-continuous vocalization without standard conversational pauses.")
        elif pause_ratio > 0.65:
            penalty += 15.0
            notes.append("Excessive pause ratio relative to vocal activity.")

        # Speech rate check
        if speech_rate_proxy > 11.0:
            penalty += 10.0
            notes.append("High onset density relative to active duration.")
        elif speech_rate_proxy < 1.8 and voiced_frames > 15:
            penalty += 10.0
            notes.append("Low onset rate during active speech.")

        return max(0.0, min(100.0, penalty))

    def build_baseline(self, audio_files: List[Union[Path, str]]) -> Dict[str, Any]:
        """
        Build descriptive reference statistics in memory from genuine development recordings.
        Does NOT train a model or modify dataset files.
        """
        f0_stds: List[float] = []
        f0_cvs: List[float] = []
        energy_stds: List[float] = []
        dynamic_ranges: List[float] = []
        pause_ratios: List[float] = []
        rates: List[float] = []

        valid_files = 0
        for f in audio_files:
            p = Path(f)
            if not p.exists():
                continue
            try:
                audio, sr = self.load_audio(p)
                features = self.analyze_audio(audio, sr)
                if features["pitch"]["voiced_frames"] > 5:
                    f0_stds.append(features["pitch"]["std_hz"])
                    f0_cvs.append(features["pitch"]["cv"])
                    energy_stds.append(features["energy"]["std_db"])
                    dynamic_ranges.append(features["energy"]["dynamic_range_db"])
                    pause_ratios.append(features["pauses"]["pause_ratio"])
                    rates.append(features["speech_rate_proxy"])
                    valid_files += 1
            except Exception as e:
                print(f"Warning: could not process baseline file {p}: {e}")

        if valid_files == 0:
            raise ValueError("No valid audio files could be processed to build baseline.")

        self.baseline = {
            "count": valid_files,
            "f0_std_mean": float(np.mean(f0_stds)),
            "f0_std_std": float(np.std(f0_stds)),
            "f0_cv_mean": float(np.mean(f0_cvs)),
            "f0_cv_std": float(np.std(f0_cvs)),
            "energy_std_mean": float(np.mean(energy_stds)),
            "energy_std_std": float(np.std(energy_stds)),
            "dynamic_range_mean": float(np.mean(dynamic_ranges)),
            "dynamic_range_std": float(np.std(dynamic_ranges)),
            "pause_ratio_mean": float(np.mean(pause_ratios)),
            "pause_ratio_std": float(np.std(pause_ratios)),
            "rate_mean": float(np.mean(rates)),
            "rate_std": float(np.std(rates)),
        }
        return self.baseline

    def analyze_file(self, audio_path: Union[Path, str]) -> Dict[str, Any]:
        """Convenience method to load and analyze an audio file."""
        audio, sr = self.load_audio(audio_path)
        return self.analyze_audio(audio, sample_rate=sr)

    def _empty_result(self, notes: List[str]) -> Dict[str, Any]:
        """Safe zeroed schema returned on edge cases or empty audio."""
        return {
            "prosody_anomaly_score": 0.0,
            "pitch": {
                "voiced_frames": 0,
                "mean_hz": 0.0,
                "median_hz": 0.0,
                "std_hz": 0.0,
                "min_hz": 0.0,
                "max_hz": 0.0,
                "range_hz": 0.0,
                "cv": 0.0,
            },
            "energy": {
                "mean_db": -90.0,
                "median_db": -90.0,
                "std_db": 0.0,
                "min_db": -90.0,
                "max_db": -90.0,
                "dynamic_range_db": 0.0,
            },
            "pauses": {
                "total_duration_sec": 0.0,
                "voiced_duration_sec": 0.0,
                "pause_duration_sec": 0.0,
                "pause_ratio": 0.0,
                "pause_count": 0,
                "median_pause_seconds": 0.0,
                "max_pause_seconds": 0.0,
            },
            "speech_rate_proxy": 0.0,
            "estimated_speech_events": 0,
            "notes": notes,
        }
