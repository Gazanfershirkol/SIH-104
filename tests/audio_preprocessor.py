
import numpy as np


class AudioPreprocessor:
    """
    Prepares microphone audio for VoxShield analysis.

    Target:
        16 kHz
        mono
        float32
        approximately normalized speech waveform
    """

    TARGET_SAMPLE_RATE = 16000

    # Target RMS level for normalization.
    TARGET_RMS = 0.05

    # Below this RMS level we consider the window
    # effectively silent for this prototype.
    MIN_RMS = 0.005

    def __init__(self, sample_rate=16000):
        self.sample_rate = sample_rate

    def process(self, audio):
        audio = np.asarray(audio, dtype=np.float32)

        # Convert stereo/multi-channel → mono.
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)

        # Remove DC offset.
        audio = audio - np.mean(audio)

        # Measure original RMS.
        rms = float(np.sqrt(np.mean(audio ** 2)))

        # Silence / extremely low-energy detection.
        if rms < self.MIN_RMS:
            return {
                "audio": audio,
                "rms_before": rms,
                "rms_after": rms,
                "speech_active": False,
            }

        # RMS normalization.
        normalized = (
            audio * (self.TARGET_RMS / (rms + 1e-8))
        )

        # Prevent extreme amplification.
        peak = np.max(np.abs(normalized))

        if peak > 1.0:
            normalized = normalized / peak

        rms_after = float(
            np.sqrt(np.mean(normalized ** 2))
        )

        return {
            "audio": normalized.astype(np.float32),
            "rms_before": rms,
            "rms_after": rms_after,
            "speech_active": True,
        }


if __name__ == "__main__":
    print("Audio preprocessor module loaded successfully.")