import numpy as np
import webrtcvad


class VoiceActivityDetector:
    """
    WebRTC-based Voice Activity Detector.

    Input:
        float32 NumPy audio in range approximately [-1, 1]

    Output:
        speech_active: True when enough frames contain speech
        speech_ratio: fraction of frames classified as speech
    """

    def __init__(
        self,
        sample_rate=16000,
        aggressiveness=2,
        frame_duration_ms=30,
        speech_ratio_threshold=0.35,
    ):
        if sample_rate not in (8000, 16000, 32000, 48000):
            raise ValueError("WebRTC VAD supports 8, 16, 32, or 48 kHz")

        if frame_duration_ms not in (10, 20, 30):
            raise ValueError("Frame duration must be 10, 20, or 30 ms")

        self.sample_rate = sample_rate
        self.frame_duration_ms = frame_duration_ms
        self.speech_ratio_threshold = speech_ratio_threshold

        self.vad = webrtcvad.Vad(aggressiveness)

        self.frame_samples = int(
            sample_rate * frame_duration_ms / 1000
        )

    def _float_to_pcm16(self, audio):
        audio = np.asarray(audio, dtype=np.float32)

        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)

        audio = np.clip(audio, -1.0, 1.0)

        pcm16 = (audio * 32767).astype(np.int16)

        return pcm16

    def analyze(self, audio):
        pcm16 = self._float_to_pcm16(audio)

        frame_size = self.frame_samples

        total_frames = len(pcm16) // frame_size

        if total_frames == 0:
            return {
                "speech_active": False,
                "speech_ratio": 0.0,
                "speech_frames": 0,
                "total_frames": 0,
            }

        speech_frames = 0

        for i in range(total_frames):
            start = i * frame_size
            end = start + frame_size

            frame = pcm16[start:end]

            frame_bytes = frame.tobytes()

            try:
                is_speech = self.vad.is_speech(
                    frame_bytes,
                    self.sample_rate,
                )
            except Exception:
                is_speech = False

            if is_speech:
                speech_frames += 1

        speech_ratio = speech_frames / total_frames

        speech_active = (
            speech_ratio >= self.speech_ratio_threshold
        )

        return {
            "speech_active": speech_active,
            "speech_ratio": round(speech_ratio, 3),
            "speech_frames": speech_frames,
            "total_frames": total_frames,
        }


if __name__ == "__main__":
    print("Voice Activity Detector module loaded successfully.")

    vad = VoiceActivityDetector()

    print(
        f"Sample rate: {vad.sample_rate} Hz"
    )

    print(
        f"Frame duration: {vad.frame_duration_ms} ms"
    )

    print(
        f"Speech threshold: "
        f"{vad.speech_ratio_threshold:.2f}"
    )