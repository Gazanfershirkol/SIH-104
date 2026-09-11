import math
import queue
import threading
import time

import numpy as np
import sounddevice as sd

from aasist_detector import AASISTDetector
from audio_preprocessor import AudioPreprocessor
from temporal_engine import TemporalEvidenceEngine
from vad import VoiceActivityDetector
from speaker_verifier import SpeakerVerifier


SAMPLE_RATE = 16000
CHANNELS = 1

WINDOW_SECONDS = 4.04
WINDOW_SAMPLES = int(SAMPLE_RATE * WINDOW_SECONDS)

ANALYSIS_INTERVAL = 1.0


class LiveVoxShield:

    def __init__(self):

        print("\n" + "=" * 60)
        print("INITIALIZING VOXSHIELD LIVE")
        print("=" * 60)

        # AI voice anti-spoof detector
        self.aasist = AASISTDetector()

        # Audio normalization
        self.preprocessor = AudioPreprocessor(
            sample_rate=SAMPLE_RATE
        )

        # Voice activity detection
        self.vad = VoiceActivityDetector(
            sample_rate=SAMPLE_RATE,
            aggressiveness=2,
            frame_duration_ms=30,
            speech_ratio_threshold=0.35
        )

        # Trusted speaker verification
        self.speaker = SpeakerVerifier(
            threshold=0.68,
            device="cuda"
        )

        # Temporal evidence
        self.temporal = TemporalEvidenceEngine(
            history_size=5,
            decay=0.70,
            suspicious_threshold=55.0
        )

        # Audio queue
        self.audio_queue = queue.Queue()

        # Rolling audio buffer
        self.audio_buffer = np.zeros(
            WINDOW_SAMPLES,
            dtype=np.float32
        )

        self.running = False

        print("\nVoxShield Live initialized successfully.")

    # ---------------------------------------------------------
    # MICROPHONE CALLBACK
    # ---------------------------------------------------------

    def audio_callback(
        self,
        indata,
        frames,
        time_info,
        status
    ):

        if status:
            print(f"\nAudio status: {status}")

        audio = indata[:, 0].copy()

        try:
            self.audio_queue.put_nowait(audio)

        except queue.Full:
            pass

    # ---------------------------------------------------------
    # ADD AUDIO TO ROLLING BUFFER
    # ---------------------------------------------------------

    def add_audio(self, audio):

        audio = np.asarray(
            audio,
            dtype=np.float32
        )

        if len(audio) >= WINDOW_SAMPLES:

            self.audio_buffer = audio[-WINDOW_SAMPLES:]

        else:

            self.audio_buffer = np.roll(
                self.audio_buffer,
                -len(audio)
            )

            self.audio_buffer[-len(audio):] = audio

    # ---------------------------------------------------------
    # ANALYZE CURRENT WINDOW
    # ---------------------------------------------------------

    def analyze_window(self):

        raw_audio = self.audio_buffer.copy()

        # -----------------------------------------------------
        # AUDIO PREPROCESSING
        # -----------------------------------------------------

        processed = self.preprocessor.process(
            raw_audio
        )

        audio = processed["audio"]

        rms_before = processed["rms_before"]
        rms_after = processed["rms_after"]

        # -----------------------------------------------------
        # VOICE ACTIVITY DETECTION
        # -----------------------------------------------------

        vad_result = self.vad.analyze(audio)

        speech_active = vad_result["speech_active"]
        speech_ratio = vad_result["speech_ratio"]

        print("\n" + "-" * 70)

        print(
            f"Window:             {WINDOW_SECONDS:.2f}s"
        )

        print(
            f"RMS before:         {rms_before:.6f}"
        )

        print(
            f"RMS after:          {rms_after:.6f}"
        )

        print(
            f"Speech ratio:       {speech_ratio * 100:.1f}%"
        )

        print(
            f"Speech active:      {'YES' if speech_active else 'NO'}"
        )

        # -----------------------------------------------------
        # IGNORE SILENCE
        # -----------------------------------------------------

        if not speech_active:

            self.temporal.reset()

            print(
                "AASIST:             SKIPPED"
            )

            print(
                "Speaker:            SKIPPED"
            )

            print(
                "Temporal:           RESET"
            )

            print(
                "Decision:           WAITING FOR SPEECH"
            )

            print("-" * 70)

            return

        # =====================================================
        # 1. AASIST ANTI-SPOOF ANALYSIS
        # =====================================================

        aasist_result = self.aasist.analyze(
            audio
        )

        margin = aasist_result["margin"]

        aasist_risk = (
            1.0 /
            (1.0 + math.exp(margin))
        ) * 100.0

        # =====================================================
        # 2. SPEAKER VERIFICATION
        # =====================================================

        speaker_result = self.speaker.analyze_audio(
            audio
        )

        similarity = speaker_result["similarity"]

        speaker_match = speaker_result["match"]

        # =====================================================
        # 3. TEMPORAL EVIDENCE
        # =====================================================

        temporal_result = self.temporal.add(
            aasist_risk
        )

        temporal_risk = temporal_result[
            "smoothed_risk"
        ]

        suspicious_windows = temporal_result[
            "suspicious_windows"
        ]

        persistent_suspicion = temporal_result[
            "persistent_suspicion"
        ]

        # =====================================================
        # 4. SPEAKER RISK
        # =====================================================

        if similarity >= 0.68:

            speaker_risk = 0.0

        else:

            speaker_risk = (
                (0.68 - similarity)
                / 0.68
            )

            speaker_risk = max(
                0.0,
                min(1.0, speaker_risk)
            )

        speaker_risk_percent = (
            speaker_risk * 100.0
        )

        # =====================================================
        # 5. PROTOTYPE LIVE FUSION
        # =====================================================

        # IMPORTANT:
        # This is a prototype risk score,
        # NOT a calibrated probability.

        final_risk = (
            0.55 * temporal_risk
            +
            0.25 * speaker_risk_percent
        )

        # If persistent synthetic evidence exists,
        # ensure the result reflects the repeated evidence.

        if (
            persistent_suspicion
            and speaker_match
            and temporal_risk >= 55
        ):

            final_risk = max(
                final_risk,
                75.0
            )

        # Strong spoof evidence + trusted speaker match
        # is particularly important for voice-cloning attacks.

        if (
            aasist_risk >= 55
            and speaker_match
            and speech_active
        ):

            final_risk = max(
                final_risk,
                70.0
            )

        final_risk = max(
            0.0,
            min(100.0, final_risk)
        )

        # =====================================================
        # 6. RISK LEVEL
        # =====================================================

        if final_risk <= 30:

            level = "LOW"

            action = (
                "Continue normally"
            )

        elif final_risk <= 60:

            level = "MEDIUM"

            action = (
                "Request additional verification"
            )

        elif final_risk <= 80:

            level = "HIGH"

            action = (
                "Pause sensitive action and verify caller"
            )

        else:

            level = "CRITICAL"

            action = (
                "Block sensitive action and escalate"
            )

        # =====================================================
        # OUTPUT
        # =====================================================

        print("\nAASIST ANTI-SPOOF")

        print(
            f"  Margin:             {margin:.4f}"
        )

        print(
            f"  Spoof risk:         {aasist_risk:.2f}/100"
        )

        print(
            f"  Temporal risk:      {temporal_risk:.2f}/100"
        )

        print(
            f"  Suspicious windows: "
            f"{suspicious_windows}/"
            f"{temporal_result['history_size']}"
        )

        print(
            f"  Persistent spoof:   "
            f"{'YES' if persistent_suspicion else 'NO'}"
        )

        print("\nSPEAKER VERIFICATION")

        print(
            f"  Similarity:         {similarity:.4f}"
        )

        print(
            f"  Speaker match:      "
            f"{'YES' if speaker_match else 'NO'}"
        )

        print(
            f"  Speaker risk:       "
            f"{speaker_risk_percent:.2f}/100"
        )

        print("\nFINAL VOXSHIELD DECISION")

        print(
            f"  Risk score:         {final_risk:.2f}/100"
        )

        print(
            f"  Risk level:         {level}"
        )

        print(
            f"  Recommended action: {action}"
        )

        print("-" * 70)

    # ---------------------------------------------------------
    # WORKER THREAD
    # ---------------------------------------------------------

    def worker(self):

        last_analysis = 0.0

        while self.running:

            try:

                audio = self.audio_queue.get(
                    timeout=0.2
                )

                self.add_audio(audio)

            except queue.Empty:

                pass

            now = time.time()

            if (
                now - last_analysis
                >= ANALYSIS_INTERVAL
            ):

                if np.any(self.audio_buffer):

                    self.analyze_window()

                last_analysis = now

    # ---------------------------------------------------------
    # START LIVE ANALYSIS
    # ---------------------------------------------------------

    def run(self):

        self.running = True

        worker_thread = threading.Thread(
            target=self.worker,
            daemon=True
        )

        worker_thread.start()

        print("\n" + "=" * 60)
        print("VOXSHIELD LIVE MICROPHONE TEST")
        print("=" * 60)

        print(
            "\nSpeak normally into your microphone."
        )

        print(
            "VoxShield will analyze approximately "
            "4-second rolling windows."
        )

        print(
            "\nPress Ctrl+C to stop.\n"
        )

        try:

            with sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=CHANNELS,
                dtype="float32",
                blocksize=1600,
                callback=self.audio_callback
            ):

                while True:

                    time.sleep(0.1)

        except KeyboardInterrupt:

            print(
                "\nStopping VoxShield Live..."
            )

        finally:

            self.running = False

            worker_thread.join(
                timeout=2
            )

            print(
                "\nVoxShield Live stopped."
            )


if __name__ == "__main__":

    app = LiveVoxShield()

    app.run()