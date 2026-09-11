from pathlib import Path
import numpy as np
import torch
import onnxruntime as ort

# Project root is 3 levels up from backend/app/services/
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "aasist" / "aasist.onnx"


class AASISTDetector:
    """
    AASIST Anti-Spoofing Detector.
    Runs ONNX model on 16kHz mono audio window of 64,600 samples (~4.04s).
    """
    TARGET_SAMPLES = 64600
    TARGET_SR = 16000

    def __init__(self, model_path=DEFAULT_MODEL_PATH):
        self.model_path = str(model_path)

        # Preload DLLs for ONNX Runtime (CUDA / cuDNN bundled with PyTorch)
        ort.preload_dlls()

        self.session = ort.InferenceSession(
            self.model_path,
            providers=[
                "CUDAExecutionProvider",
                "CPUExecutionProvider",
            ],
        )

        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

        print("AASIST initialized")
        print("Model:", self.model_path)
        print("Providers:", self.session.get_providers())

    def prepare_audio(self, audio):
        audio = np.asarray(audio, dtype=np.float32)

        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)

        if len(audio) < self.TARGET_SAMPLES:
            audio = np.pad(
                audio,
                (0, self.TARGET_SAMPLES - len(audio)),
            )
        else:
            audio = audio[:self.TARGET_SAMPLES]

        return audio[np.newaxis, :].astype(np.float32)

    def analyze(self, audio):
        input_audio = self.prepare_audio(audio)

        logits = self.session.run(
            [self.output_name],
            {self.input_name: input_audio},
        )[0][0]

        spoof_logit = float(logits[0])
        bona_fide_logit = float(logits[1])

        # Margin: higher bona-fide logit relative to spoof logit = more bona fide.
        margin = bona_fide_logit - spoof_logit

        return {
            "spoof_logit": spoof_logit,
            "bona_fide_logit": bona_fide_logit,
            "margin": margin,
        }
