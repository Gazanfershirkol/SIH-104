from pathlib import Path

import numpy as np
import torch
import onnxruntime as ort


# Project root:
# Project root-relative helper
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Portable model path:
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "aasist" / "aasist.onnx"


class AASISTDetector:
    TARGET_SAMPLES = 64600
    TARGET_SR = 16000

    def __init__(self, model_path=DEFAULT_MODEL_PATH):
        self.model_path = str(model_path)

        # Import torch before ONNX Runtime so CUDA/cuDNN DLLs
        # bundled with PyTorch are available to ONNX Runtime.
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

        # Higher bona-fide logit = more likely bona fide.
        # This is NOT a calibrated probability.
        margin = bona_fide_logit - spoof_logit

        return {
            "spoof_logit": spoof_logit,
            "bona_fide_logit": bona_fide_logit,
            "margin": margin,
        }


if __name__ == "__main__":
    print("AASIST detector module loaded successfully.")

