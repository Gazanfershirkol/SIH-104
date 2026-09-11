from pathlib import Path

from TTS.api import TTS


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = PROJECT_ROOT / "models" / "xtts_v2"

REFERENCE_AUDIO = (
    PROJECT_ROOT
    / "audio"
    / "genuine_dev"
    / "genuine_dev_01.wav"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "audio"
    / "identity_clone_eval"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


SENTENCES = [
    "Please verify the caller before approving this financial transaction.",
    "The transaction requires additional authentication before it can be completed.",
    "This is a controlled voice security evaluation for the VoxShield detection system.",
    "Please contact the authorized person through a trusted channel before proceeding.",
    "This recording is generated only for authorized synthetic voice security testing.",
]


def main():

    print()
    print("=" * 70)
    print("VOXSHIELD — IDENTITY-PRESERVING CLONE GENERATION")
    print("=" * 70)

    if not MODEL_DIR.exists():
        raise FileNotFoundError(
            f"XTTS model not found:\n{MODEL_DIR}"
        )

    if not REFERENCE_AUDIO.exists():
        raise FileNotFoundError(
            f"Reference audio not found:\n{REFERENCE_AUDIO}"
        )

    print()
    print("Reference speaker:")
    print(REFERENCE_AUDIO)

    print()
    print("Loading XTTS-v2...")

    tts = TTS(
        model_path=str(MODEL_DIR),
        config_path=str(
            MODEL_DIR / "config.json"
        ),
    )

    tts = tts.to("cuda")

    print("XTTS-v2 loaded on CUDA.")

    print()
    print(f"Generating {len(SENTENCES)} identity-clone samples...")

    for index, sentence in enumerate(
        SENTENCES,
        start=1
    ):

        output_path = (
            OUTPUT_DIR
            / f"identity_clone_{index:02d}.wav"
        )

        print()
        print("-" * 70)
        print(f"Sample {index}/{len(SENTENCES)}")
        print(f"Text: {sentence}")
        print(f"Output: {output_path.name}")

        tts.tts_to_file(
            text=sentence,
            speaker_wav=str(
                REFERENCE_AUDIO
            ),
            language="en",
            file_path=str(
                output_path
            ),
        )

        print("Generated successfully.")

    print()
    print("=" * 70)
    print("IDENTITY-CLONE GENERATION COMPLETE")
    print("=" * 70)

    print()
    print("Generated files:")

    for path in sorted(
        OUTPUT_DIR.glob(
            "identity_clone_*.wav"
        )
    ):
        print(f"  {path.name}")

    print()
    print("IMPORTANT:")
    print(
        "These samples are for authorized security "
        "testing only."
    )


if __name__ == "__main__":
    main()