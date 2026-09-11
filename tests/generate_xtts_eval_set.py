from pathlib import Path

from TTS.api import TTS


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "xtts_v2"
)

SOURCE_VOICE = (
    PROJECT_ROOT
    / "audio"
    / "genuine_dev"
    / "genuine_dev_01.wav"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "audio"
    / "synthetic_eval"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


TEXTS = [
    "This is a controlled security evaluation of the VoxShield voice detection system.",
    "Please verify the caller before approving any sensitive financial transaction.",
    "The transaction requires additional authentication before it can be completed.",
    "This recording is being generated only for authorized voice security testing.",
    "VoxShield combines speaker verification with synthetic speech detection.",
]


def main():

    print("\n" + "=" * 70)
    print("VOXSHIELD — XTTS EVALUATION SET")
    print("=" * 70)

    print("\nLoading XTTS-v2...")

    tts = TTS(
        model_path=str(MODEL_PATH),
        config_path=str(
            MODEL_PATH / "config.json"
        )
    )

    tts = tts.to("cuda")

    print("XTTS loaded.")

    for index, text in enumerate(TEXTS, start=1):

        output_path = (
            OUTPUT_DIR
            / f"synthetic_eval_{index:02d}.wav"
        )

        print(
            f"\nGenerating sample {index}/"
            f"{len(TEXTS)}..."
        )

        print(
            f"Text: {text}"
        )

        tts.tts_to_file(
            text=text,
            speaker_wav=str(SOURCE_VOICE),
            language="en",
            file_path=str(output_path)
        )

        print(
            f"Saved: {output_path}"
        )

    print("\n" + "=" * 70)
    print("EVALUATION SET COMPLETE")
    print("=" * 70)

    print(
        f"\nGenerated {len(TEXTS)} synthetic samples."
    )

    print(
        f"Directory: {OUTPUT_DIR}"
    )


if __name__ == "__main__":
    main()