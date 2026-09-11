from datasets import load_dataset, Audio
import soundfile as sf
import io

ds = load_dataset(
    "SpeechAntiSpoofingBenchmarks/ASVspoof2019_LA",
    split="test",
    streaming=True,
)

ds = ds.cast_column("audio", Audio(decode=False))

for item in ds:
    if item["label"] != 1:
        continue

    audio_bytes = item["audio"]["bytes"]

    try:
        audio, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
        duration = len(audio) / sr
    except Exception:
        continue

    print(
        f"Checking {item['path']} | "
        f"{duration:.2f}s | "
        f"{len(audio_bytes)} bytes"
    )

    if sr == 16000 and duration >= 4.1:
        with open("audio/spoof/benchmark_spoof_long.flac", "wb") as f:
            f.write(audio_bytes)

        print("\nFOUND SUITABLE SPOOF SAMPLE!")
        print("Path:", item["path"])
        print("Label:", item["label"])
        print("Sample rate:", sr)
        print("Duration:", f"{duration:.2f}s")
        print("Bytes:", len(audio_bytes))
        print("Saved to: audio/spoof/benchmark_spoof_long.flac")
        break
else:
    print("No suitable spoof sample found.")
