from datasets import load_dataset, Audio

ds = load_dataset(
    "SpeechAntiSpoofingBenchmarks/ASVspoof2019_LA",
    split="test",
    streaming=True,
)

ds = ds.cast_column("audio", Audio(decode=False))

for item in ds:
    if item["label"] == 1:
        audio_bytes = item["audio"]["bytes"]

        # ASVspoof LA recordings are typically several seconds,
        # but verify the actual decoded duration later.
        with open("audio/spoof/benchmark_spoof_long.flac", "wb") as f:
            f.write(audio_bytes)

        print("Saved:", item["path"])
        print("Label:", item["label"])
        print("Bytes:", len(audio_bytes))
        print("Saved to: audio/spoof/benchmark_spoof_long.flac")
        break
