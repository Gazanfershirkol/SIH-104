from datasets import load_dataset, Audio

ds = load_dataset(
    "SpeechAntiSpoofingBenchmarks/ASVspoof2019_LA",
    split="test",
    streaming=True,
)

ds = ds.cast_column("audio", Audio(decode=False))

for item in ds:
    if item["label"] == 0:
        with open("audio/genuine/benchmark_genuine.flac", "wb") as f:
            f.write(item["audio"]["bytes"])

        print("Saved:", item["path"])
        print("Label:", item["label"])
        print("Saved to: audio/genuine/benchmark_genuine.flac")
        break
