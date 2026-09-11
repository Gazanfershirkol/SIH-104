from datasets import load_dataset, Audio

print("=" * 80)
print("VOXSHIELD - LOCAL AUDIO REPRESENTATION CHECK")
print("=" * 80)

dataset = load_dataset(
    "parquet",
    data_files="data/asvspoof2019_la/data/test-*.parquet",
    split="train",
)

dataset = dataset.cast_column(
    "audio",
    Audio(decode=False),
)

print("\nDataset loaded successfully")
print("Rows:", len(dataset))
print("Columns:", dataset.column_names)

row = dataset[0]

print("\nFirst row:")
print("Path :", row["path"])
print("Label:", row["label"])
print("Notes:", row["notes"])
print("Audio:", row["audio"])

print("\n" + "=" * 80)
print("AUDIO REPRESENTATION CHECK COMPLETE")
print("=" * 80)
