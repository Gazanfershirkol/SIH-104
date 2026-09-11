from datasets import load_dataset

print("=" * 80)
print("VOXSHIELD - LOCAL ASVSPOOF DATASET CHECK")
print("=" * 80)

dataset = load_dataset(
    "parquet",
    data_files="data/asvspoof2019_la/data/test-*.parquet",
    split="train",
)

print("\nDataset loaded successfully")
print("Number of rows:", len(dataset))
print("Columns:", dataset.column_names)

print("\nFirst sample:")
print(dataset[0])

print("\n" + "=" * 80)
print("LOCAL DATASET CHECK COMPLETE")
print("=" * 80)
