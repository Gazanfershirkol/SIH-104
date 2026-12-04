import csv
from collections import Counter
from statistics import mean, median
from pathlib import Path

p = Path(__file__).resolve().parents[1] / "audio" / "evaluation_v2" / "source_manifest.csv"

with open(p, encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

def stats(label):
    items = [x for x in rows if x["class"] == label]

    durations = [
        float(x["duration_s"])
        for x in items
        if x["duration_s"]
    ]

    print()
    print("=" * 70)
    print(label)
    print("=" * 70)

    print("Files           :", len(items))
    print("Extensions      :", dict(Counter(x["extension"] for x in items)))
    print("Sample rates    :", dict(Counter(x["sample_rate"] for x in items)))
    print("Channels        :", dict(Counter(x["channels"] for x in items)))
    print("Formats         :", dict(Counter(x["format"] for x in items)))
    print("Subtypes        :", dict(Counter(x["subtype"] for x in items)))

    if durations:
        window_s = 64600 / 16000

        print(f"Min duration    : {min(durations):.3f}s")
        print(f"Max duration    : {max(durations):.3f}s")
        print(f"Mean duration   : {mean(durations):.3f}s")
        print(f"Median duration : {median(durations):.3f}s")
        print(f"< 4.0375s       : {sum(d < window_s for d in durations)}")
        print(f">= 4.0375s      : {sum(d >= window_s for d in durations)}")

        print()
        print("Shortest 10:")
        for x in sorted(items, key=lambda z: float(z["duration_s"] or 0))[:10]:
            print(
                f"  {x['filename']:<35} "
                f"{x['duration_s']}s  {x['extension']}"
            )

stats("REAL")
stats("SYNTHETIC")

print()
print("=" * 70)
print("UNKNOWN")
print("=" * 70)

for x in rows:
    if x["class"] == "UNKNOWN":
        print(x)

print()
print("=" * 70)
print("MANIFEST TOTAL")
print("=" * 70)
print("Rows:", len(rows))
