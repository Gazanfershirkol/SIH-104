import os
from pathlib import Path
from collections import defaultdict, Counter
import re

roots = {
    "NOISY": Path(os.environ.get("VEYLIX_KATHBATH_NOISY_DIR", "external/kathbath/noisy")),
    "CLEAN": Path(os.environ.get("VEYLIX_KATHBATH_CLEAN_DIR", "external/kathbath/clean")),
}

languages = {
    "bengali", "gujarati", "hindi", "kannada",
    "malayalam", "marathi", "odia", "punjabi",
    "sanskrit", "tamil", "telugu", "urdu"
}

all_data = {}

for dataset_name, root in roots.items():

    speaker_files = defaultdict(list)
    speaker_languages = defaultdict(set)
    language_counts = Counter()
    sex_counts = Counter()
    parse_failures = []

    for p in root.rglob("*.m4a"):

        match = re.fullmatch(r"([0-9]+)-([0-9]+)-([fm])", p.stem)

        if not match:
            parse_failures.append(p.name)
            continue

        recording_id = match.group(1)
        speaker_id = match.group(2)
        sex = match.group(3)

        found_language = None

        for parent in p.parents:
            name = parent.name.lower()
            if name in languages:
                found_language = name
                break

        speaker_files[speaker_id].append({
            "path": str(p),
            "recording_id": recording_id,
            "sex": sex,
            "language": found_language,
        })

        sex_counts[sex] += 1

        if found_language:
            speaker_languages[speaker_id].add(found_language)
            language_counts[found_language] += 1

    all_data[dataset_name] = {
        "speakers": speaker_files,
        "speaker_languages": speaker_languages,
    }

    print()
    print("=" * 80)
    print(dataset_name)
    print("=" * 80)

    print("Files parsed           :", sum(len(v) for v in speaker_files.values()))
    print("Unique speakers        :", len(speaker_files))
    print("Filename parse failures:", len(parse_failures))
    print("Sex labels             :", dict(sorted(sex_counts.items())))
    print("Languages              :", dict(sorted(language_counts.items())))

    multi_language = {
        speaker: sorted(langs)
        for speaker, langs in speaker_languages.items()
        if len(langs) > 1
    }

    print("Speakers in >1 language:", len(multi_language))

    print()
    print("Top 20 speakers:")

    for speaker, files in sorted(
        speaker_files.items(),
        key=lambda item: len(item[1]),
        reverse=True
    )[:20]:

        print(
            f"  speaker={speaker:<8} "
            f"files={len(files):<5} "
            f"languages={sorted(speaker_languages.get(speaker, []))}"
        )


print()
print("=" * 80)
print("CROSS-DATASET SPEAKER OVERLAP")
print("=" * 80)

noisy = set(all_data["NOISY"]["speakers"])
clean = set(all_data["CLEAN"]["speakers"])

overlap = noisy & clean

print("NOISY unique speakers :", len(noisy))
print("CLEAN unique speakers:", len(clean))
print("Shared speaker IDs   :", len(overlap))

if overlap:
    print()
    print("First 30 shared speaker IDs:")

    for speaker in sorted(overlap, key=int)[:30]:
        print(" ", speaker)
