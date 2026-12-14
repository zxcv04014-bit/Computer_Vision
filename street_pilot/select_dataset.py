"""Build data/train and data/test from the reviewed online candidates.

Only the country matters: data/<train|test>/<korea|japan>/<photo>.jpg.
Near-duplicates and photos the visual review marked "not street" are dropped.

test/   drawn first: 100 random photos per country, text allowed. Never used for training.
train/  every remaining photo, text or not, the same count per country.
        --text-free keeps only photos without Korean/Japanese text (OCR + visual review);
        that was the training set of the model comparison (results/결과요약.md).

Writes data/sources.json (source, license and author of every photo).
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import shutil

from PIL import Image

from text_scan import DATA, has_text, load_scan

COUNTRIES = ("korea", "japan")
SPLITS = ("train", "test")


def dhash(path, size=8):
    with Image.open(path) as image:
        pixels = list(image.convert("L").resize((size + 1, size)).getdata())
    bits = 0
    for row in range(size):
        for col in range(size):
            bits = bits << 1 | (pixels[row * (size + 1) + col] > pixels[row * (size + 1) + col + 1])
    return bits


def without_duplicates(records, max_distance=6):
    kept, hashes = [], []
    for record in records:
        value = dhash(DATA / record["file"])
        if all(bin(value ^ other).count("1") > max_distance for other in hashes):
            kept.append(record)
            hashes.append(value)
    return kept


def spread(records, count, seed):
    """Take `count` records round-robin over cities so no city dominates."""
    by_city = defaultdict(list)
    for record in records:
        by_city[record["city"]].append(record)
    for rows in by_city.values():
        random.Random(seed).shuffle(rows)
    chosen, cities = [], sorted(by_city)
    while len(chosen) < count and any(by_city.values()):
        for city in cities:
            if by_city[city] and len(chosen) < count:
                chosen.append(by_city[city].pop())
    return chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-per-country", type=int, default=10_000,
                        help="Upper limit; both countries get the smaller country's count")
    parser.add_argument("--text-free", action="store_true",
                        help="Train only on photos without Korean/Japanese text")
    parser.add_argument("--test-per-country", type=int, default=100)
    parser.add_argument("--seed", type=int, default=425)
    args = parser.parse_args()

    scan = load_scan()
    # Visual review: "<id>  # text" = text OCR missed (kept, marked has_text);
    # "<id>  # <other reason>" = not a street scene (excluded).
    excluded, seen_text = set(), set()
    review = DATA / "review_exclude.txt"
    if review.exists():
        for line in review.read_text("utf-8").splitlines():
            stem, _, reason = (part.strip() for part in line.partition("#"))
            if stem:
                (seen_text if reason.startswith("text") else excluded).add(stem)
    records = [r for r in json.loads((DATA / "candidates.json").read_text("utf-8"))
               if r["file"] in scan and Path(r["file"]).stem not in excluded]
    records = without_duplicates(records)

    by_country = defaultdict(list)
    for record in records:
        record["has_text"] = has_text(scan[record["file"]]) or Path(record["file"]).stem in seen_text
        by_country[record["country"]].append(record)

    pools = defaultdict(list)
    for country, rows in by_country.items():
        random.Random(args.seed).shuffle(rows)
        test_ids = {r["file"] for r in rows[:args.test_per_country]}  # plain random share
        for record in rows:
            if record["file"] in test_ids:
                pools["test", country].append(record)
            elif not (args.text_free and record["has_text"]):
                pools["train", country].append(record)

    wanted = {"train": args.train_per_country, "test": args.test_per_country}
    chosen = []
    for split, count in wanted.items():
        count = min(count, *(len(pools[split, c]) for c in COUNTRIES))
        for country in COUNTRIES:
            picked = spread(pools[split, country], count, seed=args.seed)
            share = sum(r["has_text"] for r in picked) / max(len(picked), 1)
            print(f"{split}/{country}: {len(pools[split, country])} available, using {count}"
                  f" ({share:.0%} with text)")
            for record in picked:
                chosen.append({**record, "split": split,
                               "path": f"{split}/{country}/{Path(record['file']).name}"})

    for split in SPLITS:
        shutil.rmtree(DATA / split, ignore_errors=True)
    for record in chosen:
        target = DATA / record["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(DATA / record["file"], target)
    (DATA / "sources.json").write_text(json.dumps(chosen, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Wrote {len(chosen)} photos to data/train and data/test")


if __name__ == "__main__":
    main()
