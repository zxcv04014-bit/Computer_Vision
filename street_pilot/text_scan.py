"""Find Korean/Japanese text in candidate photos with EasyOCR.

Text regions are detected once (CRAFT) and each region is read with a Korean+English
and a Japanese+English recognizer. Every region is stored in data/text_scan.json so the
rule in has_text() can be changed without running OCR again.

Rule: a photo has text if any region at least MIN_HEIGHT pixels tall (on the 640px
photo) is not confidently read as plain Latin letters/digits. Small or unreadable
regions count as text, because signs that OCR cannot read are usually Hangul or kana.
"""
import argparse
import json
from pathlib import Path
import re

DATA = Path(__file__).resolve().parent.parent / "data"
SCAN_PATH = DATA / "text_scan.json"
HANGUL = re.compile(r"[ᄀ-ᇿ㄰-㆏가-힯]")
JAPANESE = re.compile(r"[぀-ヿㇰ-ㇿ一-鿿ｦ-ﾟ]")
LATIN = re.compile(r"^[A-Za-z0-9 .,:;&'!?@#%+/()-]+$")
MIN_HEIGHT = 8


def region_is_cjk(region):
    """True unless both readers agree the region is plain Latin text."""
    ko_text, ko_conf, ja_text, ja_conf = region["ko"], region["ko_conf"], region["ja"], region["ja_conf"]
    if HANGUL.search(ko_text) and ko_conf >= .1 or JAPANESE.search(ja_text) and ja_conf >= .1:
        return True
    return not (LATIN.match(ko_text) and LATIN.match(ja_text) and max(ko_conf, ja_conf) >= .5)


def has_text(regions):
    return any(r["height"] >= MIN_HEIGHT and region_is_cjk(r) for r in regions)


def load_scan():
    return json.loads(SCAN_PATH.read_text("utf-8")) if SCAN_PATH.exists() else {}


def scan(readers, path):
    import numpy as np
    from PIL import Image

    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"))
        gray = np.asarray(image.convert("L"))
    korean, japanese = readers
    horizontal, free = korean.detect(rgb)
    horizontal, free = horizontal[0], free[0]
    if not horizontal and not free:
        return []
    ko = korean.recognize(gray, horizontal, free)
    ja = japanese.recognize(gray, horizontal, free)
    regions = []
    for (box, ko_text, ko_conf), (_, ja_text, ja_conf) in zip(ko, ja, strict=True):
        ys = [point[1] for point in box]
        regions.append({"ko": ko_text, "ko_conf": round(float(ko_conf), 3),
                        "ja": ja_text, "ja_conf": round(float(ja_conf), 3),
                        "height": int(max(ys) - min(ys))})
    return regions


def main():
    import easyocr
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    torch.set_num_threads(8)

    results = load_scan()
    readers = (easyocr.Reader(["ko", "en"], gpu=False, verbose=False),
               easyocr.Reader(["ja", "en"], gpu=False, verbose=False))
    records = json.loads((DATA / "candidates.json").read_text("utf-8"))
    todo = [r["file"] for r in records if r["file"] not in results][:args.limit]
    for index, file in enumerate(todo, 1):
        results[file] = scan(readers, DATA / file)
        if index % 25 == 0 or index == len(todo):
            SCAN_PATH.write_text(json.dumps(results, ensure_ascii=False), encoding="utf-8")
            clean = sum(not has_text(regions) for regions in results.values())
            print(f"{index}/{len(todo)} scanned · {clean}/{len(results)} without text", flush=True)


if __name__ == "__main__":
    main()
