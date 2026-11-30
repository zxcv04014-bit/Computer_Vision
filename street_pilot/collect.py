"""Collect Commons street photos for a city-held-out pilot."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from pathlib import Path
import re
import random
import subprocess
from urllib.parse import urlencode

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
AGENT = "StreetClassificationCoursePilot/1.0 (local university computer vision coursework)"
CITIES = {
    ("train", "korea", "seoul"): ["Streets in Seoul", "Streets in Gangnam-gu, Seoul"],
    ("train", "korea", "busan"): ["Streets in Busan", "Roads in Busan"],
    ("test", "korea", "daegu"): ["Street scenes in Daegu", "Streets in Daegu", "Roads in Daegu", "Bukseongno", "Dongseong-ro"],
    ("train", "japan", "tokyo"): ["Streets in Tokyo", "Street scenes in Tokyo"],
    ("train", "japan", "osaka"): ["Streets in Osaka", "Street scenes in Osaka", "Streets in Osaka (city)"],
    ("test", "japan", "kyoto"): ["Streets in Kyoto", "Street scenes in Kyoto", "Streets in Kyoto (city)"],
}
EXTRA_CITIES = {
    ("train", "korea", "incheon"): ["Streets in Incheon", "Roads in Incheon", "Chinatown, Incheon"],
    ("train", "korea", "daejeon"): ["Streets in Daejeon", "Roads in Daejeon", "Street scenes in Daejeon", "Eunhaeng-dong Cultural Street"],
    ("train", "korea", "jeonju"): ["Streets in Jeonju", "Roads in Jeonju", "Jeonju Hanok Village"],
    ("train", "japan", "nagoya"): ["Streets in Nagoya", "Roads in Nagoya"],
    ("train", "japan", "kobe"): ["Streets in Kobe", "Roads in Kobe"],
    ("train", "japan", "fukuoka"): ["Streets in Fukuoka", "Roads in Fukuoka"],
}
API = "https://commons.wikimedia.org/w/api.php"


def fetch(url, limit=24_000_000):
    result = subprocess.run(
        ["curl", "-fsSL", "--max-time", "15", "--max-filesize", str(limit), "-A", AGENT, url],
        capture_output=True,
    )
    if result.returncode:
        raise OSError(result.stderr.decode(errors="replace").strip())
    return result.stdout


def candidates(categories):
    results = {}
    for category in categories:
        query = urlencode({
            "action": "query", "generator": "categorymembers", "gcmtitle": f"Category:{category}",
            "gcmtype": "file", "gcmlimit": "75", "prop": "imageinfo",
            "iiprop": "url|mime|extmetadata", "iiurlwidth": 640,
            "iiextmetadatafilter": "Artist|LicenseShortName|LicenseUrl",
            "format": "json",
        })
        try:
            data = json.loads(fetch(f"{API}?{query}"))
        except OSError as error:
            print(f"Skipped category {category}: {error}", flush=True)
            continue
        for file in data.get("query", {}).get("pages", {}).values():
            if not file.get("imageinfo"):
                continue
            info = file["imageinfo"][0]
            if info["mime"] != "image/jpeg":
                continue
            title = file["title"]
            if re.search(r"\b(map|plan|sign|station entrance|plaque|locator|aerial|diagram|logo|193\d|194\d)\b", title, re.I):
                continue
            meta = info.get("extmetadata", {})
            license_name = meta.get("LicenseShortName", {}).get("value", "")
            if not (license_name.startswith("CC BY") or license_name in {"CC0", "Public domain"}):
                continue
            results[file["pageid"]] = (title, info, license_name)
        print(category, len(results), flush=True)
    return list(results.items())


def download(task):
    split, country, city, page_id, (title, info, license_name) = task
    path = ROOT / "candidates" / split / country / f"{city}_{page_id}.jpg"
    try:
        try:
            raw = fetch(info["thumburl"])
        except (OSError, KeyError):
            raw = fetch(info["url"])
        with Image.open(BytesIO(raw)) as image:
            view = ImageOps.exif_transpose(image).convert("RGB")
            if min(view.size) < 250 or max(view.size) / min(view.size) > 2.5:
                return None
            view.thumbnail((640, 640))
            path.parent.mkdir(parents=True, exist_ok=True)
            view.save(path, quality=89)
    except (OSError, ValueError) as error:
        print(f"Skipped {title}: {error}", flush=True)
        return None
    meta = info["extmetadata"]
    return {"file": str(path.relative_to(ROOT / "candidates")), "city": city, "title": title,
            "source": info["descriptionurl"], "license": license_name,
            "license_url": meta.get("LicenseUrl", {}).get("value", ""),
            "artist_html": meta.get("Artist", {}).get("value", "")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extra", action="store_true", help="Collect only the additional training cities")
    args = parser.parse_args()
    tasks = []
    cities = EXTRA_CITIES if args.extra else CITIES
    for (split, country, city), categories in cities.items():
        entries = candidates(categories)
        random.Random(city).shuffle(entries)
        tasks.extend((split, country, city, page_id, content) for page_id, content in entries[:18 if args.extra else 30])
    with ThreadPoolExecutor(max_workers=4) as pool:
        records = [record for record in pool.map(download, tasks) if record]
    manifest = "candidates_extra.json" if args.extra else "candidates.json"
    (ROOT / manifest).write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Downloaded {len(records)} images")


if __name__ == "__main__":
    main()
