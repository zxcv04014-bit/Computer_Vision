"""Collect Korean/Japanese street photos from Wikimedia Commons into data/candidates/.

Follows sub-categories and API continuation, keeps CC BY / CC0 / public-domain JPEGs,
skips old black-and-white photos, and writes data/candidates.json with attribution.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from pathlib import Path
import random
import re
import time
from urllib.parse import urlencode
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from PIL import Image, ImageOps, ImageStat

PROJECT = Path(__file__).resolve().parent.parent
DATA = PROJECT / "data"
API = "https://commons.wikimedia.org/w/api.php"
AGENT = "StreetClassificationCoursework/1.0 (university computer vision course project)"

# (country, city): seed categories. Daegu and Kyoto are kept for testing only.
CITIES = {
    ("korea", "seoul"): ["Streets in Seoul", "Street scenes in Seoul", "Alleys in Seoul", "Roads in Seoul",
                         "Streets in Jongno-gu", "Streets in Mapo-gu", "Streets in Jung-gu, Seoul"],
    ("korea", "busan"): ["Streets in Busan", "Roads in Busan", "Street scenes in Busan"],
    ("korea", "incheon"): ["Streets in Incheon", "Roads in Incheon"],
    ("korea", "daejeon"): ["Streets in Daejeon", "Roads in Daejeon"],
    ("korea", "gwangju"): ["Streets in Gwangju", "Roads in Gwangju"],
    ("korea", "suwon"): ["Streets in Suwon", "Roads in Suwon"],
    ("korea", "ulsan"): ["Streets in Ulsan", "Roads in Ulsan"],
    ("korea", "jeonju"): ["Streets in Jeonju", "Roads in Jeonju", "Jeonju Hanok Village"],
    ("korea", "gyeonggi"): ["Streets in Seongnam", "Streets in Goyang", "Streets in Yongin", "Roads in Seongnam",
                            "Roads in Goyang", "Roads in Yongin", "Streets in Bucheon", "Streets in Anyang"],
    ("korea", "daegu"): ["Streets in Daegu", "Roads in Daegu", "Street scenes in Daegu", "Dongseong-ro",
                         "Bukseongno", "Streets in Jung-gu, Daegu", "Daegu Jung-gu"],
    ("japan", "tokyo"): ["Streets in Tokyo", "Street scenes in Tokyo", "Alleys in Tokyo"],
    ("japan", "osaka"): ["Streets in Osaka", "Streets in Osaka (city)", "Street scenes in Osaka"],
    ("japan", "nagoya"): ["Streets in Nagoya", "Roads in Nagoya"],
    ("japan", "yokohama"): ["Streets in Yokohama", "Roads in Yokohama"],
    ("japan", "kobe"): ["Streets in Kobe", "Roads in Kobe"],
    ("japan", "fukuoka"): ["Streets in Fukuoka", "Streets in Fukuoka (city)", "Roads in Fukuoka"],
    ("japan", "sapporo"): ["Streets in Sapporo", "Roads in Sapporo"],
    ("japan", "hiroshima"): ["Streets in Hiroshima", "Roads in Hiroshima"],
    ("japan", "sendai"): ["Streets in Sendai", "Roads in Sendai"],
    ("japan", "kyoto"): ["Streets in Kyoto", "Streets in Kyoto (city)", "Street scenes in Kyoto"],
}
SKIP_CATEGORY = re.compile(
    r"map|sign|logo|plaque|interior|people|vehicle|bus(es)?\b|taxi|\bcars?\b|train|station|"
    r"construction|histor|old |\b1[89]\d\d|20th|demonstration|protest|festival|parade|"
    r"tunnel|bridge|expressway|highway|lights|tree|flower|food|shop interior|night views from",
    re.I,
)
SKIP_TITLE = re.compile(
    r"\b(map|plan|sign|signs|plaque|locator|aerial|diagram|logo|menu|interior|"
    r"1[89][0-8]\d|199\d)\b",
    re.I,
)


def get_json(params, tries=6):
    url = f"{API}?{urlencode({**params, 'format': 'json', 'formatversion': 2})}"
    for attempt in range(tries):
        time.sleep(3)  # stay well under Commons API rate limits
        try:
            with urlopen(Request(url, headers={"User-Agent": AGENT}), timeout=60) as response:
                return json.load(response)
        except (OSError, ValueError) as error:
            wait = 5 * (attempt + 1)
            if isinstance(error, HTTPError) and error.headers.get("Retry-After", "").isdigit():
                wait = max(wait, int(error.headers["Retry-After"]))
            print(f"  API retry in {wait}s: {error}", flush=True)
            time.sleep(wait)
    raise OSError(f"API failed: {url[:200]}")


def members(category, kind):
    params = {"action": "query", "list": "categorymembers", "cmtitle": f"Category:{category}",
              "cmtype": kind, "cmlimit": 500}
    while True:
        data = get_json(params)
        yield from data.get("query", {}).get("categorymembers", [])
        if "continue" not in data:
            return
        params.update(data["continue"])


def crawl(seeds, depth, limit):
    """Return page ids of files under the seed categories, breadth first."""
    seen_categories, files = set(), {}
    frontier = [(seed, 0) for seed in seeds]
    while frontier and len(files) < limit:
        category, level = frontier.pop(0)
        if category in seen_categories:
            continue
        seen_categories.add(category)
        for member in members(category, "file"):
            files.setdefault(member["pageid"], member["title"])
        if level < depth:
            for sub in members(category, "subcat"):
                name = sub["title"].removeprefix("Category:")
                if not SKIP_CATEGORY.search(name):
                    frontier.append((name, level + 1))
    return files


def image_info(page_ids):
    infos = {}
    ids = list(page_ids)
    for start in range(0, len(ids), 20):
        data = get_json({
            "action": "query", "pageids": "|".join(map(str, ids[start:start + 20])),
            "prop": "imageinfo", "iiprop": "url|mime|extmetadata|size", "iiurlwidth": 960,
            "iiextmetadatafilter": "Artist|LicenseShortName|LicenseUrl",
        })
        for page in data.get("query", {}).get("pages", []):
            if page.get("imageinfo"):
                infos[page["pageid"]] = (page["title"], page["imageinfo"][0])
    return infos


def usable(title, info):
    if info.get("mime") != "image/jpeg" or SKIP_TITLE.search(title):
        return None
    meta = info.get("extmetadata", {})
    license_name = meta.get("LicenseShortName", {}).get("value", "")
    if not (license_name.startswith("CC BY") or license_name in {"CC0", "Public domain"}):
        return None
    return license_name


def download(task):
    country, city, page_id, title, info, license_name = task
    path = DATA / "candidates" / country / city / f"{page_id}.jpg"
    if not path.exists():
        time.sleep(.5)
        url = info.get("thumburl") or info["url"]
        for attempt in range(3):
            try:
                with urlopen(Request(url, headers={"User-Agent": AGENT}), timeout=30) as response:
                    raw = response.read(25_000_000)
                break
            except OSError as error:
                if attempt == 2:
                    print(f"  skipped {title}: {error}", flush=True)
                    return None
                time.sleep(3 + 5 * attempt)
        try:
            with Image.open(BytesIO(raw)) as image:
                view = ImageOps.exif_transpose(image).convert("RGB")
        except (OSError, ValueError, Image.DecompressionBombError):
            return None
        if min(view.size) < 300 or max(view.size) / min(view.size) > 2.2:
            return None
        # Old monochrome photos: almost no colour saturation.
        if ImageStat.Stat(view.convert("HSV")).mean[1] < 25:
            return None
        view.thumbnail((640, 640))
        path.parent.mkdir(parents=True, exist_ok=True)
        view.save(path, quality=90)
    meta = info.get("extmetadata", {})
    return {"file": path.relative_to(DATA).as_posix(), "country": country, "city": city,
            "title": title, "source": info["descriptionurl"], "license": license_name,
            "license_url": meta.get("LicenseUrl", {}).get("value", ""),
            "artist_html": meta.get("Artist", {}).get("value", "")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-city", type=int, default=160, help="Max downloads per city")
    parser.add_argument("--depth", type=int, default=3, help="Sub-category depth")
    parser.add_argument("--only", nargs="*", help="Collect only these cities")
    args = parser.parse_args()

    manifest_path = DATA / "candidates.json"
    records = {r["file"]: r for r in json.loads(manifest_path.read_text("utf-8"))} \
        if manifest_path.exists() else {}
    for (country, city), seeds in CITIES.items():
        if args.only and city not in args.only:
            continue
        cap = args.per_city * (2 if city == "seoul" else 1)
        try:
            files = crawl(seeds, args.depth, limit=cap * 6)
            ids = list(files)
            random.Random(city).shuffle(ids)
            infos = image_info(ids[:cap * 3])
        except OSError as error:
            print(f"{country}/{city}: skipped ({error})", flush=True)
            continue
        tasks = []
        for page_id in ids:
            if page_id not in infos:
                continue
            title, info = infos[page_id]
            license_name = usable(title, info)
            if license_name:
                tasks.append((country, city, page_id, title, info, license_name))
        tasks = tasks[:cap]
        with ThreadPoolExecutor(max_workers=2) as pool:
            got = [r for r in pool.map(download, tasks) if r]
        for record in got:
            records[record["file"]] = record
        print(f"{country}/{city}: {len(files)} files found, {len(tasks)} usable, {len(got)} saved",
              flush=True)
        manifest_path.write_text(json.dumps(list(records.values()), ensure_ascii=False, indent=1),
                                 encoding="utf-8")
    print(f"Total candidates: {len(records)}")


if __name__ == "__main__":
    main()
