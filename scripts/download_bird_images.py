#!/usr/bin/env python3
"""
Download one photo per species (from Wikipedia/Wikimedia Commons) into --out.
File name = class name used by the app (e.g. Rock_Dove.jpg, Tickells_Blue_Flycatcher.jpg).
Also writes credits.json (author + licence + source link for every photo; most are CC BY / CC BY-SA,
so show them in a "Photo credits" screen).

    python download_bird_images.py --species /path/to/repo/config/species_maharashtra.txt --out assets/birds
Re-running skips files that already exist (use --force to redo).  Needs: pip install requests
"""
import argparse
import html
import json
import re
import time
from pathlib import Path
from urllib.parse import quote, urlparse

import requests

UA = {"User-Agent": "PakshiApp/1.0 (student bird-image downloader; python-requests)"}
WP = "https://en.wikipedia.org/w/api.php"
CM = "https://commons.wikimedia.org/w/api.php"
BASE = dict(action="query", format="json", redirects=1, prop="pageimages|pageprops",
            piprop="name|thumbnail", pithumbsize=640, ppprop="disambiguation")


def slugify(name):
    return name.replace("'", "").strip().replace(" ", "_")


def load_entries(path):
    entries, seen = [], set()
    for line in Path(path).expanduser().read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        names = [n.strip() for n in line.split("|") if n.strip()]
        if names[0] not in seen:
            seen.add(names[0])
            entries.append(names)
    return entries


def get(url, **params):
    for attempt in range(4):
        try:
            r = requests.get(url, params=params or None, headers=UA, timeout=30)
            if r.status_code == 429:
                time.sleep(5 * (attempt + 1))
                continue
            r.raise_for_status()
            return r
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))


def pick(pages):
    for p in sorted(pages.values(), key=lambda p: p.get("index", 0)):
        if "disambiguation" in p.get("pageprops", {}):
            continue
        if p.get("thumbnail") and p.get("pageimage"):
            return p
    return None


def find_image(names):
    for n in names:  # 1) page with exactly that title (follows redirects)
        pages = get(WP, titles=n, **BASE).json().get("query", {}).get("pages", {})
        p = pick(pages)
        if p:
            return p
    for n in names:  # 2) search "<name> bird"
        pages = get(WP, generator="search", gsrsearch=n + " bird", gsrlimit=3, **BASE).json().get("query", {}).get("pages", {})
        p = pick(pages)
        if p:
            return p
    return None


def license_info(filename):
    d = get(CM, action="query", format="json", titles="File:" + filename, prop="imageinfo",
            iiprop="extmetadata", iiextmetadatafilter="Artist|LicenseShortName|LicenseUrl").json()
    for p in d.get("query", {}).get("pages", {}).values():
        md = (p.get("imageinfo") or [{}])[0].get("extmetadata", {})

        def clean(k):
            return html.unescape(re.sub(r"<[^>]+>", "", md.get(k, {}).get("value", ""))).strip()

        return {"author": clean("Artist"), "license": clean("LicenseShortName"), "license_url": clean("LicenseUrl")}
    return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--species", required=True, help="path to species_maharashtra.txt")
    ap.add_argument("--out", default="assets/birds")
    ap.add_argument("--dry", action="store_true", help="only print the file names")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    entries = load_entries(a.species)
    out = Path(a.out).expanduser()
    if a.dry:
        for names in entries:
            print(slugify(names[0]))
        print(f"{len(entries)} species")
        return
    out.mkdir(parents=True, exist_ok=True)
    cred_path = out / "credits.json"
    credits = json.loads(cred_path.read_text(encoding="utf-8")) if cred_path.exists() else {}
    missing = []
    for i, names in enumerate(entries, 1):
        slug = slugify(names[0])
        have = list(out.glob(slug + ".*"))
        if have and not a.force:
            print(f"[{i}/{len(entries)}] skip   {slug}")
            continue
        try:
            p = find_image(names)
            if not p:
                raise RuntimeError("no image found")
            url = p["thumbnail"]["source"]
            ext = Path(urlparse(url).path).suffix.lower()
            ext = ".jpg" if ext in ("", ".jpeg") else ext
            (out / (slug + ext)).write_bytes(get(url).content)
            info = license_info(p["pageimage"])
            info.update(file=slug + ext, source="https://commons.wikimedia.org/wiki/File:" + quote(p["pageimage"].replace(" ", "_")))
            credits[slug] = info
            print(f"[{i}/{len(entries)}] ok     {slug}  ({info.get('license', '?')})")
        except Exception as e:
            missing.append(slug)
            print(f"[{i}/{len(entries)}] FAILED {slug}: {e}")
        cred_path.write_text(json.dumps(credits, indent=1, ensure_ascii=False), encoding="utf-8")
        time.sleep(0.3)
    print(f"\nDone. {len(entries) - len(missing)}/{len(entries)} images in {out}")
    if missing:
        print("No image for:", ", ".join(missing), "\n(add these by hand as <name>.jpg)")


if __name__ == "__main__":
    main()
