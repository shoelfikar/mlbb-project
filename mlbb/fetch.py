"""Fetch the wikitext of S/A-Tier tournaments from Liquipedia's MediaWiki API into data/raw/."""

import csv
import json
import os
import re
import sys
import time
from datetime import date, timedelta
from pathlib import Path
from urllib.parse import quote

import requests

from mlbb.heroes import parse_aliases

API = "https://liquipedia.net/mobilelegends/api.php"
RAW = Path("data/raw")
PAGES = RAW / "pages"
INDEX = RAW / "index.csv"
HEROES = RAW / "heroes.json"
HERO_MODULE = "Module:HeroNames"
INDEX_FIELDS = ["page", "root", "tournament", "tier", "tier_type", "sdate", "edate"]

SINCE = "2025-01-01"
TIERS = {"1", "2"}
# Liquipedia API terms: at most 1 request per 2 seconds.
MIN_INTERVAL = 2.1
# Pages are often still corrected for a few days after a tournament ends.
SETTLE_DAYS = 14


class Api:
    def __init__(self, contact):
        self.session = requests.Session()
        self.session.headers["User-Agent"] = f"mlbb-draft-predictor/0.1 ({contact})"
        self.last = 0.0

    def get(self, **params):
        """One query, following `continue` to the end; yields each `query` block."""
        base = {"action": "query", "format": "json", "formatversion": 2, **params}
        cont = {}
        while True:
            time.sleep(max(0.0, self.last + MIN_INTERVAL - time.monotonic()))
            try:
                response = self.session.get(API, params={**base, **cont}, timeout=60)
            finally:
                self.last = time.monotonic()
            if response.status_code in (403, 429):
                sys.exit(f"Liquipedia menolak akses (HTTP {response.status_code}). Berhenti; jangan diulang terus.")
            response.raise_for_status()
            data = response.json()
            if "error" in data:
                raise RuntimeError(data["error"])
            yield data.get("query", {})
            if "continue" not in data:
                return
            cont = data["continue"]


def page_path(title):
    return PAGES / f"{quote(title, safe='')}.txt"


def read_page(title):
    path = page_path(title)
    return path.read_text(encoding="utf-8") if path.exists() else None


def fetch_pages(api, titles):
    titles = sorted(titles)
    for i in range(0, len(titles), 50):
        batch = titles[i : i + 50]
        for query in api.get(prop="revisions", rvprop="content", rvslots="main", titles="|".join(batch)):
            for page in query.get("pages", []):
                if page.get("missing"):
                    text = ""
                elif "revisions" in page:
                    text = page["revisions"][0]["slots"]["main"]["content"]
                else:
                    continue  # its content arrives in the next `continue` block
                page_path(page["title"]).write_text(text, encoding="utf-8")
        print(f"  {min(i + 50, len(titles))}/{len(titles)} halaman", flush=True)


def field(text, name):
    match = re.search(rf"\|\s*{name}\s*=([^|\n}}]*)", text)
    return match.group(1).strip() if match else ""


def iso_date(text, name):
    match = re.match(r"\d{4}-\d{2}-\d{2}", field(text, name))
    return match.group(0) if match else ""


def is_tournament(text):
    return re.search(r"\{\{\s*infobox league\b", text or "", re.I) is not None


def ancestors(title):
    parts = title.split("/")
    return ["/".join(parts[:n]) for n in range(len(parts) - 1, 0, -1)]


def is_final(edate):
    return bool(edate) and edate < (date.today() - timedelta(days=SETTLE_DAYS)).isoformat()


def tournaments_of(title):
    """Pages with a tournament infobox, nearest first: the page itself, then its parents."""
    return [t for t in [title, *ancestors(title)] if is_tournament(read_page(t))]


def inherited_date(roots, name):
    """Qualifier infoboxes often have no dates; use the dates of the parent tournament."""
    return next((d for d in (iso_date(read_page(t), name) for t in roots) if d), "")


def needs_fetch(title):
    if read_page(title) is None:
        return True
    roots = tournaments_of(title)
    return bool(roots) and not is_final(inherited_date(roots, "edate"))


def main():
    contact = os.environ.get("LIQUIPEDIA_CONTACT", "").strip()
    if not contact:
        sys.exit("Isi env LIQUIPEDIA_CONTACT dengan URL atau email kontakmu (diwajibkan Liquipedia).")
    PAGES.mkdir(parents=True, exist_ok=True)
    api = Api(contact)

    print("Alias dan atribut hero...", flush=True)
    fetch_pages(api, [HERO_MODULE])
    heroes = parse_aliases(read_page(HERO_MODULE))
    if not heroes:
        sys.exit(f"Tabel alias hero kosong; format {HERO_MODULE} mungkin berubah.")
    HEROES.write_text(json.dumps(heroes, ensure_ascii=False, indent=1), encoding="utf-8")
    fetch_pages(api, set(heroes.values()))

    print("Daftar halaman yang memuat draft...", flush=True)
    drafts = [
        page["title"]
        for query in api.get(list="embeddedin", eititle="Template:Map", einamespace=0, eilimit=500)
        for page in query["embeddedin"]
    ]

    print(f"{len(drafts)} halaman draft. Mengambil yang baru atau belum final...", flush=True)
    # All pages must exist before parents are resolved, so the result does not depend on the cache.
    pages = set(drafts) | {parent for title in drafts for parent in ancestors(title)}
    fetch_pages(api, [t for t in pages if needs_fetch(t)])

    rows = []
    for title in sorted(drafts):
        roots = tournaments_of(title)
        if not roots:
            continue
        text = read_page(roots[0])
        row = {
            "page": title,
            "root": roots[0],
            "tournament": field(text, "name") or roots[0],
            "tier": field(text, "liquipediatier"),
            "tier_type": field(text, "liquipediatiertype").lower(),
            "sdate": inherited_date(roots, "sdate"),
            "edate": inherited_date(roots, "edate"),
        }
        if row["tier"] in TIERS and row["edate"] >= SINCE and row["tier_type"] != "showmatch":
            rows.append(row)

    with INDEX.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, INDEX_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Selesai: {len(set(heroes.values()))} hero, {len(rows)} halaman, {len({r['root'] for r in rows})} turnamen.")


if __name__ == "__main__":
    main()
