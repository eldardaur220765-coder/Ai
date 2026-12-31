import argparse
import bz2
import os
import shutil
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import mwparserfromhell

DUMP_URL = (
    "https://dumps.wikimedia.org/ruwiki/latest/"
    "ruwiki-latest-pages-articles-multistream.xml.bz2"
)


def download_dump(archive_path, min_free_gib):
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    free_gib = shutil.disk_usage(archive_path.parent).free / (1024 ** 3)
    if free_gib < min_free_gib:
        raise SystemExit(
            f"Only {free_gib:.1f} GiB free; require at least {min_free_gib:.1f} GiB. "
            "Free disk space before downloading."
        )

    request = urllib.request.Request(
        DUMP_URL,
        headers={"User-Agent": "RussianAI-open-corpus-import/1.0"},
    )
    temporary = archive_path.with_suffix(archive_path.suffix + ".part")
    downloaded = 0
    with urllib.request.urlopen(request, timeout=60) as response:
        total = int(response.headers.get("Content-Length", "0") or "0")
        if total and free_gib * (1024 ** 3) < total + 5 * (1024 ** 3):
            raise SystemExit("Not enough free disk for the dump plus extracted text.")
        with temporary.open("wb") as target:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                target.write(chunk)
                downloaded += len(chunk)
                if downloaded % (100 * 1024 * 1024) < 1024 * 1024:
                    print(f"Downloaded {downloaded / (1024 ** 3):.2f} GiB", flush=True)
    os.replace(temporary, archive_path)
    print(f"Dump downloaded: {archive_path} ({downloaded / (1024 ** 3):.2f} GiB)")


def extract_articles(archive_path, output_path, max_pages=None):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with bz2.open(archive_path, "rb") as source, output_path.open("w", encoding="utf-8") as target:
        for _, page in ET.iterparse(source, events=("end",)):
            if not page.tag.endswith("}page"):
                continue
            namespace = page.findtext("./{*}ns", default="")
            revision = page.find("./{*}revision")
            text_node = revision.find("./{*}text") if revision is not None else None
            raw_text = text_node.text if text_node is not None and text_node.text else ""
            if namespace == "0" and raw_text.strip():
                try:
                    plain_text = mwparserfromhell.parse(raw_text).strip_code()
                except Exception:
                    plain_text = raw_text
                plain_text = " ".join(plain_text.split())
                if len(plain_text) >= 200:
                    target.write(plain_text + "\n")
                    count += 1
                    if count % 10000 == 0:
                        print(f"Extracted {count:,} articles", flush=True)
                    if max_pages and count >= max_pages:
                        page.clear()
                        break
            page.clear()
    print(f"Extracted {count:,} articles to {output_path}")
    return count


def main():
    parser = argparse.ArgumentParser(
        description="Download and extract the Russian Wikipedia articles dump. This can require many GiB."
    )
    parser.add_argument("--archive", default="data/downloads/ruwiki-latest-pages-articles-multistream.xml.bz2")
    parser.add_argument("--output", default="data/raw/pretrain/wikipedia/ruwiki.txt")
    parser.add_argument("--confirm-download", action="store_true")
    parser.add_argument("--min-free-gib", type=float, default=25.0)
    parser.add_argument("--max-pages", type=int, default=None)
    args = parser.parse_args()

    archive = Path(args.archive)
    if not archive.exists():
        if not args.confirm_download:
            raise SystemExit(
                "No local dump found. This download is large; inspect disk space and rerun with --confirm-download."
            )
        download_dump(archive, args.min_free_gib)
    extract_articles(archive, Path(args.output), args.max_pages)
    source_note = Path(args.output).with_name("SOURCE.txt")
    source_note.write_text(
        "Source: Russian Wikipedia, official Wikimedia XML dump\n"
        f"Dump URL: {DUMP_URL}\n"
        "License: CC BY-SA 4.0 and GFDL; preserve attribution and comply with the applicable license terms.\n"
        "Access date: record the date on which this dump was downloaded.\n"
        "The extracted text is a processed derivative; keep this notice with the corpus.\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
