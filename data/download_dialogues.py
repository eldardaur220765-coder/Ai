import argparse
import csv
import hashlib
import json
import re
import urllib.error
import urllib.request
from pathlib import Path

SOURCE_NAME = "Fmluder/Tiny-Russian-Dialogs"
SOURCE_URL = (
    "https://huggingface.co/datasets/Fmluder/Tiny-Russian-Dialogs/"
    "resolve/main/Tiny-Russian-Dialogs.csv"
)


def normalize(text):
    return re.sub(r"\s+", " ", str(text)).strip().casefold()


def mostly_russian(text):
    letters = [char for char in text if char.isalpha()]
    if not letters:
        return False
    cyrillic = sum("\u0400" <= char <= "\u04ff" for char in letters)
    return cyrillic / len(letters) >= 0.55


def download_csv(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    request = urllib.request.Request(
        SOURCE_URL,
        headers={"User-Agent": "RussianAI-dialogue-import/1.0"},
    )
    digest = hashlib.sha256()
    downloaded = 0

    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            with temporary.open("wb") as target:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    target.write(chunk)
                    digest.update(chunk)
                    downloaded += len(chunk)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        temporary.unlink(missing_ok=True)
        raise SystemExit(
            "Не удалось скачать CSV с Hugging Face. Проверь подключение и сертификаты Windows. "
            f"Источник: {SOURCE_URL}\nПричина: {exc}"
        ) from exc

    if downloaded < 100:
        temporary.unlink(missing_ok=True)
        raise SystemExit("Скачанный CSV слишком мал; файл источника может быть недоступен.")
    temporary.replace(path)
    checksum = digest.hexdigest()
    Path(str(path) + ".sha256").write_text(
        f"{checksum}  {path.name}\n", encoding="utf-8"
    )
    print(f"Downloaded {downloaded / (1024 * 1024):.1f} MiB")
    print(f"CSV SHA-256: {checksum}")
    return path


def main():
    parser = argparse.ArgumentParser(
        description="Download and filter a public synthetic Russian dialogue CSV."
    )
    parser.add_argument("--max-dialogues", type=int, default=50000)
    parser.add_argument("--min-dialogues", type=int, default=20000)
    parser.add_argument("--csv", default="data/downloads/Tiny-Russian-Dialogs.csv")
    parser.add_argument("--output", default="data/raw/dialogues.jsonl")
    args = parser.parse_args()

    if args.max_dialogues < 1 or args.min_dialogues < 1:
        raise SystemExit("--max-dialogues and --min-dialogues must be positive.")
    if args.min_dialogues > args.max_dialogues:
        raise SystemExit("--min-dialogues cannot exceed --max-dialogues.")

    csv_path = Path(args.csv)
    if not csv_path.exists():
        print(f"Downloading {SOURCE_NAME} directly as CSV (no Hugging Face datasets package)...")
        download_csv(csv_path)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    count = 0

    with csv_path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not reader.fieldnames or not {"q", "a"}.issubset(set(reader.fieldnames)):
            raise SystemExit(
                f"Unexpected CSV columns: {reader.fieldnames}. Expected columns q and a."
            )

        with output.open("w", encoding="utf-8") as target:
            for row in reader:
                question = str(row.get("q", "")).strip()
                answer = str(row.get("a", "")).strip()
                if len(question) < 2 or len(answer) < 2:
                    continue
                if not mostly_russian(question + " " + answer):
                    continue

                key = (normalize(question), normalize(answer))
                if key in seen:
                    continue
                seen.add(key)

                record = {
                    "source": SOURCE_NAME,
                    "source_url": SOURCE_URL,
                    "license": "CC0-1.0",
                    "synthetic": True,
                    "messages": [
                        {"role": "user", "content": question},
                        {"role": "assistant", "content": answer},
                    ],
                }
                target.write(json.dumps(record, ensure_ascii=False) + "\n")
                count += 1
                if count >= args.max_dialogues:
                    break

    if count < args.min_dialogues:
        raise SystemExit(
            f"Only {count} valid unique dialogues were prepared; "
            f"minimum requested is {args.min_dialogues}. "
            "Review the downloaded CSV and add another appropriately licensed source."
        )

    print(f"Saved {count:,} unique Russian dialogue pairs to {output}")
    print("The source is synthetic. Mix it with additional quality-checked conversation data.")
    print("Source license: CC0-1.0. Keep data/SOURCES.md with the training records.")


if __name__ == "__main__":
    main()
