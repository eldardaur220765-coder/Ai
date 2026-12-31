import argparse
import json
import re
from pathlib import Path

from datasets import load_dataset


def normalize(text):
    return re.sub(r"\s+", " ", str(text)).strip().casefold()


def mostly_russian(text):
    letters = [char for char in text if char.isalpha()]
    if not letters:
        return False
    cyrillic = sum("\u0400" <= char <= "\u04ff" for char in letters)
    return cyrillic / len(letters) >= 0.55


def main():
    parser = argparse.ArgumentParser(description="Download an openly licensed Russian dialogue dataset.")
    parser.add_argument("--max-dialogues", type=int, default=50000)
    parser.add_argument("--min-dialogues", type=int, default=20000)
    parser.add_argument("--output", default="data/raw/dialogues.jsonl")
    args = parser.parse_args()

    print("Loading Fmluder/Tiny-Russian-Dialogs (CC0-1.0; synthetic short-dialogue data)...")
    dataset = load_dataset("Fmluder/Tiny-Russian-Dialogs", split="train")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    count = 0

    with output.open("w", encoding="utf-8") as target:
        for row in dataset:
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
                "source": "Fmluder/Tiny-Russian-Dialogs",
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
            f"Only {count} valid unique dialogues were downloaded; minimum requested is {args.min_dialogues}. "
            "Review the dataset schema or add another permitted source."
        )
    print(f"Saved {count} unique Russian dialogue pairs to {output}")
    print("Note: this dataset is synthetic; it should be mixed with carefully licensed and quality-checked data.")


if __name__ == "__main__":
    main()
