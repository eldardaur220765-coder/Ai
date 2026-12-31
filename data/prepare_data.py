import argparse
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

ROLE_TOKENS = {
    "system": "<|system|>",
    "user": "<|user|>",
    "assistant": "<|assistant|>",
}


def append_ids(stream, ids):
    if ids:
        np.asarray(ids, dtype=np.uint32).tofile(stream)


def prepare_pretraining(tokenizer, source_dir, output_path, eos_id):
    files = sorted(Path(source_dir).rglob("*.txt"))
    if not files:
        raise SystemExit(f"No .txt corpus files found under {source_dir}")
    total = 0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as target:
        for path in files:
            with path.open("r", encoding="utf-8", errors="replace") as source:
                for line in source:
                    line = line.strip()
                    if not line:
                        continue
                    ids = tokenizer.encode(line).ids
                    if ids:
                        append_ids(target, ids + [eos_id])
                        total += len(ids) + 1
    return total, len(files)


def iter_dialogue_text(path):
    if not path or not Path(path).exists():
        return
    with Path(path).open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path}:{line_number}: {exc}") from exc
            messages = record.get("messages")
            if not isinstance(messages, list):
                question = record.get("q") or record.get("question")
                answer = record.get("a") or record.get("answer")
                if question and answer:
                    messages = [
                        {"role": "user", "content": question},
                        {"role": "assistant", "content": answer},
                    ]
            if not messages:
                continue
            chunks = []
            for message in messages:
                role = str(message.get("role", "user")).lower()
                content = str(message.get("content", "")).strip()
                if role not in ROLE_TOKENS or not content:
                    continue
                chunks.append(f"{ROLE_TOKENS[role]}\n{content}\n<|end|>")
            if chunks:
                yield "\n".join(chunks)


def prepare_dialogues(tokenizer, input_paths, output_path, eos_id):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    records = 0
    with output_path.open("wb") as target:
        for input_path in input_paths:
            for conversation in iter_dialogue_text(input_path):
                ids = tokenizer.encode(conversation).ids
                if ids:
                    append_ids(target, ids + [eos_id])
                    total += len(ids) + 1
                    records += 1
    return total, records


def main():
    parser = argparse.ArgumentParser(description="Convert licensed source text and dialogs to uint32 token streams.")
    parser.add_argument("--tokenizer", default="artifacts/tokenizer.json")
    parser.add_argument("--pretrain-dir", default="data/raw/pretrain")
    parser.add_argument("--dialogues", default="data/raw/dialogues.jsonl")
    parser.add_argument("--seed-dialogues", default="data/seed_dialogues.jsonl")
    parser.add_argument("--output-dir", default="data/processed")
    args = parser.parse_args()

    tokenizer_path = Path(args.tokenizer)
    if not tokenizer_path.exists():
        raise SystemExit(f"Tokenizer not found: {tokenizer_path}")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    eos_id = tokenizer.token_to_id("<|end|>")
    if eos_id is None:
        raise SystemExit("Tokenizer is missing the <|end|> special token.")

    output_dir = Path(args.output_dir)
    pretrain_tokens, pretrain_files = prepare_pretraining(
        tokenizer, args.pretrain_dir, output_dir / "pretrain.bin", eos_id
    )
    dialogue_paths = [Path(args.dialogues), Path(args.seed_dialogues)]
    dialogue_tokens, dialogue_count = prepare_dialogues(
        tokenizer, dialogue_paths, output_dir / "dialogues.bin", eos_id
    )
    manifest = {
        "tokenizer": str(tokenizer_path),
        "vocab_size": tokenizer.get_vocab_size(),
        "pretrain_tokens": pretrain_tokens,
        "pretrain_files": pretrain_files,
        "dialogues": dialogue_count,
        "dialogue_tokens": dialogue_tokens,
        "dtype": "uint32",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    if pretrain_tokens == 0:
        print("WARNING: pretrain.bin is empty. Stage 1 cannot begin until a text corpus is added.")


if __name__ == "__main__":
    main()
