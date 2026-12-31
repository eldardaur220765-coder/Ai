import argparse
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


SPECIAL_TOKENS = [
    "[UNK]", "[PAD]", "<|bos|>", "<|end|>", "<|system|>", "<|user|>", "<|assistant|>",
]


def text_lines(paths):
    for path in paths:
        with path.open("r", encoding="utf-8", errors="replace") as stream:
            for line in stream:
                line = line.strip()
                if line:
                    yield line


def main():
    parser = argparse.ArgumentParser(description="Train a byte-level BPE tokenizer from local Russian text.")
    parser.add_argument("--input-dir", default="data/raw/pretrain")
    parser.add_argument("--dialogues", default="data/raw/dialogues.jsonl")
    parser.add_argument("--seed-dialogues", default="data/seed_dialogues.jsonl")
    parser.add_argument("--vocab-size", type=int, default=16000)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument("--output", default="artifacts/tokenizer.json")
    args = parser.parse_args()

    paths = sorted(Path(args.input_dir).rglob("*.txt"))
    for optional_path in (Path(args.dialogues), Path(args.seed_dialogues)):
        if optional_path.exists():
            paths.append(optional_path)
    if not paths:
        raise SystemExit("No text files found. Add licensed .txt files under data/raw/pretrain or download dialogues first.")

    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    tokenizer.train_from_iterator(text_lines(paths), trainer=trainer)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(output))
    print(f"Tokenizer saved: {output}")
    print(f"Vocabulary size: {tokenizer.get_vocab_size()}")
    print(f"Training files: {len(paths)}")


if __name__ == "__main__":
    main()
