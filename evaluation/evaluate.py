import argparse
import json
import re
import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from chat import generate_text, load_model


def normalize(text):
    return re.sub(r"\s+", " ", str(text)).strip().casefold()


def audit_exact_dialogue_overlap(questions):
    known_user_texts = set()
    for path in (Path("data/raw/dialogues.jsonl"), Path("data/seed_dialogues.jsonl")):
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as source:
            for line in source:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                for message in record.get("messages", []):
                    if message.get("role") == "user":
                        known_user_texts.add(normalize(message.get("content", "")))
                if record.get("q") or record.get("question"):
                    known_user_texts.add(normalize(record.get("q") or record.get("question")))
    return [question for question in questions if normalize(question) in known_user_texts]


def main():
    parser = argparse.ArgumentParser(description="Generate transparent answers to a fixed 30-question holdout set.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer", default="artifacts/tokenizer.json")
    parser.add_argument("--questions", default="evaluation/questions_ru.txt")
    parser.add_argument("--output", default="evaluation/results.md")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.8)
    args = parser.parse_args()

    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    questions_path = Path(args.questions)
    questions = [line.strip() for line in questions_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(questions) != 30:
        raise SystemExit(f"Expected exactly 30 holdout questions, found {len(questions)}.")
    exact_matches = audit_exact_dialogue_overlap(questions)

    tokenizer = Tokenizer.from_file(args.tokenizer)
    model, checkpoint = load_model(args.checkpoint, device)
    answers = []
    for index, question in enumerate(questions, start=1):
        answer = generate_text(
            model,
            tokenizer,
            [{"role": "user", "content": question}],
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=40,
            device=device,
        )
        answers.append((question, answer))
        print(f"{index:02d}/30 {question}\nRussianAI: {answer}\n")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# RussianAI — результаты контрольных вопросов",
        "",
        f"- Этап checkpoint: {checkpoint.get('stage')}",
        f"- Шаг checkpoint: {checkpoint.get('step')}",
        f"- Устройство: {device}",
        "- Это сырые генерации модели; ответы не исправлялись вручную.",
        f"- Точных совпадений формулировок с user-сообщениями в двух проверенных файлах: {len(exact_matches)} из 30.",
        "- Эта проверка не доказывает отсутствие смысловых пересечений или совпадений со всеми внешними корпусами.",
        "",
    ]
    if exact_matches:
        lines.extend(["## Совпавшие вопросы", ""])
        lines.extend([f"- {question}" for question in exact_matches])
        lines.append("")
    for index, (question, answer) in enumerate(answers, start=1):
        lines.extend([f"## {index}. {question}", "", answer or "[пустая генерация]", ""])
    output.write_text("\n".join(lines), encoding="utf-8")
    print(f"Raw answers saved to: {output}")


if __name__ == "__main__":
    main()
