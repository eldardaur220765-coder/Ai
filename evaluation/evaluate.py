import argparse
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer

from chat import generate_text, load_model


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
        "- Вопросы отделены от seed-набора, но точное отсутствие пересечений со всеми внешними корпусами требует отдельного аудита.",
        "",
    ]
    for index, (question, answer) in enumerate(answers, start=1):
        lines.extend([f"## {index}. {question}", "", answer or "[пустая генерация]", ""])
    output.write_text("\n".join(lines), encoding="utf-8")
    print(f"Raw answers saved to: {output}")


if __name__ == "__main__":
    main()
