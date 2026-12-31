import argparse

import torch
from tokenizers import Tokenizer

from russian_ai.config import ModelConfig
from russian_ai.model import RussianTransformer
from russian_ai.utils import verify_sha256


SYSTEM_PROMPT = (
    "Ты русскоязычный ИИ-собеседник. Отвечай по-русски, ясно и по существу. "
    "Не выдумывай факты, когда не уверен, и прямо говори о неопределённости."
)


def load_model(checkpoint_path, device):
    verify_sha256(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = ModelConfig.from_dict(checkpoint["model_config"])
    model = RussianTransformer(config)
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()
    return model, checkpoint


def generate_text(model, tokenizer, messages, system_prompt=SYSTEM_PROMPT,
                  max_new_tokens=128, temperature=0.8, top_k=40, device="cpu"):
    if temperature <= 0:
        raise ValueError("temperature must be greater than zero")
    pieces = [f"<|system|>\n{system_prompt}\n<|end|>"]
    for message in messages:
        role = message["role"]
        if role not in ("user", "assistant"):
            continue
        pieces.append(f"<|{role}|>\n{message['content']}\n<|end|>")
    prompt = "\n".join(pieces) + "\n<|assistant|>\n"
    input_ids = tokenizer.encode(prompt).ids
    if not input_ids:
        raise ValueError("Prompt encoded to an empty token sequence.")

    context = torch.tensor([input_ids], dtype=torch.long, device=device)
    generated = []
    end_id = tokenizer.token_to_id("<|end|>")
    model.eval()
    with torch.no_grad():
        for _ in range(max_new_tokens):
            model_input = context[:, -model.config.block_size:]
            logits = model(model_input)[:, -1, :] / temperature
            if top_k and top_k > 0:
                k = min(top_k, logits.size(-1))
                cutoff = torch.topk(logits, k).values[:, [-1]]
                logits = logits.masked_fill(logits < cutoff, float("-inf"))
            probabilities = torch.softmax(logits, dim=-1)
            next_id = torch.multinomial(probabilities, num_samples=1)
            token_id = int(next_id.item())
            if end_id is not None and token_id == end_id:
                break
            generated.append(token_id)
            context = torch.cat((context, next_id), dim=1)

    return tokenizer.decode(generated, skip_special_tokens=True).strip()


def main():
    parser = argparse.ArgumentParser(description="Chat with the locally trained RussianAI checkpoint.")
    parser.add_argument("--checkpoint", default="checkpoints/dialogue/last.pt")
    parser.add_argument("--tokenizer", default="artifacts/tokenizer.json")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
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

    tokenizer = Tokenizer.from_file(args.tokenizer)
    model, checkpoint = load_model(args.checkpoint, device)
    print(f"RussianAI | stage={checkpoint.get('stage')} | step={checkpoint.get('step')} | device={device}")
    print("Это экспериментальная модель. Для выхода введи /exit.")
    history = []

    while True:
        try:
            user_text = input("\nТы: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nЗавершение.")
            break
        if not user_text:
            continue
        if user_text.lower() in ("/exit", "/quit"):
            break
        history.append({"role": "user", "content": user_text})
        reply = generate_text(
            model,
            tokenizer,
            history[-8:],
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            device=device,
        )
        print(f"RussianAI: {reply or '[модель не сгенерировала текст]'}")
        history.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    main()
