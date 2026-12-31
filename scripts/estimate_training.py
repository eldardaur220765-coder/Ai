import argparse
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from russian_ai.config import make_config
from russian_ai.model import RussianTransformer, count_parameters


def choose_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main():
    parser = argparse.ArgumentParser(description="Short compute benchmark; does not train a persistent model.")
    parser.add_argument("--tokens", type=int, default=500_000_000)
    parser.add_argument("--profile", choices=["tiny", "base"], default="base")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--measure", type=int, default=3)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    if args.tokens < 1 or args.batch_size < 1 or args.seq_len < 8 or args.measure < 1:
        raise SystemExit("tokens, batch-size, seq-len and measure must be positive; seq-len must be at least 8.")

    device = choose_device(args.device)
    config = make_config(args.profile, vocab_size=16000)
    if args.seq_len > config.block_size:
        raise SystemExit(f"seq-len cannot exceed {config.block_size} for profile {args.profile}.")

    model = RussianTransformer(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    params = count_parameters(model)
    tokens_per_update = args.batch_size * args.seq_len

    def one_step():
        x = torch.randint(0, config.vocab_size, (args.batch_size, args.seq_len), device=device)
        y = torch.randint(0, config.vocab_size, (args.batch_size, args.seq_len), device=device)
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        loss.backward()
        optimizer.step()

    print(f"Device: {device}; profile: {args.profile}; parameters: {params:,}")
    print(f"Batch: {args.batch_size} x {args.seq_len} = {tokens_per_update:,} tokens/update")
    for _ in range(args.warmup):
        one_step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(args.measure):
        one_step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    seconds_per_update = (time.perf_counter() - start) / args.measure
    tokens_per_second = tokens_per_update / seconds_per_update
    estimated_seconds = args.tokens / tokens_per_second

    print(f"Measured throughput: {tokens_per_second:,.1f} tokens/s (synthetic in-memory batch)")
    print(f"Estimated compute time for {args.tokens:,} tokens: {estimated_seconds / 3600:.1f} hours")
    print("Это нижняя ориентировочная оценка: реальный корпус, чтение диска, сохранение checkpoint и простои увеличат время.")
    print("Тестовые шаги не сохраняются как обученная модель. Длительное обучение этим скриптом не запускается.")


if __name__ == "__main__":
    main()
