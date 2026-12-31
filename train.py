import argparse
import time
from pathlib import Path

import numpy as np
import torch

from russian_ai.config import ModelConfig, make_config
from russian_ai.model import RussianTransformer, count_parameters
from russian_ai.utils import atomic_torch_save, set_seed, verify_sha256


def get_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sample_batch(tokens, batch_size, seq_len, device):
    max_start = len(tokens) - seq_len - 1
    starts = np.random.randint(0, max_start + 1, size=batch_size)
    batch = np.stack([tokens[start:start + seq_len + 1] for start in starts])
    batch = torch.from_numpy(batch.astype(np.int64, copy=False))
    x = batch[:, :-1].to(device)
    y = batch[:, 1:].to(device)
    return x, y


def main():
    parser = argparse.ArgumentParser(description="Train RussianAI from randomly initialized weights.")
    parser.add_argument("--stage", choices=["pretrain", "dialogue"], required=True)
    parser.add_argument("--profile", choices=["tiny", "base"], default="base")
    parser.add_argument("--data", required=True, help="uint32 token stream produced by data/prepare_data.py")
    parser.add_argument("--tokenizer", default="artifacts/tokenizer.json")
    parser.add_argument("--out", default="checkpoints/pretrain")
    parser.add_argument("--steps", type=int, default=1000, help="Total optimizer updates for this stage.")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--amp", action="store_true", help="Enable mixed precision on CUDA.")
    parser.add_argument("--resume", default=None, help="Checkpoint file. Same-stage resumes optimizer; stage transition resets it.")
    args = parser.parse_args()

    if args.steps < 1 or args.batch_size < 1 or args.grad_accum < 1:
        raise SystemExit("steps, batch-size and grad-accum must be positive.")
    data_path = Path(args.data)
    if not data_path.exists():
        raise SystemExit(f"Token stream not found: {data_path}")
    tokenizer_path = Path(args.tokenizer)
    if not tokenizer_path.exists():
        raise SystemExit(f"Tokenizer not found: {tokenizer_path}")

    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    vocab_size = tokenizer.get_vocab_size()
    set_seed(args.seed)
    device = get_device(args.device)

    checkpoint = None
    if args.resume:
        verify_sha256(args.resume)
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        model_config = ModelConfig.from_dict(checkpoint["model_config"])
        if model_config.vocab_size != vocab_size:
            raise SystemExit(
                f"Checkpoint vocabulary ({model_config.vocab_size}) does not match tokenizer ({vocab_size})."
            )
    else:
        model_config = make_config(args.profile, vocab_size)

    seq_len = args.seq_len or min(256, model_config.block_size)
    if seq_len > model_config.block_size:
        raise SystemExit(f"seq-len cannot exceed model context {model_config.block_size}.")

    token_stream = np.memmap(data_path, dtype=np.uint32, mode="r")
    if len(token_stream) < seq_len + 2:
        raise SystemExit(
            f"Not enough tokens in {data_path}: {len(token_stream)} found, at least {seq_len + 2} required."
        )

    model = RussianTransformer(model_config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95)
    )
    scaler_enabled = bool(args.amp and device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=scaler_enabled)

    start_step = 0
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model"])
        if checkpoint.get("stage") == args.stage:
            if "optimizer" in checkpoint:
                optimizer.load_state_dict(checkpoint["optimizer"])
            if scaler_enabled and checkpoint.get("scaler"):
                scaler.load_state_dict(checkpoint["scaler"])
            start_step = int(checkpoint.get("step", 0))
        else:
            print(
                f"Stage transition {checkpoint.get('stage')} -> {args.stage}: "
                "loading model weights and resetting optimizer state."
            )

    model.train()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Stage: {args.stage}; profile: {args.profile}; device: {device}")
    print(f"Parameters: {count_parameters(model):,}; tokens available: {len(token_stream):,}")
    print(f"Sequence length: {seq_len}; batch: {args.batch_size}; grad accumulation: {args.grad_accum}")
    print(f"Starting update: {start_step}; target update: {args.steps}")
    started = time.perf_counter()

    for step in range(start_step + 1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        for _ in range(args.grad_accum):
            x, y = sample_batch(token_stream, args.batch_size, seq_len, device)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=scaler_enabled,
            ):
                _, loss = model(x, y)
                loss = loss / args.grad_accum
            scaler.scale(loss).backward()
            running_loss += float(loss.detach().item())

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        if step % args.log_every == 0 or step == 1:
            elapsed = time.perf_counter() - started
            print(f"step {step}/{args.steps} | loss {running_loss:.4f} | elapsed {elapsed / 60:.1f} min")

        if step % args.save_every == 0:
            payload = {
                "stage": args.stage,
                "step": step,
                "model_config": model_config.to_dict(),
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "seed": args.seed,
            }
            atomic_torch_save(payload, out_dir / "last.pt")
            print(f"Checkpoint saved: {out_dir / 'last.pt'}")

    payload = {
        "stage": args.stage,
        "step": args.steps,
        "model_config": model_config.to_dict(),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "seed": args.seed,
    }
    atomic_torch_save(payload, out_dir / "last.pt")
    print(f"Training stage finished. Final checkpoint: {out_dir / 'last.pt'}")
    print("A saved checkpoint is a continuation point, not proof of good language ability.")


if __name__ == "__main__":
    main()
