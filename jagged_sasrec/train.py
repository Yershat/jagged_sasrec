"""Train and evaluate jagged SASRec.

Examples::

    python -m jagged_sasrec.train --dataset ml-1m --epochs 100
    python -m jagged_sasrec.train --dataset synthetic --epochs 5 --device cpu
    python -m jagged_sasrec.train --dataset csv --csv-path log.csv --max-tokens 65536
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .attention import AttentionBackend, effective_backend, self_check
from .data import (
    SequenceDataset,
    TokenBudgetBatchSampler,
    collate_jagged,
    load_csv,
    load_movielens_1m,
    load_movielens_20m,
    make_synthetic,
)
from .losses import LOSSES, next_item_loss
from .metrics import evaluate
from .model import SasRec, SasRecConfig


def pick_amp_dtype(amp: str, device: torch.device) -> torch.dtype | None:
    """``auto``: bf16 on Ampere+, fp16 on older GPUs (Kaggle T4 / P100), none on CPU."""
    if device.type != "cuda" or amp == "none":
        return None
    if amp == "auto":
        return torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    return {"bf16": torch.bfloat16, "fp16": torch.float16}[amp]


def max_len_arg(value: str) -> int | str:
    if value == "auto":
        return value
    try:
        return int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected an integer or 'auto', got {value!r}") from None


def resolve_max_seq_len(args, cfg_kwargs: dict, seqs, device, amp_dtype) -> int:
    """``args.max_seq_len`` as an int; for ``auto`` probe the device (see :mod:`jagged_sasrec.autolen`)."""
    if args.max_seq_len != "auto":
        return args.max_seq_len
    from .autolen import auto_max_seq_len

    history = [len(s) - args.holdout for s in seqs if len(s) > args.holdout]  # longest inputs (test split)
    print("choosing max_seq_len from the device budget:")
    length, _ = auto_max_seq_len(
        SasRecConfig(max_seq_len=1, **cfg_kwargs),
        history,
        args.batch_size if args.max_tokens <= 0 else max(1, args.max_tokens // max(history)),
        device,
        amp_dtype=amp_dtype,
        memory_fraction=args.memory_fraction,
        step_ms_budget=args.step_ms_budget,
        loss=args.loss if args.loss != "full_softmax" else "sampled_softmax",
        num_negatives=args.num_negatives,
    )
    covered = sum(n <= length for n in history) / len(history)
    print(f"max_seq_len = {length} (whole history for {covered:.1%} of users)")
    return length


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument_group("data")
    g.add_argument("--dataset", choices=("ml-1m", "ml-20m", "synthetic", "csv"), default="ml-1m")
    g.add_argument("--data-dir", default="data")
    g.add_argument("--csv-path")
    g.add_argument(
        "--ratings-path",
        help="existing ml-1m ratings.dat or ml-20m ratings.csv (e.g. under /kaggle/input), skips the download",
    )
    g.add_argument("--holdout", type=int, default=1, help="held-out items per user (1 = leave-one-out)")
    g.add_argument(
        "--max-seq-len",
        type=max_len_arg,
        default=200,
        help="int, or 'auto': the longest length whose worst-case training step fits the GPU budget below",
    )
    g.add_argument("--memory-fraction", type=float, default=0.8, help="--max-seq-len auto: share of GPU memory")
    g.add_argument("--step-ms-budget", type=float, default=None, help="--max-seq-len auto: max worst-case step ms")
    g.add_argument("--batch-size", type=int, default=128, help="sequences per batch (ignored with --max-tokens)")
    g.add_argument("--max-tokens", type=int, default=0, help="if > 0, pack training batches to this many tokens")
    g.add_argument("--num-workers", type=int, default=2)

    g = p.add_argument_group("model")
    g.add_argument("--d-model", type=int, default=64)
    g.add_argument("--num-heads", type=int, default=2)
    g.add_argument("--num-layers", type=int, default=2)
    g.add_argument("--ffn-mult", type=int, default=4)
    g.add_argument("--activation", choices=("gelu", "relu"), default="gelu")
    g.add_argument(
        "--arch", choices=("pre_ln", "sasrec"), default="pre_ln", help="sasrec = original SASRec / RePlay block"
    )
    g.add_argument("--dropout", type=float, default=0.2)
    g.add_argument("--attn-dropout", type=float, default=0.0)
    g.add_argument("--position-mode", choices=("right_aligned", "left_aligned"), default="right_aligned")
    g.add_argument("--attention-backend", choices=[b.value for b in AttentionBackend], default="auto")
    g.add_argument(
        "--similarity", choices=("dot", "cosine"), default=None, help="default: cosine for sampled_softmax, else dot"
    )

    g = p.add_argument_group("optimisation")
    g.add_argument("--loss", choices=LOSSES, default="sampled_softmax")
    g.add_argument("--num-negatives", type=int, default=256)
    g.add_argument("--temperature", type=float, default=None, help="default: 0.05 for cosine, 1.0 for dot")
    g.add_argument("--epochs", type=int, default=100)
    g.add_argument("--lr", type=float, default=1e-3)
    g.add_argument("--weight-decay", type=float, default=0.0)
    g.add_argument("--eval-every", type=int, default=5)
    g.add_argument("--patience", type=int, default=5, help="evals without val NDCG@10 improvement before stopping")
    g.add_argument("--exclude-history", action="store_true", help="mask already-seen items when ranking")

    g = p.add_argument_group("runtime")
    g.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    g.add_argument("--amp", choices=("auto", "bf16", "fp16", "none"), default="auto")
    g.add_argument("--compile", action="store_true", help="torch.compile the model")
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--out-dir", default="runs/latest")
    return p


def load_sequences(args: argparse.Namespace) -> tuple[list[list[int]], int]:
    if args.dataset == "ml-1m":
        return load_movielens_1m(args.data_dir, ratings_path=args.ratings_path)
    if args.dataset == "ml-20m":
        return load_movielens_20m(args.data_dir, ratings_path=args.ratings_path)
    if args.dataset == "csv":
        if not args.csv_path:
            raise SystemExit("--csv-path is required with --dataset csv")
        return load_csv(args.csv_path)
    return make_synthetic(seed=args.seed)


def main(argv: list[str] | None = None) -> dict:
    args = build_parser().parse_args(argv)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device(args.device)

    seqs, num_items = load_sequences(args)
    print(f"{args.dataset}: {len(seqs)} users, {num_items} items, {sum(map(len, seqs))} interactions")

    similarity = args.similarity or ("cosine" if args.loss == "sampled_softmax" else "dot")
    temperature = args.temperature if args.temperature is not None else (0.05 if similarity == "cosine" else 1.0)
    cfg_kwargs = dict(
        num_items=num_items,
        d_model=args.d_model,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        ffn_mult=args.ffn_mult,
        ffn_activation=args.activation,
        arch=args.arch,
        dropout=args.dropout,
        attn_dropout=args.attn_dropout,
        attention_backend=args.attention_backend,
        similarity=similarity,
        position_mode=args.position_mode,
    )
    amp_dtype = pick_amp_dtype(args.amp, device)
    if device.type == "cuda" and args.attention_backend == AttentionBackend.AUTO.value:
        print(f"attention self-check: {self_check(device, amp_dtype or torch.float32, args.dropout)}")
    max_seq_len = resolve_max_seq_len(args, cfg_kwargs, seqs, device, amp_dtype)
    cfg = SasRecConfig(max_seq_len=max_seq_len, **cfg_kwargs)

    train_ds = SequenceDataset(seqs, "train", max_seq_len, args.holdout)
    valid_ds = SequenceDataset(seqs, "valid", max_seq_len, args.holdout)
    test_ds = SequenceDataset(seqs, "test", max_seq_len, args.holdout)
    pin = device.type == "cuda"
    loader_kw = dict(collate_fn=collate_jagged, num_workers=args.num_workers, pin_memory=pin)
    if args.max_tokens > 0:
        sampler = TokenBudgetBatchSampler(train_ds.lengths(), args.max_tokens, seed=args.seed)
        train_dl = DataLoader(train_ds, batch_sampler=sampler, **loader_kw)
    else:
        sampler = None
        train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, **loader_kw)
    valid_dl = DataLoader(valid_ds, batch_size=512, **loader_kw)
    test_dl = DataLoader(test_ds, batch_size=512, **loader_kw)

    model = SasRec(cfg).to(device)
    print(f"model: jagged SASRec, attention backend: {effective_backend(cfg.attention_backend, device).value}")
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")
    step_model = torch.compile(model, dynamic=True) if args.compile else model
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.98))
    scaler = torch.amp.GradScaler(enabled=amp_dtype == torch.float16)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best, best_epoch, bad_evals = -1.0, 0, 0
    eval_kw = dict(device=device, exclude_history=args.exclude_history, autocast_dtype=amp_dtype)

    for epoch in range(1, args.epochs + 1):
        if sampler is not None:
            sampler.set_epoch(epoch)
        model.train()
        t0, tokens, total_loss, steps = time.perf_counter(), 0, 0.0, 0
        for batch in train_dl:
            batch = batch.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                h = step_model(batch.values, batch.offsets, batch.max_seqlen)
            loss = next_item_loss(
                model.score_space(h.float()),
                batch.values,
                batch.offsets,
                model.score_space(model.item_embeddings.float()),
                loss=args.loss,
                num_negatives=args.num_negatives,
                temperature=temperature,
            )
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total_loss += loss.item()
            tokens += batch.num_tokens
            steps += 1
        dt = time.perf_counter() - t0
        msg = f"epoch {epoch:3d}  loss {total_loss / max(steps, 1):.4f}  {tokens / dt:,.0f} tok/s"
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            val = evaluate(model, valid_dl, **eval_kw)
            msg += f"  val hr@10 {val['hr@10']:.4f}  ndcg@10 {val['ndcg@10']:.4f}"
            if val["ndcg@10"] > best:
                best, best_epoch, bad_evals = val["ndcg@10"], epoch, 0
                torch.save({"config": cfg.to_dict(), "state_dict": model.state_dict()}, out_dir / "best.pt")
            else:
                bad_evals += 1
        print(msg, flush=True)
        if bad_evals >= args.patience:
            print(f"early stopping (best epoch {best_epoch})")
            break

    if (out_dir / "best.pt").exists():
        model.load_state_dict(torch.load(out_dir / "best.pt", map_location=device)["state_dict"])
    test = evaluate(model, test_dl, **eval_kw)
    result = {
        "best_epoch": best_epoch,
        "best_val_ndcg@10": best,
        "test": test,
        "args": vars(args),
        "config": cfg.to_dict(),
    }
    print("test: " + "  ".join(f"{k} {v:.4f}" for k, v in test.items()))
    (out_dir / "results.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
