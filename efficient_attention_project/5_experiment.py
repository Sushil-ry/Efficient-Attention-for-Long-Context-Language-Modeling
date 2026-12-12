"""Run comparable full/local/hybrid attention experiments on WikiText-2."""
import argparse
import csv
import json
import platform
import random
from pathlib import Path

import numpy as np
import torch

import config
from attention import ATTENTION_TYPES
from data import load_corpus, build_dataloaders
from model import TransformerLM
from train import train_model, evaluate, benchmark_inference


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_allowed_pairs(attention_type, seq_len, local_window, global_stride):
    """Count permitted causal query-key pairs for the configured pattern."""
    if local_window < 1 or global_stride < 1:
        raise ValueError("local_window and global_stride must be positive")
    total = 0
    for query_pos in range(seq_len):
        start = max(0, query_pos - local_window + 1)
        local_keys = set(range(start, query_pos + 1))
        if attention_type == "full":
            total += query_pos + 1
        elif attention_type == "local":
            total += len(local_keys)
        elif attention_type == "hybrid":
            local_keys.update(range(0, start, global_stride))
            total += len(local_keys)
        else:
            raise ValueError(f"Unknown attention type: {attention_type}")
    return total


def count_padded_candidate_slots(attention_type, seq_len, local_window, global_stride):
    """Count slots in the shared-width gather tensor for sparse variants.

    Sparse rows are padded to the largest candidate-list length in the sequence.
    Full attention uses PyTorch SDPA and does not use this gather representation.
    """
    if attention_type == "full":
        return None
    max_keys = 0
    for query_pos in range(seq_len):
        start = max(0, query_pos - local_window + 1)
        keys = set(range(start, query_pos + 1))
        if attention_type == "hybrid":
            keys.update(range(0, start, global_stride))
        max_keys = max(max_keys, len(keys))
    return seq_len * max_keys


def hardware_description(device):
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    return platform.processor() or platform.machine() or "CPU"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--attention", nargs="+", choices=list(ATTENTION_TYPES),
        default=list(ATTENTION_TYPES),
    )
    parser.add_argument("--seq-lengths", nargs="+", type=int, default=config.SEQ_LENGTHS)
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--max-train-batches", type=int, default=config.MAX_TRAIN_BATCHES)
    parser.add_argument("--max-eval-batches", type=int, default=config.MAX_EVAL_BATCHES)
    parser.add_argument("--local-window", type=int, default=config.LOCAL_WINDOW)
    parser.add_argument("--global-stride", type=int, default=config.GLOBAL_STRIDE)
    parser.add_argument("--seeds", nargs="+", type=int, default=[config.SEED])
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or any(s < 2 for s in args.seq_lengths):
        parser.error("epochs/batch-size must be positive and sequence lengths at least 2")
    if args.local_window < 1 or args.global_stride < 1:
        parser.error("local-window and global-stride must be positive")
    if args.max_train_batches is not None and args.max_train_batches < 1:
        parser.error("max-train-batches must be positive when provided")
    if args.max_eval_batches is not None and args.max_eval_batches < 1:
        parser.error("max-eval-batches must be positive when provided")
    if not args.seeds:
        parser.error("provide at least one seed")

    device = config.get_device()
    print(f"Device: {device} ({hardware_description(device)})")
    print(f"PyTorch: {torch.__version__} | CUDA: {torch.version.cuda}")
    tokenizer, streams = load_corpus()
    print("Token counts:", {name: len(ids) for name, ids in streams.items()})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    comparison_path = args.output_dir / "comparison.csv"
    # Avoid leaving a previous run's complete table in place if this run is
    # interrupted before all requested combinations finish.
    if comparison_path.exists():
        comparison_path.unlink()
    rows = []

    for seq_len in args.seq_lengths:
        loaders = build_dataloaders(streams, seq_len, args.batch_size)
        for seed in args.seeds:
            for attention_type in args.attention:
                print(
                    f"\n=== {attention_type.upper()} | seq={seq_len} | seed={seed} ==="
                )
                # Reset before every run so variants start from comparable
                # initialization and training-data shuffle streams.
                set_seed(seed)
                model = TransformerLM(
                    vocab_size=len(tokenizer), seq_length=seq_len,
                    attention_type=attention_type, local_window=args.local_window,
                    global_stride=args.global_stride,
                ).to(device)
                history = train_model(
                    model, loaders["train"], loaders["validation"], device,
                    epochs=args.epochs, max_train_batches=args.max_train_batches,
                    max_eval_batches=args.max_eval_batches,
                )
                test = evaluate(model, loaders["test"], device, args.max_eval_batches)
                sample_inputs, _ = next(iter(loaders["test"]))
                timing = benchmark_inference(model, sample_inputs, device)
                train_tokens = sum(item["train_tokens"] for item in history)
                train_batches = sum(item["train_batches"] for item in history)
                train_seconds = sum(item["epoch_seconds"] for item in history)
                parameters = sum(p.numel() for p in model.parameters())
                result = {
                    "attention": attention_type,
                    "seq_length": seq_len,
                    "batch_size": args.batch_size,
                    "epochs": args.epochs,
                    "max_train_batches": args.max_train_batches,
                    "max_eval_batches": args.max_eval_batches,
                    "seed": seed,
                    "d_model": config.D_MODEL,
                    "num_heads": config.NUM_HEADS,
                    "num_layers": config.NUM_LAYERS,
                    "local_window": args.local_window,
                    "global_stride": args.global_stride,
                    "train_tokens": train_tokens,
                    "train_batches": train_batches,
                    "training_seconds": train_seconds,
                    "validation_tokens_per_epoch": history[-1]["validation_tokens"],
                    "validation_loss": history[-1]["validation_loss"],
                    "validation_perplexity": history[-1]["validation_perplexity"],
                    "test_loss": test["loss"],
                    "test_perplexity": test["perplexity"],
                    "test_tokens": test["tokens"],
                    "parameters": parameters,
                    "allowed_attention_pairs_per_sequence": count_allowed_pairs(
                        attention_type, seq_len, args.local_window, args.global_stride
                    ),
                    "dense_full_attention_pairs_per_sequence": seq_len * (seq_len + 1) // 2,
                    "padded_sparse_candidate_slots_per_sequence": count_padded_candidate_slots(
                        attention_type, seq_len, args.local_window, args.global_stride
                    ),
                    "sparse_padding_utilization": (
                        count_allowed_pairs(attention_type, seq_len, args.local_window, args.global_stride)
                        / count_padded_candidate_slots(attention_type, seq_len, args.local_window, args.global_stride)
                        if attention_type != "full" else None
                    ),
                    "device": str(device),
                    "hardware": hardware_description(device),
                    "pytorch_version": torch.__version__,
                    "cuda_version": torch.version.cuda or "not_available",
                    **timing,
                }
                rows.append(result)
                run_name = f"{attention_type}_seq{seq_len}_seed{seed}"
                torch.save(
                    {"model_state_dict": model.state_dict(), "config": result},
                    args.output_dir / f"{run_name}.pt",
                )
                with open(args.output_dir / f"{run_name}_history.json", "w", encoding="utf-8") as file:
                    json.dump(history, file, indent=2)
                print(
                    f"Test ppl {test['perplexity']:.2f} | "
                    f"train {train_seconds:.1f}s | "
                    f"inference {timing['inference_ms_per_batch']:.2f} ms/batch"
                )
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    if rows:
        csv_path = comparison_path
        with open(csv_path, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nSaved comparison table: {csv_path}")


if __name__ == "__main__":
    main()
