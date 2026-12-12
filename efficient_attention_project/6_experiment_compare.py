
"""Compare original gather-based attention with FlexAttention."""

import argparse
import csv
import json
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch

import config

from attention import ATTENTION_TYPES
from model import TransformerLM

from model_flex import FlexTransformerLM

from data import load_corpus, build_dataloaders

from train import (
    train_model,
    evaluate,
    benchmark_inference,
)


# --------------------------------------------------
# Reproducibility
# --------------------------------------------------

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# --------------------------------------------------
# Attention pair counting
# --------------------------------------------------

def count_allowed_pairs(
    attention_type,
    seq_len,
    local_window,
    global_stride,
):

    base_type = attention_type.replace("_flex", "")

    total = 0

    for query_pos in range(seq_len):

        start = max(0, query_pos - local_window + 1)

        local_keys = set(
            range(start, query_pos + 1)
        )

        if base_type == "full":

            total += query_pos + 1

        elif base_type == "local":

            total += len(local_keys)

        elif base_type == "hybrid":

            local_keys.update(
                range(0, start, global_stride)
            )

            total += len(local_keys)

        else:
            raise ValueError(
                f"Unknown attention type: {attention_type}"
            )

    return total


def count_padded_candidate_slots(
    attention_type,
    seq_len,
    local_window,
    global_stride,
):

    base_type = attention_type.replace("_flex", "")

    if base_type == "full":
        return None

    max_keys = 0

    for query_pos in range(seq_len):

        start = max(
            0,
            query_pos - local_window + 1,
        )

        keys = set(
            range(start, query_pos + 1)
        )

        if base_type == "hybrid":

            keys.update(
                range(0, start, global_stride)
            )

        max_keys = max(max_keys, len(keys))

    return seq_len * max_keys


# --------------------------------------------------
# Hardware information
# --------------------------------------------------

def hardware_description(device):

    if device.type == "cuda":
        return torch.cuda.get_device_name(device)

    return platform.processor() or platform.machine() or "CPU"


# --------------------------------------------------
# Model creation
# --------------------------------------------------

def create_model(
    attention_type,
    vocab_size,
    seq_len,
    local_window,
    global_stride,
):

    if attention_type in ATTENTION_TYPES:

        model = TransformerLM(
            vocab_size=vocab_size,
            seq_length=seq_len,
            attention_type=attention_type,
            local_window=local_window,
            global_stride=global_stride,
        )

    elif attention_type in (
        "local_flex",
        "hybrid_flex",
    ):

        model = FlexTransformerLM(
            vocab_size=vocab_size,
            seq_length=seq_len,
            attention_type=attention_type,
            local_window=local_window,
            global_stride=global_stride,
        )

    else:

        raise ValueError(
            f"Unknown attention type: {attention_type}"
        )

    return model


# --------------------------------------------------
# Warm-up
# --------------------------------------------------

def warmup_model(model, train_loader, device):

    model.train()

    sample_inputs, _ = next(iter(train_loader))

    sample_inputs = sample_inputs.to(device)

    if device.type == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()

    logits = model(sample_inputs)

    # Run a backward pass to warm up both forward
    # and backward kernels.
    loss = logits.float().mean()

    loss.backward()

    if device.type == "cuda":
        torch.cuda.synchronize()

    warmup_seconds = time.perf_counter() - start

    model.zero_grad(set_to_none=True)

    if device.type == "cuda":
        torch.cuda.empty_cache()

    return warmup_seconds


# --------------------------------------------------
# Save results
# --------------------------------------------------

def save_csv(rows, path):

    if not rows:
        return

    fieldnames = list(
        dict.fromkeys(
            key
            for row in rows
            for key in row.keys()
        )
    )

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(rows)


# --------------------------------------------------
# Main experiment
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--mode",
        choices=["smoke", "full"],
        default="smoke",
    )

    parser.add_argument(
        "--seq-lengths",
        nargs="+",
        type=int,
        default=config.SEQ_LENGTHS,
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=config.EPOCHS,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=config.BATCH_SIZE,
    )

    parser.add_argument(
        "--max-train-batches",
        type=int,
        default=config.MAX_TRAIN_BATCHES,
    )

    parser.add_argument(
        "--max-eval-batches",
        type=int,
        default=config.MAX_EVAL_BATCHES,
    )

    parser.add_argument(
        "--local-window",
        type=int,
        default=config.LOCAL_WINDOW,
    )

    parser.add_argument(
        "--global-stride",
        type=int,
        default=config.GLOBAL_STRIDE,
    )

    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[42, 123, 2026],
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
    )

    args = parser.parse_args()

    # Smoke test settings.
    if args.mode == "smoke":

        args.seq_lengths = [128]
        args.epochs = 1
        args.max_train_batches = 2
        args.max_eval_batches = 2
        args.seeds = [42]

    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs and batch size must be positive")

    if any(s < 2 for s in args.seq_lengths):
        parser.error("Sequence lengths must be at least 2")

    if args.local_window < 1 or args.global_stride < 1:
        parser.error("local-window and global-stride must be positive")

    if args.max_train_batches is not None and args.max_train_batches < 1:
        parser.error("max-train-batches must be positive")

    if args.max_eval_batches is not None and args.max_eval_batches < 1:
        parser.error("max-eval-batches must be positive")

    if not args.seeds:
        parser.error("Provide at least one seed")

    # All five configurations.
    attention_types = [
        "full",
        "local",
        "hybrid",
        "local_flex",
        "hybrid_flex",
    ]

    device = config.get_device()

    # FlexAttention is being tested on CUDA.
    if device.type != "cuda":

        raise RuntimeError(
            "This comparison requires CUDA because "
            "the new FlexAttention implementation is "
            "being tested on your NVIDIA GPU."
        )

    print("=" * 65)
    print("OLD vs NEW ATTENTION COMPARISON")
    print("=" * 65)

    print("Mode:", args.mode)
    print("Device:", device)
    print("Hardware:", hardware_description(device))
    print("PyTorch:", torch.__version__)
    print("CUDA:", torch.version.cuda)
    print("Sequence lengths:", args.seq_lengths)
    print("Seeds:", args.seeds)
    print("Epochs:", args.epochs)
    print("Batch size:", args.batch_size)

    # Output directory.
    if args.output_dir is None:

        args.output_dir = (
            Path("results")
            / f"compare_{args.mode}"
        )

    old_dir = (
        args.output_dir
        / "old_implementation"
    )

    new_dir = (
        args.output_dir
        / "new_implementation"
    )

    old_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    new_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    comparison_path = (
        args.output_dir
        / "comparison.csv"
    )

    if comparison_path.exists():
        comparison_path.unlink()

    # Load dataset only once.
    tokenizer, streams = load_corpus()

    print(
        "\nToken counts:",
        {
            name: len(ids)
            for name, ids in streams.items()
        },
    )

    rows = []

    # --------------------------------------------------
    # Experiment loop
    # --------------------------------------------------

    for seq_len in args.seq_lengths:

        loaders = build_dataloaders(
            streams,
            seq_len,
            args.batch_size,
        )

        for seed in args.seeds:

            for attention_type in attention_types:

                print("\n" + "=" * 65)

                print(
                    f"{attention_type.upper()} | "
                    f"SEQ={seq_len} | SEED={seed}"
                )

                print("=" * 65)

                # Same seed for comparable initialization.
                set_seed(seed)

                model = create_model(
                    attention_type=attention_type,
                    vocab_size=len(tokenizer),
                    seq_len=seq_len,
                    local_window=args.local_window,
                    global_stride=args.global_stride,
                ).to(device)

                # Warm up before measuring training.
                warmup_seconds = warmup_model(
                    model,
                    loaders["train"],
                    device,
                )

                print(
                    f"Warm-up time: {warmup_seconds:.2f} seconds"
                )

                # Training.
                history = train_model(
                    model,
                    loaders["train"],
                    loaders["validation"],
                    device,
                    epochs=args.epochs,
                    max_train_batches=args.max_train_batches,
                    max_eval_batches=args.max_eval_batches,
                )

                # Test evaluation.
                test = evaluate(
                    model,
                    loaders["test"],
                    device,
                    args.max_eval_batches,
                )

                # Inference benchmark.
                sample_inputs, _ = next(
                    iter(loaders["test"])
                )

                timing = benchmark_inference(
                    model,
                    sample_inputs,
                    device,
                )

                # Aggregate training information.
                train_tokens = sum(
                    item["train_tokens"]
                    for item in history
                )

                train_batches = sum(
                    item["train_batches"]
                    for item in history
                )

                train_seconds = sum(
                    item["epoch_seconds"]
                    for item in history
                )

                parameters = sum(
                    p.numel()
                    for p in model.parameters()
                )

                allowed_pairs = count_allowed_pairs(
                    attention_type,
                    seq_len,
                    args.local_window,
                    args.global_stride,
                )

                padded_slots = count_padded_candidate_slots(
                    attention_type,
                    seq_len,
                    args.local_window,
                    args.global_stride,
                )

                dense_pairs = (
                    seq_len * (seq_len + 1) // 2
                )

                result = {

                    "attention": attention_type,

                    "implementation": (
                        "new_flex"
                        if attention_type.endswith("_flex")
                        else "old_gather_or_sdpa"
                    ),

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

                    "warmup_seconds": warmup_seconds,
                    "training_seconds": train_seconds,

                    "validation_tokens_per_epoch": (
                        history[-1]["validation_tokens"]
                    ),

                    "validation_loss": (
                        history[-1]["validation_loss"]
                    ),

                    "validation_perplexity": (
                        history[-1]["validation_perplexity"]
                    ),

                    "test_loss": test["loss"],
                    "test_perplexity": test["perplexity"],
                    "test_tokens": test["tokens"],

                    "parameters": parameters,

                    "allowed_attention_pairs_per_sequence": allowed_pairs,

                    "dense_full_attention_pairs_per_sequence": dense_pairs,

                    "padded_sparse_candidate_slots_per_sequence": padded_slots,

                    "sparse_padding_utilization": (
                        allowed_pairs / padded_slots
                        if padded_slots is not None and padded_slots > 0
                        else None
                    ),

                    "device": str(device),
                    "hardware": hardware_description(device),

                    "pytorch_version": torch.__version__,
                    "cuda_version": torch.version.cuda or "not_available",

                    **timing,
                }

                rows.append(result)

                # Save each run in the correct folder.
                run_name = (
                    f"{attention_type}_seq{seq_len}_seed{seed}"
                )

                output_dir = (
                    new_dir
                    if attention_type.endswith("_flex")
                    else old_dir
                )

                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "config": result,
                    },
                    output_dir / f"{run_name}.pt",
                )

                with open(
                    output_dir / f"{run_name}_history.json",
                    "w",
                    encoding="utf-8",
                ) as file:

                    json.dump(
                        history,
                        file,
                        indent=2,
                    )

                # Update CSV after every completed run.
                save_csv(
                    rows,
                    comparison_path,
                )

                print(
                    f"\nTest perplexity: {test['perplexity']:.3f}"
                )

                print(
                    f"Training time: {train_seconds:.2f} seconds"
                )

                print(
                    f"Inference: "
                    f"{timing['inference_ms_per_batch']:.3f} ms/batch"
                )

                print(
                    f"Allowed attention pairs: {allowed_pairs}"
                )

                print(
                    f"Saved: {output_dir / run_name}.pt"
                )

                del model

                if device.type == "cuda":
                    torch.cuda.empty_cache()

    print("\n" + "=" * 65)
    print("COMPARISON EXPERIMENT COMPLETED")
    print("=" * 65)

    print("Comparison CSV:", comparison_path)
    print("Old implementation results:", old_dir)
    print("New implementation results:", new_dir)

    print("\nTotal completed runs:", len(rows))


if __name__ == "__main__":
    main()
