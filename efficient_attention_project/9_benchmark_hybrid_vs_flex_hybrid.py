"""
GPU microbenchmark: custom HYBRID attention vs FlexAttention HYBRID.

Place this script beside attention.py and attention_flex.py.
It benchmarks the complete attention module forward pass:
QKV projection + attention + head merge + output projection.

FlexAttention compilation and first-call mask creation are warmed up before
steady-state timing. Compilation time is not included in latency results.

Run:
    python benchmark_hybrid_gpu.py.py
Optional:
    python benchmark_hybrid_gpu.py.py --seq-lengths 128 256 512 1024 --seeds 42 123 2026
"""

import argparse
import gc
from pathlib import Path

import pandas as pd
import torch

from attention import HybridSelfAttention
from attention_flex import HybridFlexAttention


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq-lengths", nargs="+", type=int,
                        default=[128, 256, 512, 1024])
    parser.add_argument("--seeds", nargs="+", type=int,
                        default=[42, 123, 2026])
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--local-window", type=int, default=64)
    parser.add_argument("--global-stride", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--output-dir", type=str,
                        default="results/microbenchmark/hybrid")
    return parser.parse_args()


def synchronize():
    torch.cuda.synchronize()


def copy_equivalent_weights(custom_model, flex_model):
    """Ensure both attention modules use identical projection parameters."""
    with torch.no_grad():
        flex_model.qkv_proj.weight.copy_(custom_model.qkv.weight)
        flex_model.qkv_proj.bias.copy_(custom_model.qkv.bias)
        flex_model.out_proj.weight.copy_(custom_model.output.weight)
        flex_model.out_proj.bias.copy_(custom_model.output.bias)


def measure_one(model, x, warmup, iterations):
    model.eval()

    # Warm-up triggers FlexAttention compilation and block-mask caching.
    with torch.inference_mode():
        for _ in range(warmup):
            output = model(x)
    synchronize()

    gc.collect()
    torch.cuda.empty_cache()
    synchronize()

    baseline_bytes = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    with torch.inference_mode():
        start.record()
        for _ in range(iterations):
            output = model(x)
        end.record()

    synchronize()

    avg_latency_ms = start.elapsed_time(end) / iterations
    peak_bytes = torch.cuda.max_memory_allocated()
    incremental_peak_bytes = max(0, peak_bytes - baseline_bytes)

    return (
        avg_latency_ms,
        peak_bytes / (1024 ** 2),
        incremental_peak_bytes / (1024 ** 2),
        output.detach(),
    )


def main():
    args = parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Check your CUDA-enabled PyTorch installation."
        )

    device = torch.device("cuda")
    dtype = torch.float16

    print("=" * 72)
    print("HYBRID ATTENTION: CUSTOM PYTORCH vs FLEXATTENTION")
    print("=" * 72)
    print("GPU:", torch.cuda.get_device_name(0))
    print("Compute capability:", torch.cuda.get_device_capability(0))
    print("PyTorch:", torch.__version__)
    print("CUDA:", torch.version.cuda)
    print("Precision:", dtype)
    print("Local window:", args.local_window)
    print("Global stride:", args.global_stride)
    print("Seeds:", args.seeds)
    print("Warm-up:", args.warmup)
    print("Timed iterations:", args.iterations)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    records = []

    for seq_len in args.seq_lengths:
        for seed in args.seeds:
            print(f"\nSequence length={seq_len}, seed={seed}")

            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)

            custom_model = HybridSelfAttention(
                d_model=args.d_model,
                num_heads=args.num_heads,
                seq_length=seq_len,
                local_window=args.local_window,
                global_stride=args.global_stride,
            ).to(device=device, dtype=dtype)

            flex_model = HybridFlexAttention(
                d_model=args.d_model,
                num_heads=args.num_heads,
                local_window=args.local_window,
                global_stride=args.global_stride,
            ).to(device=device, dtype=dtype)

            copy_equivalent_weights(custom_model, flex_model)

            generator = torch.Generator(device="cpu")
            generator.manual_seed(seed + 10000 + seq_len)
            x = torch.randn(
                args.batch_size, seq_len, args.d_model,
                generator=generator, dtype=torch.float32
            ).to(device=device, dtype=dtype)

            # Alternate order to reduce systematic order bias.
            if seed % 2 == 0:
                execution_order = [
                    ("custom", custom_model),
                    ("flex", flex_model),
                ]
            else:
                execution_order = [
                    ("flex", flex_model),
                    ("custom", custom_model),
                ]

            measured = {}
            for name, model in execution_order:
                print(f"  Warming up and measuring {name}...")
                latency, peak_mb, incremental_mb, output = measure_one(
                    model, x, args.warmup, args.iterations
                )
                measured[name] = {
                    "latency_ms": latency,
                    "peak_memory_mb": peak_mb,
                    "incremental_peak_memory_mb": incremental_mb,
                    "output": output,
                }

            custom_output = measured["custom"]["output"].float()
            flex_output = measured["flex"]["output"].float()
            absolute_difference = (custom_output - flex_output).abs()

            max_abs_diff = absolute_difference.max().item()
            mean_abs_diff = absolute_difference.mean().item()

            custom_ms = measured["custom"]["latency_ms"]
            flex_ms = measured["flex"]["latency_ms"]
            # Greater than 1 means FlexAttention is faster.
            flex_speedup = custom_ms / flex_ms

            print(
                f"  Custom: {custom_ms:.4f} ms | "
                f"Flex: {flex_ms:.4f} ms | "
                f"Flex speedup: {flex_speedup:.3f}x"
            )
            print(
                f"  Max abs difference: {max_abs_diff:.8e} | "
                f"Mean abs difference: {mean_abs_diff:.8e}"
            )

            records.append({
                "attention_pattern": "HYBRID_LOWER",
                "sequence_length": seq_len,
                "seed": seed,
                "custom_latency_ms": custom_ms,
                "flex_latency_ms": flex_ms,
                "custom_peak_memory_mb": measured["custom"]["peak_memory_mb"],
                "flex_peak_memory_mb": measured["flex"]["peak_memory_mb"],
                "custom_incremental_peak_memory_mb":
                    measured["custom"]["incremental_peak_memory_mb"],
                "flex_incremental_peak_memory_mb":
                    measured["flex"]["incremental_peak_memory_mb"],
                "flex_speedup_over_custom": flex_speedup,
                "max_absolute_difference": max_abs_diff,
                "mean_absolute_difference": mean_abs_diff,
            })

            del custom_model, flex_model, x, measured
            gc.collect()
            torch.cuda.empty_cache()

    raw = pd.DataFrame(records)
    raw_path = output_dir / "HYBRID_LOWER_microbenchmark_raw.csv"
    raw.to_csv(raw_path, index=False)

    summary = (
        raw.groupby("sequence_length")
        .agg(
            custom_latency_mean_ms=("custom_latency_ms", "mean"),
            custom_latency_std_ms=("custom_latency_ms", "std"),
            flex_latency_mean_ms=("flex_latency_ms", "mean"),
            flex_latency_std_ms=("flex_latency_ms", "std"),
            custom_peak_memory_mean_mb=("custom_peak_memory_mb", "mean"),
            flex_peak_memory_mean_mb=("flex_peak_memory_mb", "mean"),
            flex_speedup_mean=("flex_speedup_over_custom", "mean"),
            max_absolute_difference=("max_absolute_difference", "max"),
            mean_absolute_difference=("mean_absolute_difference", "mean"),
        )
        .reset_index()
    )

    summary_path = output_dir / "HYBRID_LOWER_microbenchmark_summary.csv"
    summary.to_csv(summary_path, index=False)

    print("\n" + "=" * 72)
    print("SUMMARY")
    print("=" * 72)
    print(summary.to_string(index=False))
    print("\nRaw results:", raw_path)
    print("Summary:", summary_path)
    print("Benchmark completed.")


if __name__ == "__main__":
    main()
