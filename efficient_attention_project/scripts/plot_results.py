"""Plot mean comparisons (and seed variability when available) from results CSV."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results/comparison.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/plots"))
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"Could not find {args.input}. Run main.py first.")
    df = pd.read_csv(args.input)
    required = {"attention", "seq_length", "test_perplexity", "inference_ms_per_batch"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing columns: {sorted(missing)}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    plots = [
        ("test_perplexity", "Test perplexity", "test_perplexity.png"),
        ("inference_ms_per_batch", "Inference time (ms / batch)", "inference_latency.png"),
        ("training_seconds", "Training time (seconds; summed over epochs)", "training_time.png"),
        ("peak_cuda_memory_mb", "Peak CUDA allocated memory (MB)", "peak_cuda_memory.png"),
        ("allowed_attention_pairs_per_sequence", "Allowed query-key pairs / sequence", "attention_pairs.png"),
    ]

    for metric, ylabel, filename in plots:
        if metric not in df.columns:
            continue
        numeric = df[["attention", "seq_length", metric]].copy()
        numeric[metric] = pd.to_numeric(numeric[metric], errors="coerce")
        numeric = numeric.dropna(subset=[metric])
        if numeric.empty:
            continue

        summary = (
            numeric.groupby(["attention", "seq_length"])[metric]
            .agg(["mean", "std"])
            .reset_index()
        )
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for name, group in summary.groupby("attention"):
            group = group.sort_values("seq_length")
            yerr = group["std"].fillna(0).to_numpy()
            ax.errorbar(
                group["seq_length"], group["mean"], yerr=yerr,
                marker="o", capsize=3, label=name,
            )
        ax.set_xlabel("Sequence length")
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel + " vs sequence length")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(args.output_dir / filename, dpi=160)
        plt.close(fig)

    print(f"Plots saved to {args.output_dir}")


if __name__ == "__main__":
    main()
