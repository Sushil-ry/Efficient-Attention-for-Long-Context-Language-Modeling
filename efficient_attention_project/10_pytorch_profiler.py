"""Profile all five attention configurations in the Efficient Attention project.

Run from the project directory:
    python pytorch_profiler.py

Creates results/pytorch_profiler/ with operator tables and Chrome traces.
"""
import gc
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.profiler import profile, ProfilerActivity

import config
from model import TransformerLM
from model_flex import FlexTransformerLM


# Settings: adjust these if you want a different profiling workload.
VOCAB_SIZE = 50257
SEQ_LENGTH = 512
BATCH_SIZE = 2
WARMUP_STEPS = 2
PROFILE_STEPS = 3
SEED = 42
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 0.01
TOP_OPERATORS = 30

OUTPUT_DIR = Path("results") / "pytorch_profiler"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(name):
    common = dict(
        vocab_size=VOCAB_SIZE,
        seq_length=SEQ_LENGTH,
        d_model=config.D_MODEL,
        num_heads=config.NUM_HEADS,
        num_layers=config.NUM_LAYERS,
        local_window=config.LOCAL_WINDOW,
        global_stride=config.GLOBAL_STRIDE,
    )
    if name in {"full", "local", "hybrid"}:
        return TransformerLM(attention_type=name, **common)
    if name in {"local_flex", "hybrid_flex"}:
        return FlexTransformerLM(attention_type=name, **common)
    raise ValueError(f"Unknown attention configuration: {name}")


def training_step(model, optimizer, input_ids, targets):
    optimizer.zero_grad(set_to_none=True)
    logits = model(input_ids)
    loss = F.cross_entropy(
        logits.reshape(-1, VOCAB_SIZE),
        targets.reshape(-1),
    )
    loss.backward()
    optimizer.step()
    return loss.detach()


def profile_one(name, input_ids, targets):
    print(f"\\n{'=' * 75}\\nProfiling: {name}\\n{'=' * 75}")

    set_seed(SEED)
    model = build_model(name).to(DEVICE)
    model.train()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )

    # Warm-up is deliberately outside the profiler. It triggers FlexAttention
    # compilation so compilation time is not mixed into the measured profile.
    print(f"Warm-up: {WARMUP_STEPS} training steps")
    for _ in range(WARMUP_STEPS):
        training_step(model, optimizer, input_ids, targets)

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()

    activities = [ProfilerActivity.CPU]
    if DEVICE.type == "cuda":
        activities.append(ProfilerActivity.CUDA)

    trace_path = OUTPUT_DIR / f"{name}_trace.json"
    table_path = OUTPUT_DIR / f"{name}_operator_table.txt"

    print(f"Profiling: {PROFILE_STEPS} training steps")
    with profile(
        activities=activities,
        record_shapes=True,
        profile_memory=True,
        with_stack=False,
    ) as prof:
        for _ in range(PROFILE_STEPS):
            training_step(model, optimizer, input_ids, targets)
            prof.step()

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()

    sort_key = "self_cuda_time_total" if DEVICE.type == "cuda" else "self_cpu_time_total"
    table = prof.key_averages().table(sort_by=sort_key, row_limit=TOP_OPERATORS)
    print("\\nTop operators:\\n")
    print(table)

    table_path.write_text(table, encoding="utf-8")
    prof.export_chrome_trace(str(trace_path))
    print(f"Operator table saved: {table_path}")
    print(f"Chrome trace saved:   {trace_path}")

    del optimizer, model, prof
    gc.collect()
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()


def main():
    print("Device:", DEVICE)
    print("Sequence length:", SEQ_LENGTH)
    print("Batch size:", BATCH_SIZE)
    print(
        f"Model: d_model={config.D_MODEL}, heads={config.NUM_HEADS}, "
        f"layers={config.NUM_LAYERS}"
    )
    print("Output directory:", OUTPUT_DIR.resolve())

    if DEVICE.type != "cuda":
        print(
            "WARNING: CUDA is unavailable. FlexAttention may require a "
            "supported CUDA/Triton environment."
        )

    # Same next-token batch is used for all five implementations.
    set_seed(SEED)
    token_batch = torch.randint(
        0, VOCAB_SIZE, (BATCH_SIZE, SEQ_LENGTH + 1), device=DEVICE
    )
    input_ids = token_batch[:, :-1].contiguous()
    targets = token_batch[:, 1:].contiguous()

    for name in ("full", "local", "hybrid", "local_flex", "hybrid_flex"):
        profile_one(name, input_ids, targets)

    print("\\nAll profiling runs finished.")
    print("Results saved in:", OUTPUT_DIR.resolve())


if __name__ == "__main__":
    main()
