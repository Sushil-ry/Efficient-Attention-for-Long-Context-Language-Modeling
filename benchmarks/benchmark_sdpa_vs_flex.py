
import time
import torch
import torch.nn.functional as F
import pandas as pd

from torch.nn.attention.flex_attention import (
    flex_attention,
    create_block_mask
)

# ============================================================
# 1. GPU CONFIGURATION
# ============================================================

if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU is not available!")

device = torch.device("cuda")

print("=" * 65)
print("SDPA FULL vs FLEXATTENTION FULL: GPU BENCHMARK")
print("=" * 65)

print("GPU:", torch.cuda.get_device_name(0))
print("PyTorch:", torch.__version__)
print("CUDA:", torch.version.cuda)
print("Capability:", torch.cuda.get_device_capability(0))

# FP16 is suitable for your GTX 1650 Max-Q.
dtype = torch.float16

BATCH_SIZE = 2
NUM_HEADS = 4
HEAD_DIM = 32

SEQ_LENGTHS = [128, 256, 512, 1024]

WARMUP = 20
ITERATIONS = 100

# ============================================================
# 2. CAUSAL MASK FOR FLEXATTENTION
# ============================================================

def causal_mask(b, h, q_idx, kv_idx):
    return q_idx >= kv_idx


# ============================================================
# 3. DEFINE ATTENTION IMPLEMENTATIONS
# ============================================================

def sdpa_full(q, k, v):
    return F.scaled_dot_product_attention(
        q, k, v,
        is_causal=True
    )


# Compile FlexAttention.
# Compilation is performed separately from benchmarking.

compiled_flex = torch.compile(flex_attention)

def flex_full(q, k, v, block_mask):
    return compiled_flex(
        q, k, v,
        block_mask=block_mask
    )


# ============================================================
# 4. BENCHMARK FUNCTION
# ============================================================

def benchmark(fn, q, k, v, warmup, iterations):

    # Warm-up
    for _ in range(warmup):
        output = fn(q, k, v)

    torch.cuda.synchronize()

    # Reset peak memory measurement
    torch.cuda.reset_peak_memory_stats()

    # GPU timing using CUDA events
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    start.record()

    for _ in range(iterations):
        output = fn(q, k, v)

    end.record()
    torch.cuda.synchronize()

    total_time = start.elapsed_time(end)

    avg_time = total_time / iterations

    peak_memory = (
        torch.cuda.max_memory_allocated() / (1024 ** 2)
    )

    return output, avg_time, peak_memory


# ============================================================
# 5. RUN EXPERIMENTS
# ============================================================

results = []

for seq_len in SEQ_LENGTHS:

    print("\n" + "=" * 65)
    print(f"SEQUENCE LENGTH: {seq_len}")
    print("=" * 65)

    # Generate identical inputs for both implementations.
    torch.manual_seed(42)

    q = torch.randn(
        BATCH_SIZE, NUM_HEADS, seq_len, HEAD_DIM,
        device=device, dtype=dtype
    )

    k = torch.randn_like(q)
    v = torch.randn_like(q)

    # Create FlexAttention causal block mask.
    block_mask = create_block_mask(
        causal_mask,
        B=None,
        H=None,
        Q_LEN=seq_len,
        KV_LEN=seq_len,
        device=device
    )

    # --------------------------------------------------------
    # SDPA benchmark
    # --------------------------------------------------------

    sdpa_output, sdpa_time, sdpa_memory = benchmark(
        lambda q, k, v: sdpa_full(q, k, v),
        q, k, v,
        WARMUP,
        ITERATIONS
    )

    print(f"SDPA time: {sdpa_time:.4f} ms")
    print(f"SDPA peak memory: {sdpa_memory:.2f} MB")

    # --------------------------------------------------------
    # FlexAttention benchmark
    # --------------------------------------------------------

    # First call triggers compilation.
    # This is deliberately outside the timed benchmark.
    with torch.no_grad():
        _ = flex_full(q, k, v, block_mask)

    torch.cuda.synchronize()

    flex_output, flex_time, flex_memory = benchmark(
        lambda q, k, v: flex_full(
            q, k, v, block_mask
        ),
        q, k, v,
        WARMUP,
        ITERATIONS
    )

    print(f"Flex time: {flex_time:.4f} ms")
    print(f"Flex peak memory: {flex_memory:.2f} MB")

    # --------------------------------------------------------
    # Correctness comparison
    # --------------------------------------------------------

    max_difference = (
        sdpa_output.float() - flex_output.float()
    ).abs().max().item()

    print(f"Maximum absolute difference: {max_difference:.8e}")

    # --------------------------------------------------------
    # Speedup calculation
    # --------------------------------------------------------

  speedup = flex_time / sdpa_time

if speedup > 1:
    print(f"SDPA is {speedup:.3f}x faster")
elif speedup < 1:
    print(f"FlexAttention is {1/speedup:.3f}x faster")
else:
    print("Equal latency")

    # --------------------------------------------------------
    # Store results
    # --------------------------------------------------------

    results.append({
        "sequence_length": seq_len,
        "SDPA_time_ms": sdpa_time,
        "Flex_time_ms": flex_time,
        "SDPA_memory_MB": sdpa_memory,
        "Flex_memory_MB": flex_memory,
        "speedup_SDPA_over_Flex": speedup,
        "max_absolute_difference": max_difference
    })

    del q, k, v, sdpa_output, flex_output, block_mask

    torch.cuda.empty_cache()


# ============================================================
# 6. SAVE RESULTS
# ============================================================

df = pd.DataFrame(results)

print("\n\nFINAL RESULTS")
print("=" * 100)
print(df.to_string(index=False))

df.to_csv(
    "sdpa_vs_flex_gpu_results.csv",
    index=False
)

print("\nResults saved to:")
print("sdpa_vs_flex_gpu_results.csv")

print("\nBenchmark completed.")
