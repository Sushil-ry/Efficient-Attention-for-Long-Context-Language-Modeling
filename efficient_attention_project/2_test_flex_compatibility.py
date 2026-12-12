
import torch
import triton

from torch.nn.attention.flex_attention import (
    flex_attention,
    create_block_mask,
)

print("=" * 55)
print("FLEXATTENTION COMPATIBILITY TEST")
print("=" * 55)

print("PyTorch:", torch.__version__)
print("Triton:", triton.__version__)
print("CUDA:", torch.version.cuda)

if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU is not available")

device = torch.device("cuda")

print("GPU:", torch.cuda.get_device_name(0))
print("Compute capability:", torch.cuda.get_device_capability(0))

B, H, S, D = 1, 2, 128, 32
WINDOW = 64
STRIDE = 32

# Test both Local and Hybrid attention patterns.
def make_mask(mode):

    def mask_mod(b, h, q_idx, kv_idx):

        distance = q_idx - kv_idx

        local = (
            (distance >= 0)
            & (distance < WINDOW)
        )

        if mode == "local":
            return local

        global_keys = (
            (distance >= WINDOW)
            & (kv_idx % STRIDE == 0)
        )

        return local | global_keys

    return mask_mod


compiled_attention = torch.compile(flex_attention)

for mode in ("local", "hybrid"):

    print(f"\nTesting {mode.upper()} attention...")

    q = torch.randn(
        B, H, S, D,
        device=device,
        dtype=torch.float32,
        requires_grad=True
    )

    k = torch.randn(
        B, H, S, D,
        device=device,
        dtype=torch.float32,
        requires_grad=True
    )

    v = torch.randn(
        B, H, S, D,
        device=device,
        dtype=torch.float32,
        requires_grad=True
    )

    mask = create_block_mask(
        make_mask(mode),
        B=None,
        H=None,
        Q_LEN=S,
        KV_LEN=S,
        device=device,
        BLOCK_SIZE=16
    )

    try:

        output = compiled_attention(
            q, k, v,
            block_mask=mask
        )

        loss = output.square().mean()
        loss.backward()

        torch.cuda.synchronize()

        assert torch.isfinite(output).all()
        assert q.grad is not None
        assert k.grad is not None
        assert v.grad is not None

        print("Forward: PASS")
        print("Backward: PASS")
        print("Output shape:", tuple(output.shape))
        print("Output finite: YES")

        del q, k, v, output, mask

    except Exception as exc:

        print("FAILED:", type(exc).__name__)
        print("Error:", exc)
        raise

print("\nFLEXATTENTION TEST COMPLETED SUCCESSFULLY")







