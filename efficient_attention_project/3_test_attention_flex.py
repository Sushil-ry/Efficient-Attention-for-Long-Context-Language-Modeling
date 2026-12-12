
import torch

from attention_flex import (
    LocalFlexAttention,
    HybridFlexAttention,
)


def test_attention(attention_class, name):

    print(f"\nTesting {name}...")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = attention_class(
        d_model=128,
        num_heads=4,
        local_window=64,
        global_stride=64,
    ).to(device)

    x = torch.randn(
        2, 128, 128,
        device=device,
        requires_grad=True,
    )

    # Forward pass
    output = model(x)

    print("Output shape:", output.shape)

    assert output.shape == (2, 128, 128)
    assert torch.isfinite(output).all()

    # Backward pass
    loss = output.square().mean()
    loss.backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()

    print("Forward: PASS")
    print("Backward: PASS")
    print("Device:", device)


if __name__ == "__main__":

    test_attention(
        LocalFlexAttention,
        "Local FlexAttention",
    )

    test_attention(
        HybridFlexAttention,
        "Hybrid FlexAttention",
    )

    print("\nALL TESTS COMPLETED SUCCESSFULLY")
