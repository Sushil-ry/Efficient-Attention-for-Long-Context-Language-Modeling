
import torch
import config

from model_flex import FlexTransformerLM


def test_model(attention_type):

    print(f"\nTesting {attention_type} Transformer...")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    vocab_size = 50257
    seq_length = 128
    batch_size = 2

    model = FlexTransformerLM(
        vocab_size=vocab_size,
        seq_length=seq_length,
        attention_type=attention_type,
    ).to(device)

    input_ids = torch.randint(
        0,
        vocab_size,
        (batch_size, seq_length),
        device=device,
    )

    # Forward pass
    logits = model(input_ids)

    expected_shape = (
        batch_size,
        seq_length,
        vocab_size,
    )

    print("Logits shape:", logits.shape)

    assert logits.shape == expected_shape
    assert torch.isfinite(logits).all()

    # Simple language-model loss.
    targets = torch.randint(
        0,
        vocab_size,
        (batch_size, seq_length),
        device=device,
    )

    loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, vocab_size),
        targets.reshape(-1),
    )

    # Backward pass
    loss.backward()

    print("Loss:", loss.item())
    print("Forward: PASS")
    print("Backward: PASS")
    print("Device:", device)


if __name__ == "__main__":

    test_model("local_flex")
    test_model("hybrid_flex")

    print("\nALL MODEL TESTS PASSED")

