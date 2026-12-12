"""Correctness tests for causal full, local, and hybrid attention."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from attention import FullSelfAttention, LocalSelfAttention, HybridSelfAttention
from data import create_sequences
from main import count_allowed_pairs


def test_attention_shapes_finite_values_and_gradients():
    x = torch.randn(2, 16, 32, requires_grad=True)
    for cls in (FullSelfAttention, LocalSelfAttention, HybridSelfAttention):
        layer = cls(
            d_model=32, num_heads=4, seq_length=16,
            local_window=4, global_stride=4,
        )
        y = layer(x)
        assert y.shape == x.shape
        assert torch.isfinite(y).all()
        y.square().mean().backward(retain_graph=True)
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()


def test_local_attention_pattern_is_causal_and_windowed():
    layer = LocalSelfAttention(
        d_model=16, num_heads=2, seq_length=8, local_window=3
    )
    for query_pos in range(8):
        selected = layer.key_indices[query_pos][layer.valid_keys[query_pos]].tolist()
        assert selected == list(range(max(0, query_pos - 2), query_pos + 1))


def test_hybrid_includes_earlier_periodic_global_keys():
    layer = HybridSelfAttention(
        d_model=16, num_heads=2, seq_length=12,
        local_window=3, global_stride=3,
    )
    query_pos = 10
    selected = layer.key_indices[query_pos][layer.valid_keys[query_pos]].tolist()
    assert selected == [0, 3, 6, 8, 9, 10]
    assert all(key <= query_pos for key in selected)


def test_future_tokens_do_not_change_past_outputs():
    torch.manual_seed(7)
    original = torch.randn(1, 12, 16)
    changed = original.clone()
    changed[:, 8:, :] = torch.randn_like(changed[:, 8:, :]) * 100
    for cls in (FullSelfAttention, LocalSelfAttention, HybridSelfAttention):
        layer = cls(
            d_model=16, num_heads=2, seq_length=12,
            local_window=3, global_stride=3,
        ).eval()
        with torch.no_grad():
            y_original = layer(original)
            y_changed = layer(changed)
        torch.testing.assert_close(y_original[:, :8], y_changed[:, :8])


def test_full_window_sparse_attention_matches_full_attention():
    torch.manual_seed(11)
    x = torch.randn(2, 9, 16)
    full = FullSelfAttention(d_model=16, num_heads=2, seq_length=9)
    for cls in (LocalSelfAttention, HybridSelfAttention):
        sparse = cls(
            d_model=16, num_heads=2, seq_length=9,
            local_window=9, global_stride=2,
        )
        sparse.load_state_dict(full.state_dict())
        torch.testing.assert_close(sparse(x), full(x), rtol=1e-5, atol=1e-6)


def test_next_token_sequence_alignment():
    x, y = create_sequences(list(range(11)), seq_length=4)
    assert x.tolist() == [[0, 1, 2, 3], [4, 5, 6, 7]]
    assert y.tolist() == [[1, 2, 3, 4], [5, 6, 7, 8]]


def test_attention_pair_counts_match_expected():
    assert count_allowed_pairs("full", 4, 2, 2) == 10
    assert count_allowed_pairs("local", 4, 2, 2) == 7
    assert count_allowed_pairs("hybrid", 4, 2, 2) == 9


def test_tokenization_inserts_eos_between_text_rows():
    from data import tokenize_text_rows

    class DummyTokenizer:
        eos_token_id = 99

        def __call__(self, texts, add_special_tokens=False):
            assert add_special_tokens is False
            return {"input_ids": [[1, 2], [3]]}

    tokens = tokenize_text_rows([" first row ", "  ", "second row"], DummyTokenizer())
    assert tokens == [1, 2, 99, 3]


def test_transformer_language_model_logits_and_weight_tying():
    from model import TransformerLM

    model = TransformerLM(
        vocab_size=31, seq_length=8, attention_type="hybrid",
        d_model=16, num_heads=2, num_layers=2,
        local_window=3, global_stride=2,
    )
    input_ids = torch.randint(0, 31, (2, 8))
    logits = model(input_ids)
    assert logits.shape == (2, 8, 31)
    assert model.lm_head.weight is model.token_embedding.weight
