"""Causal full, local-window, and hybrid local-global self-attention."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class _BaseAttention(nn.Module):
    def __init__(self, d_model, num_heads, seq_length, **kwargs):
        super().__init__()
        if d_model % num_heads:
            raise ValueError("d_model must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.output = nn.Linear(d_model, d_model)
        self.seq_length = seq_length

    def _project(self, x):
        b, s, _ = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        def split(t):
            return t.reshape(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        return split(q), split(k), split(v)

    def _merge(self, y):
        b, h, s, d = y.shape
        return self.output(y.transpose(1, 2).contiguous().reshape(b, s, h * d))


class FullSelfAttention(_BaseAttention):
    """Causal attention through PyTorch SDPA; the selected backend is hardware-dependent."""
    def forward(self, x):
        q, k, v = self._project(x)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self._merge(y)


class _IndexedSparseAttention(_BaseAttention):
    """Gather-based sparse attention over each query's listed keys.

    Rows are padded to a common candidate width for batched tensor operations.
    Invalid padded entries are masked, so reported allowed-pair counts are
    theoretical counts and can be lower than the padded gather workload.
    """
    def __init__(self, d_model, num_heads, seq_length, local_window=64,
                 global_stride=64, **kwargs):
        super().__init__(d_model, num_heads, seq_length)
        if local_window < 1 or global_stride < 1:
            raise ValueError("local_window and global_stride must be positive")
        self.local_window = local_window
        self.global_stride = global_stride
        indices, valid = self._make_pattern(seq_length)
        self.register_buffer("key_indices", indices, persistent=False)
        self.register_buffer("valid_keys", valid, persistent=False)

    def _make_pattern(self, seq_length):
        rows = []
        for query_pos in range(seq_length):
            start = max(0, query_pos - self.local_window + 1)
            local = list(range(start, query_pos + 1))
            global_keys = self._global_keys(query_pos, start)
            rows.append(sorted(set(global_keys + local)))
        max_keys = max(map(len, rows))
        indices = torch.zeros(seq_length, max_keys, dtype=torch.long)
        valid = torch.zeros(seq_length, max_keys, dtype=torch.bool)
        for i, row in enumerate(rows):
            indices[i, :len(row)] = torch.tensor(row)
            valid[i, :len(row)] = True
        return indices, valid

    def _global_keys(self, query_pos, local_start):
        return []

    def forward(self, x):
        q, k, v = self._project(x)
        seq_len = x.size(1)
        idx = self.key_indices[:seq_len]
        valid = self.valid_keys[:seq_len]
        # Advanced indexing produces [batch, heads, query, selected_key, head_dim].
        k_selected = k[:, :, idx, :]
        v_selected = v[:, :, idx, :]
        scores = (q.unsqueeze(-2) * k_selected).sum(-1) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(~valid.unsqueeze(0).unsqueeze(0), float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        y = (weights.unsqueeze(-1) * v_selected).sum(dim=-2)
        return self._merge(y)


class LocalSelfAttention(_IndexedSparseAttention):
    """Each position attends to itself and at most local_window-1 past tokens."""
    pass


class HybridSelfAttention(_IndexedSparseAttention):
    """Local window plus periodic global keys strictly before that window."""
    def _global_keys(self, query_pos, local_start):
        return list(range(0, local_start, self.global_stride))


ATTENTION_TYPES = {
    "full": FullSelfAttention,
    "local": LocalSelfAttention,
    "hybrid": HybridSelfAttention,
}
