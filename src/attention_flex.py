
import torch
import torch.nn as nn

from torch.nn.attention.flex_attention import (
    flex_attention,
    create_block_mask,
)


# Compile FlexAttention once and reuse it.
compiled_flex_attention = torch.compile(flex_attention)


class _BaseFlexAttention(nn.Module):
    """
    Base class for FlexAttention-based causal self-attention.

    Input:
        x: [batch_size, seq_length, d_model]

    Output:
        [batch_size, seq_length, d_model]
    """

    def __init__(
        self,
        d_model,
        num_heads,
        local_window=64,
        global_stride=64,
        block_size=16,
    ):
        super().__init__()

        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads.")

        if local_window < 1:
            raise ValueError("local_window must be >= 1.")

        if global_stride < 1:
            raise ValueError("global_stride must be >= 1.")

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.local_window = local_window
        self.global_stride = global_stride
        self.block_size = block_size

        # Same basic projection structure as a standard Transformer.
        self.qkv_proj = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        # Cache block masks to avoid recreating them on every forward pass.
        self._block_mask_cache = {}

    def create_mask_mod(self):
        raise NotImplementedError

    def get_block_mask(self, seq_length, device):

        cache_key = (seq_length, str(device))

        if cache_key not in self._block_mask_cache:

            mask_mod = self.create_mask_mod()

            block_mask = create_block_mask(
                mask_mod,
                B=None,
                H=None,
                Q_LEN=seq_length,
                KV_LEN=seq_length,
                device=device,
                BLOCK_SIZE=self.block_size,
            )

            self._block_mask_cache[cache_key] = block_mask

        return self._block_mask_cache[cache_key]

    def forward(self, x):

        batch_size, seq_length, _ = x.shape

        # Q, K, V projections.
        qkv = self.qkv_proj(x)

        qkv = qkv.reshape(
            batch_size,
            seq_length,
            3,
            self.num_heads,
            self.head_dim,
        )

        # [B, H, N, D]
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)

        # Retrieve the cached sparse block mask.
        block_mask = self.get_block_mask(
            seq_length,
            x.device,
        )

        # FlexAttention.
        output = compiled_flex_attention(
            q,
            k,
            v,
            block_mask=block_mask,
        )

        # [B, N, H, D]
        output = output.transpose(1, 2).contiguous()

        # Merge attention heads.
        output = output.reshape(
            batch_size,
            seq_length,
            self.d_model,
        )

        return self.out_proj(output)


class LocalFlexAttention(_BaseFlexAttention):
    """
    Local causal attention.

    Each token attends to:
        - Itself
        - Up to local_window - 1 previous tokens

    Future tokens are masked.
    """

    def create_mask_mod(self):

        window = self.local_window

        def mask_mod(batch, head, q_idx, kv_idx):

            distance = q_idx - kv_idx

            return (
                (distance >= 0)
                & (distance < window)
            )

        return mask_mod


class HybridFlexAttention(_BaseFlexAttention):
    """
    Hybrid causal attention.

    Each token attends to:
        1. Its local causal window.
        2. Periodic global keys before that window.

    Global keys are selected at intervals of global_stride.
    """

    def create_mask_mod(self):

        window = self.local_window
        stride = self.global_stride

        def mask_mod(batch, head, q_idx, kv_idx):

            distance = q_idx - kv_idx

            # Keys inside the local causal window.
            local_mask = (
                (distance >= 0)
                & (distance < window)
            )

            # Periodic global keys strictly before the local window.
            global_mask = (
                (distance >= window)
                & ((kv_idx % stride) == 0)
            )

            return local_mask | global_mask

        return mask_mod










