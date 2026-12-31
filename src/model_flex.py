
"""Decoder-only Transformer using FlexAttention."""

import torch
import torch.nn as nn

import config

from attention_flex import (
    LocalFlexAttention,
    HybridFlexAttention,
)


FLEX_ATTENTION_TYPES = {
    "local_flex": LocalFlexAttention,
    "hybrid_flex": HybridFlexAttention,
}


class FlexTransformerBlock(nn.Module):

    def __init__(
        self,
        d_model,
        num_heads,
        attention_type,
        local_window,
        global_stride,
    ):
        super().__init__()

        if attention_type not in FLEX_ATTENTION_TYPES:
            raise ValueError(
                f"Unknown FlexAttention type: {attention_type}. "
                f"Choose from {list(FLEX_ATTENTION_TYPES.keys())}"
            )

        attention_cls = FLEX_ATTENTION_TYPES[attention_type]

        self.attention = attention_cls(
            d_model=d_model,
            num_heads=num_heads,
            local_window=local_window,
            global_stride=global_stride,
        )

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.ffn = nn.Sequential(
            nn.Linear(
                d_model,
                config.FFN_MULTIPLIER * d_model,
            ),
            nn.GELU(),
            nn.Linear(
                config.FFN_MULTIPLIER * d_model,
                d_model,
            ),
        )

    def forward(self, x):

        x = x + self.attention(self.norm1(x))

        x = x + self.ffn(self.norm2(x))

        return x


class FlexTransformerLM(nn.Module):

    def __init__(
        self,
        vocab_size,
        seq_length,
        attention_type="local_flex",
        d_model=config.D_MODEL,
        num_heads=config.NUM_HEADS,
        num_layers=config.NUM_LAYERS,
        local_window=config.LOCAL_WINDOW,
        global_stride=config.GLOBAL_STRIDE,
    ):
        super().__init__()

        self.seq_length = seq_length
        self.attention_type = attention_type

        # Token and positional embeddings.
        self.token_embedding = nn.Embedding(
            vocab_size,
            d_model,
        )

        self.position_embedding = nn.Embedding(
            seq_length,
            d_model,
        )

        # Transformer blocks.
        self.blocks = nn.ModuleList([
            FlexTransformerBlock(
                d_model=d_model,
                num_heads=num_heads,
                attention_type=attention_type,
                local_window=local_window,
                global_stride=global_stride,
            )
            for _ in range(num_layers)
        ])

        self.final_norm = nn.LayerNorm(d_model)

        self.lm_head = nn.Linear(
            d_model,
            vocab_size,
            bias=False,
        )

        # Weight tying, same as the original model.
        self.lm_head.weight = self.token_embedding.weight

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):

        if isinstance(module, nn.Linear):

            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02,
            )

            if module.bias is not None:
                nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Embedding):

            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02,
            )

    def forward(self, input_ids):

        _, seq_len = input_ids.shape

        if seq_len > self.seq_length:
            raise ValueError(
                f"Input length {seq_len} exceeds "
                f"model limit {self.seq_length}"
            )

        positions = torch.arange(
            seq_len,
            device=input_ids.device,
        )

        x = (
            self.token_embedding(input_ids)
            + self.position_embedding(positions)
        )

        for block in self.blocks:
            x = block(x)

        return self.lm_head(self.final_norm(x))
