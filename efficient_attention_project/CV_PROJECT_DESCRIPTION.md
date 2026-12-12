# CV project description

**Efficient Attention for Long-Context Language Modeling \| PyTorch**

-   Implemented and compared full, local-window, and hybrid local-global
    causal attention in a small decoder-only Transformer.
-   Built a WikiText-2 next-token prediction pipeline using the GPT-2
    tokenizer and trained the model from scratch.
-   Benchmarked gather-based and FlexAttention implementations using
    training time, full-sequence inference latency, test perplexity, and
    CUDA memory measurements.
-   Analysed 45 runs across five attention configurations, three context
    lengths, and three random seeds.

**Finding:** Full SDPA had the lowest measured training time and
full-sequence inference latency in the tested setup. FlexAttention
reproduced the test perplexity of the corresponding gather-based sparse
implementations, but did not consistently improve runtime.

*Scope:* Experiments used a small model, WikiText-2, context lengths up
to 512 tokens, and one GPU. The results should not be generalized to
production-scale LLMs or other hardware.
