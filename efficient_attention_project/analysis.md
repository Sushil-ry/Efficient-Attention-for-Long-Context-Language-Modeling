# Experiment analysis

## Question

I wanted to compare full, local, and hybrid causal attention in a small
decoder-only Transformer, and see whether reducing the number of allowed
attention connections also reduced training time, inference latency, or
memory use.

## Experimental setup

The comparison contains five configurations: Full SDPA, gather-based
local attention, gather-based hybrid local-global attention,
FlexAttention local attention, and FlexAttention hybrid attention.

The experiments used WikiText-2 with the GPT-2 tokenizer. The model was
trained from scratch and had two Transformer layers, width 128, four
attention heads, and batch size 2. I tested context lengths 128, 256,
and 512, for three seeds (42, 123, and 2026), giving 45 runs. Other
settings included three epochs, a local window of 64, and a global
stride of 64.

The recorded environment was an NVIDIA GeForce GTX 1650 with Max-Q
Design, PyTorch 2.15.0+cu132, and CUDA 13.2.

## Training time

Full SDPA had the lowest average training time at all three tested
context lengths. FlexAttention was faster than the matching gather-based
implementation at context length 128. At 256 and 512, FlexAttention took
longer to train than the matching gather implementation.

Mean training time in seconds (mean ± sample standard deviation):

  -----------------------------------------------------------------------
      Context   Full SDPA       Local  Local Flex      Hybrid Hybrid Flex
       length                  Gather                  Gather 
  ----------- ----------- ----------- ----------- ----------- -----------
          128    505.29 ±    639.83 ±    510.84 ±    642.93 ±    515.90 ±
                    11.13        2.66        1.08        4.62        4.17

          256    401.84 ±    522.37 ±    793.68 ±    534.36 ±    809.79 ±
                     4.53        1.04       21.12        0.91        9.78

          512    366.94 ±    476.31 ±    586.34 ±    502.52 ±    593.82 ±
                     0.72        0.75        0.89        0.11        2.47
  -----------------------------------------------------------------------

These timings describe this setup only; they are not universal rankings.

## Inference latency

Full SDPA had the lowest measured inference latency at all three context
lengths.

Mean latency in milliseconds per batch (mean ± sample standard
deviation):

  -----------------------------------------------------------------------
      Context   Full SDPA       Local  Local Flex      Hybrid Hybrid Flex
       length                  Gather                  Gather 
  ----------- ----------- ----------- ----------- ----------- -----------
          128     3.178 ±     4.842 ±     3.195 ±     4.914 ±     3.200 ±
                    0.019       0.016       0.067       0.038       0.049

          256     6.219 ±     9.429 ±    10.204 ±     9.630 ±     9.845 ±
                    0.048       0.045       1.890       0.071       0.306

          512    12.384 ±    18.579 ±    18.612 ±    19.281 ±    18.273 ±
                    0.077       0.116       1.349       0.046       1.558
  -----------------------------------------------------------------------

This benchmark measures repeated full-sequence forward passes. It does
not measure autoregressive generation one token at a time or KV-cache
performance.

## Test perplexity

The gather and FlexAttention implementations had matching test
perplexities for the corresponding sparse patterns in these runs.

Mean test perplexity (mean ± sample standard deviation):

  -----------------------------------------------------------------------
      Context   Full SDPA       Local  Local Flex      Hybrid Hybrid Flex
       length                  Gather                  Gather 
  ----------- ----------- ----------- ----------- ----------- -----------
          128    249.90 ±    251.40 ±    251.40 ±    251.17 ±    251.17 ±
                     2.92        0.47        0.47        1.33        1.33

          256    261.60 ±    266.21 ±    266.21 ±    265.06 ±    265.06 ±
                     2.79        4.85        4.85        5.66        5.66

          512    305.40 ±    301.45 ±    301.45 ±    301.25 ±    301.25 ±
                     2.42        1.74        1.74        2.19        2.19
  -----------------------------------------------------------------------

These results show that FlexAttention preserved the measured behaviour
of the corresponding gather-based patterns in these runs. They do not
show that sparse attention is generally better than full attention. The
differences are small, and three seeds are not enough for strong
statistical conclusions.

## Number of allowed attention connections

At context length 512, the number of allowed causal query-key pairs per
sequence was:

  Attention     Allowed pairs   Reduction relative to full
  ----------- --------------- ----------------------------
  Full                131,328                           0%
  Local                30,752                       76.58%
  Hybrid               32,544                       75.22%

Local and hybrid attention allowed substantially fewer query-key pairs
than full attention. However, they were not faster in the measured runs.
Fewer theoretical attention connections did not automatically mean lower
runtime.

## GPU memory

The benchmark records total peak allocated CUDA memory during inference.
It includes model and input allocations as well as temporary tensors; it
is not an isolated measurement of attention memory.

The context-length-128 measurements had substantial run-to-run
variation. At lengths 256 and 512, the measured differences between
implementations were small. I therefore do not use these results to
claim a clear memory-efficiency advantage.

## What I took from the results

Full SDPA was the fastest option in this particular setup, even though
local and hybrid attention reduced the number of allowed attention
connections. FlexAttention matched the corresponding gather-based sparse
results in test perplexity, but its speed depended on context length.

This showed me that theoretical sparsity is only one part of
performance. The implementation, kernel behaviour, indexing and padding
overhead, compilation, sequence length, and GPU also matter.

## Limitations

-   WikiText-2 is the only dataset used.
-   The model was small and trained from scratch; it was not a
    pretrained GPT-2 model.
-   The largest context length tested was 512 tokens.
-   All runs used one GPU and one software environment.
-   There were three seeds per configuration.
-   The inference measurement was a full-sequence forward pass, not
    autoregressive generation with a KV cache.
-   The memory measurement was total peak allocated memory, not
    attention-only memory.
-   The results do not establish statistical significance or general
    performance across other hardware and models.

## Possible next experiments

If I extend the project, I would first improve and repeat the memory
measurements consistently. I would then try a feasibility run at context
length 1,024 before considering a larger experiment. I would also test
on another GPU if one were available.
