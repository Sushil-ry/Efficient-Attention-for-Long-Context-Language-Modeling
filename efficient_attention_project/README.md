# Efficient Attention for Long-Context Language Modeling

This project compares different causal attention implementations in a
small decoder-only Transformer language model. I trained the model on
WikiText-2 and measured language-modeling performance, training time,
inference time, and GPU memory.

This is an implementation and benchmarking project. It is not a
reproduction of a published efficient-attention method. The model is
trained from scratch; pretrained GPT-2 model weights are not used.

## What I compared

I tested five configurations:

1.  Full attention using PyTorch scaled dot-product attention (SDPA)
2.  Gather-based local attention
3.  Gather-based hybrid local-global attention
4.  FlexAttention local attention
5.  FlexAttention hybrid local-global attention

Local attention restricts each token to a fixed window of previous
positions and itself. Hybrid attention adds selected earlier positions
to that local window. All patterns are causal, so a token cannot attend
to future tokens.

## Model and data

-   Dataset: WikiText-2 (`wikitext-2-raw-v1`)
-   Tokenizer: GPT-2 tokenizer
-   Model: decoder-only Transformer trained from scratch
-   Model width: 128
-   Attention heads: 4
-   Transformer layers: 2
-   Batch size: 2
-   Epochs: 3
-   Context lengths: 128, 256, and 512 tokens
-   Local window: 64
-   Global stride: 64
-   Seeds: 42, 123, and 2026

The data pipeline tokenizes the text, inserts an end-of-text token
between non-empty text rows, and creates fixed-length next-token
prediction examples.

## Main result

Across the tested context lengths, Full SDPA had the lowest measured
training time and full-sequence inference latency. FlexAttention
produced virtually identical test perplexity to the corresponding
gather-based local and hybrid implementations, but it did not
consistently make them faster.

The main observation is that allowing fewer query-key interactions does
not automatically make an implementation faster. Actual performance also
depends on the kernels, data layout, indexing and padding overhead,
sequence length, software, and GPU.

These findings apply only to this model, dataset, GPU, software
environment, and tested context lengths. They should not be treated as a
general ranking of attention methods.

See [the experiment analysis](docs/analysis.md).

## Setup

Python 3.10 or newer is recommended.

``` bash
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS/Linux
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

The first run downloads WikiText-2 and the tokenizer. Internet access is
needed for that download.

## Running the experiments

Run the default experiment:

``` bash
python main.py
```

Run a short smoke test to check that the pipeline executes:

``` bash
python main.py --seq-lengths 64 --epochs 1 --batch-size 2 --max-train-batches 5 --max-eval-batches 2
```

Do not use smoke-test metrics as final experimental results.

Run the comparison with three seeds:

``` bash
python main.py --seq-lengths 128 256 512 --epochs 3 --batch-size 2 --seeds 42 123 2026
```

Generate plots:

``` bash
python plot_results.py --input results/comparison.csv --output-dir results/plots
```

Run tests:

``` bash
pytest -q
```

Check the command-line options supported by your current scripts with
`python main.py --help` and `python plot_results.py --help`.

## Results

The analysis reports 45 runs: five configurations, three context
lengths, and three seeds. It includes test perplexity, training time,
inference latency, and GPU memory measurements.

The inference benchmark measures a full-sequence forward pass. It does
not measure token-by-token generation or KV-cache performance.

The memory figures are total peak allocated CUDA memory during the
benchmark, not attention-only memory. The measurements at context length
128 varied substantially, so they should not be used to claim a clear
memory advantage.

## Limitations

-   WikiText-2 is a relatively small language-modeling dataset.
-   The model is small and trained from scratch.
-   The largest tested context length is 512 tokens.
-   The experiments were run on one GPU.
-   There were three seeds per configuration.
-   The benchmark measures full-sequence forward passes, not
    autoregressive generation with a KV cache.
-   Gather-based sparse attention has indexing and padding overhead;
    theoretical sparsity does not guarantee faster execution.

The project does not establish that one attention method is best for
production-scale language models.

## Before publishing

Include the source files, tests, `requirements.txt`, the checked
comparison CSV, and plots. Do not upload virtual environments,
downloaded datasets, API keys, or temporary files. Large model
checkpoints are not required for the code to be reproducible.
