# Implementation checks

This file records software and implementation checks. It is separate
from the WikiText-2 experiment results.

## Checks recorded

-   Python bytecode compilation passed.
-   Unit tests: 9 passed.
-   Output shape and finite-value checks passed for full, local, and
    hybrid attention.
-   Backpropagation checks passed for the three attention modules.
-   Causality check passed: changing future inputs did not change
    earlier outputs.
-   Local-window and periodic global-key selections matched the expected
    indices.
-   Local and hybrid attention matched full attention when the local
    window covered the complete sequence.
-   Data checks for next-token alignment and end-of-text separators
    passed.
-   Language-model output dimensions and tied input/output embeddings
    passed.
-   A synthetic CPU run completed one training epoch, validation, test
    evaluation, and inference timing for the three attention variants.
-   CLI help checks passed for `main.py` and `plot_results.py`.

## Verification environment

-   Python 3.13.5
-   PyTorch 2.10.0+cpu
-   NumPy 2.3.5
-   pandas 2.2.3
-   Matplotlib 3.10.8
-   pytest 9.0.2
-   CUDA unavailable in this verification environment

## What these checks do not establish

The checks above do not by themselves verify a complete GPU experiment.
The WikiText-2 experiment was not run in this verification environment
because the `datasets` and `transformers` packages were not installed
there.

The separate experiment analysis contains the reported WikiText-2
results from the recorded GPU runs. Keep implementation checks and
experimental measurements distinct.
