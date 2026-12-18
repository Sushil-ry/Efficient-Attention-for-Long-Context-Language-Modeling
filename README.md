# Efficient Attention for Long-Context Transformer Models

A comparative study of different causal attention implementations in a small decoder-only Transformer language model. The project investigates how full, local, hybrid, and FlexAttention implementations affect language-modelling performance, training time, inference latency, and GPU memory usage.

The model is trained from scratch on WikiText-2. **No pretrained GPT-2 model weights are used.** The GPT-2 tokenizer is used only for tokenization.

## 1. Attention Mechanisms Compared

The project evaluates five configurations:

1. **Full Attention (SDPA):** Standard causal attention implemented using PyTorch's `scaled_dot_product_attention`.
2. **Local Attention (Gather):** Each token attends to itself and a fixed window of preceding tokens.
3. **Hybrid Attention (Gather):** Combines local attention with selected earlier global positions.
4. **Local Attention (FlexAttention):** Local causal attention implemented using PyTorch FlexAttention.
5. **Hybrid Attention (FlexAttention):** Hybrid local-global attention implemented using PyTorch FlexAttention.

All attention patterns are causal, preventing tokens from attending to future positions.

## 2. Model Architecture

The project uses a custom decoder-only Transformer language model with the following configuration:

| Component | Configuration |
|---|---|
| Model architecture | Decoder-only Transformer |
| Hidden dimension | 128 |
| Attention heads | 4 |
| Transformer layers | 2 |
| Feed-forward dimension | 512 |
| Tokenizer | GPT-2 tokenizer |
| Model initialization | Trained from scratch |
| Batch size | 2 |
| Training epochs | 3 |
| Context lengths | 128, 256, 512 |
| Local attention window | 64 |
| Global attention stride | 64 |

The model contains token embeddings, positional embeddings, Transformer blocks, layer normalization, and a language-modelling head. The token embedding and language-modelling head weights are tied.

### Model Parameter Count

The parameter count varies with the context length because the positional embedding matrix depends on the sequence length.

| Context Length | Total Parameters |
|---:|---:|
| 128 | 6,846,080 |
| 256 | 6,862,464 |
| 512 | 6,895,232 |

At a context length of 512, the model has approximately **6.9 million parameters**.

## 3. Dataset and Experimental Setup

- **Dataset:** WikiText-2 (`wikitext-2-raw-v1`)
- **Dataset source:** Salesforce/WikiText
- **Tokenizer:** GPT-2
- **Prediction task:** Next-token language modelling
- **Context lengths:** 128, 256, and 512
- **Random seeds:** 42, 123, and 2026
- **Training epochs:** 3
- **Batch size:** 2

The data pipeline tokenizes the text, inserts end-of-text tokens between non-empty text rows, and creates fixed-length next-token prediction examples.

The complete comparison consists of:

- 5 attention configurations
- 3 context lengths
- 3 random seeds

**Total: 45 experimental runs.**

## 4. Experimental Results

### Training Time

Full SDPA achieved the lowest average training time across the three tested context lengths.

FlexAttention did not consistently outperform the corresponding gather-based implementations. Its relative performance depended on the context length.

### Inference Latency

Full SDPA also achieved the lowest measured full-sequence inference latency across the tested context lengths.

The benchmark measures full-sequence forward-pass latency, not autoregressive token-by-token generation.

### Test Perplexity

The FlexAttention implementations produced matching test perplexity to their corresponding gather-based local and hybrid implementations in the recorded experiments.

The results demonstrate that different attention implementations can preserve similar language-modelling behaviour while having different computational performance.

### Attention Connections

At a context length of 512, the number of allowed causal query-key pairs per sequence was:

| Attention Type | Allowed Attention Pairs | Reduction Compared with Full Attention |
|---|---:|---:|
| Full | 131,328 | 0% |
| Local | 30,752 | 76.58% |
| Hybrid | 32,544 | 75.22% |

Although local and hybrid attention substantially reduce the number of allowed attention connections, this reduction did not translate into faster execution in the measured experiments.

### GPU Memory

The benchmark records total peak allocated CUDA memory during inference. This includes model, input, and temporary tensor allocations; it is not an isolated measurement of attention memory.

The measurements did not establish a consistent memory-efficiency advantage for the sparse implementations.

## 5. Key Observations

The main findings from this study are:

- Full SDPA was the fastest implementation in the tested experimental setup.
- Local and hybrid attention substantially reduced the number of allowed attention connections.
- FlexAttention preserved the measured test perplexity of the corresponding gather-based sparse implementations.
- FlexAttention did not consistently improve training time or inference latency.
- Reducing theoretical attention complexity does not automatically guarantee faster execution.

Actual performance depends on implementation details, kernel behaviour, indexing and padding overhead, sequence length, hardware, and software environment.

These findings are specific to the model, dataset, hardware, and configurations tested in this project. They should not be interpreted as a general ranking of attention mechanisms.

## 6. Project Structure

```text
Efficient-Attention-for-Long-Context-Language-Modeling/
│
├── README.md
│
└── efficient_attention_project/
    │
    ├── 01_config.py
    ├── 02_data.py
    ├── 03_attention.py
    ├── 04_model.py
    ├── 05_attention_flex.py
    ├── 06_model_flex.py
    ├── 07_train.py
    │
    ├── 0_file_order_to_run.txt
    ├── 1_test_attention.py
    ├── 2_test_flex_compatibility.py
    ├── 3_test_attention_flex.py
    ├── 4_test_model_flex.py
    ├── 5_experiment.py
    ├── 6_experiment_compare.py
    ├── 7_benchmark_sdpa_vs_flex.py
    ├── 8_benchmark_local_vs_flex_local.py
    ├── 9_benchmark_hybrid_vs_flex_hybrid.py
    ├── 10_pytorch_profiler.py
    ├── 11_plot_results.py
    │
    ├── analysis.md
    ├── CV_PROJECT_DESCRIPTION.md
    ├── EXPERIMENT_REPORT_TEMPLATE.md
    ├── VERIFICATION.md
    ├── requirements.txt
    │
    └── results/
```

The numbered Python files from `01_config.py` to `07_train.py` are modules imported by the experiment scripts. They should not be executed individually.

The numbered scripts from `1_test_attention.py` onwards contain tests, experiments, benchmarks, and plotting utilities.

## 7. Installation

Python 3.10 or newer is recommended.

Clone the repository:

```bash
git clone https://github.com/Sushil-ry/Efficient-Attention-for-Long-Context-Language-Modeling.git
cd Efficient-Attention-for-Long-Context-Language-Modeling/efficient_attention_project
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
source .venv/bin/activate
```

Install the dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**PyTorch requirement:** The FlexAttention implementation uses `torch.nn.attention.flex_attention`. Use a PyTorch version that provides this API (PyTorch 2.5 or newer) and install a build compatible with your CUDA environment. The `torch>=2.1.0` lower bound in the original requirements file should be updated to reflect this requirement.

The first run downloads the WikiText-2 dataset and GPT-2 tokenizer. Internet access is required for these downloads.

## 8. Running the Experiments

Run the following commands from inside the `efficient_attention_project` directory.

### A. Run a Smoke Test

A short smoke test checks whether the experiment pipeline executes:

```bash
python 6_experiment_compare.py --mode smoke
```

The smoke mode uses a shortened configuration and is intended for verification, not final reporting.

### B. Run the Complete Five-Configuration Comparison

```bash
python 6_experiment_compare.py --mode full --seq-lengths 128 256 512 --epochs 3 --batch-size 2 --seeds 42 123 2026
```

This runs all five attention configurations across the three context lengths and three random seeds.

The comparison CSV is saved by default to:

```text
results/compare_full/comparison.csv
```

The experiment also saves implementation-specific outputs and training histories.

**Note:** The complete FlexAttention comparison requires a compatible CUDA-enabled PyTorch environment and NVIDIA GPU.

### C. Generate Result Plots

```bash
python 11_plot_results.py --input results/compare_full/comparison.csv --output-dir results/compare_full/plots
```

The generated plots are saved in the specified output directory.

### D. Run Individual Tests

For example:

```bash
python 1_test_attention.py
python 2_test_flex_compatibility.py
python 3_test_attention_flex.py
python 4_test_model_flex.py
```

These scripts are useful for checking the attention implementations and FlexAttention compatibility before running the complete comparison.

## 9. Limitations

- WikiText-2 is the only dataset used.
- The Transformer is relatively small and trained from scratch.
- The maximum context length tested is 512 tokens.
- Experiments were conducted on one GPU and one software environment.
- Only three random seeds were used per configuration.
- Inference benchmarking measures full-sequence forward passes, not autoregressive generation with a KV cache.
- GPU memory measurements represent total peak allocated memory, not attention-only memory.
- Gather-based sparse attention introduces indexing and padding overhead.
- The experiments do not establish statistical significance or general performance across other models and hardware.

The project does not establish that one attention mechanism is universally better or suitable for production-scale language models.

## 10. Future Work

Possible extensions include:

- Testing longer context lengths, such as 1,024 and 2,048 tokens.
- Evaluating additional efficient attention mechanisms.
- Benchmarking autoregressive generation with KV caching.
- Improving memory profiling and measurement consistency.
- Evaluating the implementations on additional GPUs.
- Testing larger Transformer architectures and datasets.

---

**Technologies:** Python · PyTorch · Transformers · Hugging Face Datasets · CUDA · FlexAttention · NumPy · Pandas · Matplotlib
