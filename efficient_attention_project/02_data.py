"""WikiText-2 loading, tokenization, and fixed-length next-token examples."""
from torch.utils.data import Dataset, DataLoader
import torch
import config


class LanguageModelDataset(Dataset):
    """Pre-tokenized next-token examples."""

    def __init__(self, inputs: torch.Tensor, targets: torch.Tensor):
        if inputs.shape != targets.shape:
            raise ValueError("inputs and targets must have identical shapes")
        self.inputs = inputs
        self.targets = targets

    def __len__(self):
        return self.inputs.size(0)

    def __getitem__(self, index):
        return self.inputs[index], self.targets[index]


def tokenize_text_rows(texts, tokenizer):
    """Tokenize rows independently and insert EOS between non-empty rows.

    This keeps paragraph/article-line boundaries explicit instead of silently
    concatenating the last token of one text row with the first token of the next.
    """
    non_empty = [text.strip() for text in texts if text and text.strip()]
    encoded_rows = tokenizer(non_empty, add_special_tokens=False)["input_ids"]
    eos_id = tokenizer.eos_token_id
    token_stream = []
    for row_index, row_tokens in enumerate(encoded_rows):
        if row_index:
            if eos_id is not None:
                token_stream.append(eos_id)
        token_stream.extend(row_tokens)
    return token_stream


def load_corpus(tokenizer_name=config.TOKENIZER_NAME):
    """Download WikiText-2 and return its tokenizer and split token streams."""
    try:
        from datasets import load_dataset
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise ImportError(
            "Install project dependencies with `pip install -r requirements.txt`."
        ) from exc

    dataset = load_dataset(config.DATASET_NAME, config.DATASET_CONFIG)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    token_streams = {}
    for split in ("train", "validation", "test"):
        token_streams[split] = tokenize_text_rows(dataset[split]["text"], tokenizer)
        if not token_streams[split]:
            raise ValueError(f"The {split!r} split produced no tokens.")
    return tokenizer, token_streams


def create_sequences(token_ids, seq_length):
    """Create non-overlapping chunks with correctly shifted next-token targets."""
    if seq_length < 1:
        raise ValueError("seq_length must be positive")
    if len(token_ids) <= seq_length:
        raise ValueError(f"Need more than {seq_length} tokens; received {len(token_ids)}")
    tokens = torch.tensor(token_ids, dtype=torch.long)
    usable = ((len(tokens) - 1) // seq_length) * seq_length
    tokens = tokens[:usable + 1]
    x = tokens[:-1].reshape(-1, seq_length)
    y = tokens[1:].reshape(-1, seq_length)
    return x, y


def build_dataloaders(token_streams, seq_length, batch_size=config.BATCH_SIZE):
    """Build independent split loaders; only the training loader is shuffled."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    loaders = {}
    for split, ids in token_streams.items():
        x, y = create_sequences(ids, seq_length)
        # Do not discard the final partial batch: every available training
        # sequence should contribute to the experiment.
        loaders[split] = DataLoader(
            LanguageModelDataset(x, y), batch_size=batch_size,
            shuffle=(split == "train"), drop_last=False,
            num_workers=config.NUM_WORKERS,
        )
    return loaders
