"""Experiment defaults. Override most settings from the command line."""
import torch

DATASET_NAME = "Salesforce/wikitext"
DATASET_CONFIG = "wikitext-2-raw-v1"
TOKENIZER_NAME = "gpt2"

SEQ_LENGTHS = [128, 256, 512]
BATCH_SIZE = 2
D_MODEL = 128
NUM_HEADS = 4
NUM_LAYERS = 2
FFN_MULTIPLIER = 4
LOCAL_WINDOW = 64
GLOBAL_STRIDE = 64
EPOCHS = 3
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 0.01
MAX_TRAIN_BATCHES = None
MAX_EVAL_BATCHES = None
SEED = 42
NUM_WORKERS = 0


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
