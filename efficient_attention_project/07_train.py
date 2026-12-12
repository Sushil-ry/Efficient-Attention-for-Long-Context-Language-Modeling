"""Training, token-weighted evaluation, and runtime/memory measurements."""
import math
import time
import torch
import torch.nn as nn
import config


def evaluate(model, loader, device, max_batches=None):
    """Evaluate token-weighted cross-entropy and perplexity."""
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    total_loss, total_tokens = 0.0, 0
    with torch.inference_mode():
        for batch_idx, (inputs, targets) in enumerate(loader):
            if max_batches is not None and batch_idx >= max_batches:
                break
            inputs, targets = inputs.to(device), targets.to(device)
            logits = model(inputs)
            total_loss += criterion(
                logits.reshape(-1, logits.size(-1)), targets.reshape(-1)
            ).item()
            total_tokens += targets.numel()
    if not total_tokens:
        raise RuntimeError("Evaluation processed zero tokens; check loader/batch limits.")
    loss = total_loss / total_tokens
    return {"loss": loss, "perplexity": math.exp(loss), "tokens": total_tokens}


def train_model(model, train_loader, val_loader, device, epochs=config.EPOCHS,
                lr=config.LEARNING_RATE, max_train_batches=config.MAX_TRAIN_BATCHES,
                max_eval_batches=config.MAX_EVAL_BATCHES):
    """Train one model and return epoch history."""
    if epochs < 1:
        raise ValueError("epochs must be positive")
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=config.WEIGHT_DECAY
    )
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        total_loss, total_tokens, total_batches = 0.0, 0, 0
        for batch_idx, (inputs, targets) in enumerate(train_loader):
            if max_train_batches is not None and batch_idx >= max_train_batches:
                break
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = criterion(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            n_tokens = targets.numel()
            total_loss += loss.item() * n_tokens
            total_tokens += n_tokens
            total_batches += 1
            if (batch_idx + 1) % 10 == 0:
                print(
                    f"Epoch {epoch}/{epochs} | "
                    f"Processed batches: {batch_idx + 1}/"
                    f"{max_train_batches if max_train_batches is not None else len(train_loader)}",
                    flush=True
                    )
        if not total_tokens:
            raise RuntimeError("Training processed zero tokens; lower batch size or adjust data.")
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
        val = evaluate(model, val_loader, device, max_eval_batches)
        record = {
            "epoch": epoch,
            "train_loss": total_loss / total_tokens,
            "validation_loss": val["loss"],
            "validation_perplexity": val["perplexity"],
            "validation_tokens": val["tokens"],
            "epoch_seconds": elapsed,
            "train_tokens": total_tokens,
            "train_batches": total_batches,
        }
        history.append(record)
        print(
            f"Epoch {epoch}/{epochs} | train loss {record['train_loss']:.4f} | "
            f"val ppl {val['perplexity']:.2f} | {elapsed:.1f}s"
        )
    return history


def benchmark_inference(model, input_ids, device, warmup=5, repeats=20):
    """Measure full-sequence forward latency for a fixed batch (not token decoding)."""
    if warmup < 0 or repeats < 1:
        raise ValueError("warmup must be non-negative and repeats must be positive")
    model.eval()
    x = input_ids.to(device)
    with torch.inference_mode():
        for _ in range(warmup):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        for _ in range(repeats):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = (time.perf_counter() - start) / repeats
    peak_mb = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        if device.type == "cuda" else None
    )
    token_count = x.numel()
    return {
        "inference_ms_per_batch": elapsed * 1000,
        "inference_tokens_per_second": token_count / elapsed,
        "peak_cuda_memory_mb": peak_mb,
    }
