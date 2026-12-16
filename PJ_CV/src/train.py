"""Цикл обучения и метрики."""

from __future__ import annotations

import copy
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
)
from torch.utils.data import DataLoader

from .config import CLASS_NAMES, LR, MAX_EPOCHS, NUM_WORKERS, PATIENCE, WEIGHT_DECAY
from .dataset import (
    PlanktonDataset,
    make_weighted_sampler,
    set_seed,
)
from .models import build_model, trainable_params


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@torch.no_grad()
def evaluate(model, loader, device, criterion=None):
    model.eval()
    all_y, all_p = [], []
    total_loss, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        if criterion is not None:
            loss = criterion(logits, y)
            total_loss += float(loss.item()) * y.size(0)
            n += y.size(0)
        pred = logits.argmax(dim=1)
        all_y.append(y.cpu().numpy())
        all_p.append(pred.cpu().numpy())

    y_true = np.concatenate(all_y)
    y_pred = np.concatenate(all_p)
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "val_loss": float(total_loss / max(n, 1)) if criterion is not None else None,
        "y_true": y_true.tolist(),
        "y_pred": y_pred.tolist(),
        "report": classification_report(
            y_true,
            y_pred,
            target_names=CLASS_NAMES,
            zero_division=0,
            output_dict=True,
        ),
    }
    return metrics


def train_one_experiment(
    model_name: str,
    paths_train,
    y_train,
    paths_val,
    y_val,
    paths_test,
    y_test,
    batch_size: int = 16,
    use_aug: bool = True,
    apply_filters: bool = True,
    max_epochs: int = MAX_EPOCHS,
    patience: int = PATIENCE,
    lr: float = LR,
    seed: int = 42,
    verbose: bool = True,
) -> dict[str, Any]:
    set_seed(seed)
    device = get_device()
    for_pretrained = model_name.startswith("resnet18")

    train_ds = PlanktonDataset(
        paths_train,
        y_train,
        train=True,
        use_aug=use_aug,
        apply_filters=apply_filters,
        for_pretrained=for_pretrained,
    )
    val_ds = PlanktonDataset(
        paths_val,
        y_val,
        train=False,
        use_aug=False,
        apply_filters=apply_filters,
        for_pretrained=for_pretrained,
    )
    test_ds = PlanktonDataset(
        paths_test,
        y_test,
        train=False,
        use_aug=False,
        apply_filters=apply_filters,
        for_pretrained=for_pretrained,
    )

    # Важно: не дублируем балансировку (sampler + сильные веса) —
    # на малом датасете это уводит scratch в коллапс на minority.
    # Берём WeightedRandomSampler + обычный CE без class-weight.
    sampler = make_weighted_sampler(y_train)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=NUM_WORKERS,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=NUM_WORKERS
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, num_workers=NUM_WORKERS
    )

    model = build_model(model_name).to(device)
    criterion = nn.CrossEntropyLoss()

    # для head — можно чуть выше lr; для full — ниже, чтобы не сбить pretrained
    if model_name.endswith("_full"):
        opt_lr = lr * 0.1
    elif model_name.endswith("_partial"):
        opt_lr = lr * 0.3
    else:
        opt_lr = lr

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=opt_lr,
        weight_decay=WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3
    )

    best_score = -1.0
    best_state = None
    best_epoch = 0
    wait = 0
    history = []
    t0 = time.time()

    for epoch in range(1, max_epochs + 1):
        model.train()
        running_loss, n_seen = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * y.size(0)
            n_seen += y.size(0)

        train_loss = running_loss / max(n_seen, 1)
        val_m = evaluate(model, val_loader, device, criterion)
        score = val_m["macro_f1"]
        scheduler.step(score)

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_m["val_loss"],
                "val_macro_f1": score,
                "val_balanced_acc": val_m["balanced_accuracy"],
                "val_acc": val_m["accuracy"],
            }
        )
        if verbose:
            print(
                f"[{model_name}|bs={batch_size}|aug={use_aug}] "
                f"ep {epoch:02d} train_loss={train_loss:.3f} "
                f"val_f1={score:.3f} bal_acc={val_m['balanced_accuracy']:.3f}"
            )

        if score > best_score + 1e-4:
            best_score = score
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                if verbose:
                    print(f"  early stop at epoch {epoch}, best={best_epoch}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    val_best = evaluate(model, val_loader, device, criterion)
    test_m = evaluate(model, test_loader, device, criterion)
    elapsed = time.time() - t0

    # убираем длинные массивы из val в итог, оставляем в test
    val_clean = {k: v for k, v in val_best.items() if k not in ("y_true", "y_pred")}
    test_clean = {k: v for k, v in test_m.items() if k not in ("y_true", "y_pred")}

    return {
        "model": model_name,
        "batch_size": batch_size,
        "use_aug": use_aug,
        "apply_filters": apply_filters,
        "device": str(device),
        "trainable_params": trainable_params(model),
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "elapsed_sec": round(elapsed, 1),
        "opt_lr": opt_lr,
        "history": history,
        "val": val_clean,
        "test": test_clean,
        "test_y_true": test_m["y_true"],
        "test_y_pred": test_m["y_pred"],
    }
