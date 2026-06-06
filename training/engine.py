"""
engine.py – shared training loop, evaluation, and results persistence.
Imported by every training script; never run directly.
"""

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import CLASSES, IDX_TO_CLASS, RESULTS_DIR


# ─── Single epoch ─────────────────────────────────────────────────────────────

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    scaler: GradScaler,
    device: torch.device,
) -> Tuple[float, float]:
    model.train()
    total_loss = total_correct = total_samples = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)

        with autocast("cuda"):
            logits = model(images)
            loss   = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        preds = logits.argmax(dim=1)
        total_loss    += loss.item() * images.size(0)
        total_correct += (preds == labels).sum().item()
        total_samples += images.size(0)

    return total_loss / total_samples, total_correct / total_samples


# ─── Quick validation ─────────────────────────────────────────────────────────

def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    model.eval()
    total_loss = total_correct = total_samples = 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            with autocast("cuda"):
                logits = model(images)
                loss   = criterion(logits, labels)

            preds = logits.argmax(dim=1)
            total_loss    += loss.item() * images.size(0)
            total_correct += (preds == labels).sum().item()
            total_samples += images.size(0)

    return total_loss / total_samples, total_correct / total_samples


# ─── Full evaluation (test set) ───────────────────────────────────────────────

def full_evaluate(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    classes: List[str] = CLASSES,
    test_df=None,           # DataFrame with 'source' column for per-domain acc
    avg_epoch_time_s: float = 0.0,
    total_train_time_s: float = 0.0,
    best_epoch: int = 0,
    best_val_acc: float = 0.0,
    exp_name: str = "",
) -> Tuple[Dict, np.ndarray]:
    model.eval()
    all_preds  = []
    all_labels = []
    all_sources = []

    with torch.no_grad():
        for batch in test_loader:
            if len(batch) == 3:
                images, labels, sources = batch
            else:
                images, labels = batch
                sources = ["unknown"] * images.size(0)

            images, labels = images.to(device), labels.to(device)
            with autocast("cuda"):
                logits = model(images)
            preds = logits.argmax(dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_sources.extend(sources if isinstance(sources, list) else sources)

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)

    # Per-class metrics
    per_class_p = precision_score(all_labels, all_preds, average=None, zero_division=0, labels=list(range(len(classes))))
    per_class_r = recall_score(   all_labels, all_preds, average=None, zero_division=0, labels=list(range(len(classes))))
    per_class_f = f1_score(       all_labels, all_preds, average=None, zero_division=0, labels=list(range(len(classes))))

    # Per-source accuracy (if source info available)
    per_source_acc = {}
    if test_df is not None and "source" in test_df.columns:
        src_arr = test_df["source"].values
        for src in ["hf", "amid"]:
            mask = src_arr == src
            if mask.sum() > 0:
                per_source_acc[src] = float((all_preds[mask] == all_labels[mask]).mean())
    elif all_sources and all_sources[0] != "unknown":
        src_arr = np.array(all_sources)
        for src in ["hf", "amid"]:
            mask = src_arr == src
            if mask.sum() > 0:
                per_source_acc[src] = float((all_preds[mask] == all_labels[mask]).mean())

    # Model size
    n_params    = sum(p.numel() for p in model.parameters())
    size_mb     = sum(p.numel() * p.element_size() for p in model.parameters()) / 1e6

    cm = confusion_matrix(all_labels, all_preds, labels=list(range(len(classes))))

    # Bootstrap CIs — printed here, stored in metrics JSON
    ci = bootstrap_confidence_intervals(all_labels, all_preds, classes)
    print("\n  Per-class recall with 95% CI:")
    for i, cls in enumerate(classes):
        lo, hi = ci[cls]
        if lo is None:
            print(f"    {cls:<35} {per_class_r[i]:.4f}  (CI: n/a)")
        else:
            print(f"    {cls:<35} {per_class_r[i]:.4f}  (95% CI: {lo:.3f} – {hi:.3f})")

    metrics = {
        "exp_name":            exp_name,
        "accuracy":            float(accuracy_score(all_labels, all_preds)),
        "precision_macro":     float(precision_score(all_labels, all_preds, average="macro", zero_division=0)),
        "recall_macro":        float(recall_score(   all_labels, all_preds, average="macro", zero_division=0)),
        "f1_macro":            float(f1_score(       all_labels, all_preds, average="macro", zero_division=0)),
        "per_class_precision": {classes[i]: float(per_class_p[i]) for i in range(len(classes))},
        "per_class_recall":    {classes[i]: float(per_class_r[i]) for i in range(len(classes))},
        "per_class_f1":        {classes[i]: float(per_class_f[i]) for i in range(len(classes))},
        "per_class_recall_ci":  ci,
        "per_source_accuracy": per_source_acc,
        "model_params":        n_params,
        "model_size_mb":       round(size_mb, 2),
        "avg_epoch_time_s":    round(avg_epoch_time_s, 2),
        "total_train_time_s":  round(total_train_time_s, 2),
        "best_epoch":          best_epoch,
        "best_val_acc":        round(best_val_acc, 4),
    }

    return metrics, cm


# ─── Early stopping ──────────────────────────────────────────────────────────

class EarlyStopping:
    """Stops training when val_acc hasn't improved for `patience` epochs."""

    def __init__(self, patience: int = 15):
        self.patience = patience
        self._best   = 0.0
        self._wait   = 0

    def step(self, val_acc: float) -> bool:
        """Call after each epoch. Returns True if training should stop."""
        if val_acc > self._best:
            self._best = val_acc
            self._wait = 0
        else:
            self._wait += 1
        return self._wait >= self.patience


# ─── Bootstrap confidence intervals ──────────────────────────────────────────

def bootstrap_confidence_intervals(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: List[str],
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> Dict:
    """
    95% bootstrap CI for per-class recall.
    Resamples only within each class's true-positive pool.
    Returns {class_name: [lower, upper]} or [None, None] if n < 5.
    """
    rng = np.random.default_rng(seed)
    ci = {}
    for i, cls in enumerate(classes):
        idx = np.where(y_true == i)[0]
        if len(idx) < 5:
            ci[cls] = [None, None]
            continue
        recalls = []
        for _ in range(n_bootstrap):
            sample = rng.choice(idx, size=len(idx), replace=True)
            recalls.append((y_pred[sample] == i).mean())
        recalls = np.array(recalls)
        ci[cls] = [float(np.percentile(recalls, 2.5)),
                   float(np.percentile(recalls, 97.5))]
    return ci


# ─── Persist results ──────────────────────────────────────────────────────────

def save_results(
    exp_name: str,
    history: Dict[str, List[float]],
    metrics: Dict,
    cm: np.ndarray,
    results_dir: Path = RESULTS_DIR,
) -> None:
    metrics_path = results_dir / "metrics"  / f"{exp_name}_metrics.json"
    history_path = results_dir / "history"  / f"{exp_name}_history.json"
    cm_path      = results_dir / "confusion_matrices" / f"{exp_name}_cm.npy"

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.parent.mkdir(parents=True, exist_ok=True)
    cm_path.parent.mkdir(parents=True, exist_ok=True)

    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)
    np.save(cm_path, cm)

    print(f"[engine] Saved results for '{exp_name}'")
    print(f"  metrics  -> {metrics_path}")
    print(f"  history  -> {history_path}")
    print(f"  conf mat -> {cm_path}")
