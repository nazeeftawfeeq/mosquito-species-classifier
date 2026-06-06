"""
Generates all analysis plots for the CSE465 mosquito classification project.
Plots saved to results/figures/.

Run from MosquitoProject directory:
    python analysis/plot_results.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from config import RESULTS_DIR

FIG_DIR = RESULTS_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

CLASS_LABELS = [
    "Ae. albopictus", "Ae. aegypti", "Ae. jap/kor",
    "Anopheles", "Culiseta", "Culex",
]

BLUE  = "#2563eb"
RED   = "#dc2626"
GREEN = "#16a34a"


def plot_cm(exp_name: str, title: str, save_name: str) -> None:
    cm = np.load(RESULTS_DIR / "confusion_matrices" / f"{exp_name}_cm.npy")
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(
        cm_norm, annot=True, fmt=".2f", cmap="Blues",
        xticklabels=CLASS_LABELS, yticklabels=CLASS_LABELS,
        linewidths=0.5, ax=ax, vmin=0, vmax=1,
    )
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True", fontsize=12)
    ax.set_title(title, fontsize=13, fontweight="bold")
    plt.xticks(rotation=30, ha="right", fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    plt.tight_layout()
    out = FIG_DIR / save_name
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {out.name}")


def plot_curves(exp_name: str, title: str, save_prefix: str) -> None:
    with open(RESULTS_DIR / "history" / f"{exp_name}_history.json") as f:
        h = json.load(f)

    epochs = range(1, len(h["train_loss"]) + 1)

    # Loss
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, h["train_loss"], label="Train Loss", color=BLUE,  linewidth=2)
    ax.plot(epochs, h["val_loss"],   label="Val Loss",   color=RED,   linewidth=2, linestyle="--")
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Loss",  fontsize=12)
    ax.set_title(f"{title} — Loss Curves", fontsize=13, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out = FIG_DIR / f"{save_prefix}_loss.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {out.name}")

    # Accuracy
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, h["train_acc"], label="Train Acc", color=BLUE, linewidth=2)
    ax.plot(epochs, h["val_acc"],   label="Val Acc",   color=RED,  linewidth=2, linestyle="--")
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_title(f"{title} — Accuracy Curves", fontsize=13, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([max(0.4, min(h["train_acc"] + h["val_acc"]) - 0.05), 1.01])
    plt.tight_layout()
    out = FIG_DIR / f"{save_prefix}_acc.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {out.name}")


def plot_macro_f1_bar(models: list, f1s: list, title: str, save_name: str,
                      highlight_idx: int = -1) -> None:
    colors = [GREEN if i == highlight_idx else BLUE for i in range(len(models))]
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.barh(models, [f * 100 for f in f1s], color=colors, edgecolor="white")
    ax.set_xlabel("Macro F1 (%)", fontsize=12)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlim([50, 85])
    for bar, val in zip(bars, f1s):
        ax.text(bar.get_width() + 0.2, bar.get_y() + bar.get_height() / 2,
                f"{val*100:.1f}%", va="center", fontsize=9)
    ax.grid(True, axis="x", alpha=0.3)
    plt.tight_layout()
    out = FIG_DIR / save_name
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {out.name}")


if __name__ == "__main__":
    print("=== No-aug: ViT-Base (best no-aug model) ===")
    plot_cm(
        "vit_base_baseline_no_aug",
        "ViT-Base (No Augmentation) — Normalised Confusion Matrix",
        "cm_vit_no_aug.png",
    )
    plot_curves(
        "vit_base_baseline_no_aug",
        "ViT-Base (No Augmentation)",
        "curves_vit_no_aug",
    )

    print("\n=== Aug subset: Swin-Tiny (best Anoph recall in {DenseNet, Swin, ConvNeXT}) ===")
    plot_cm(
        "swin_tiny_baseline_aug",
        "Swin-Tiny (With Augmentation) — Normalised Confusion Matrix",
        "cm_swin_aug.png",
    )
    plot_curves(
        "swin_tiny_baseline_aug",
        "Swin-Tiny (With Augmentation)",
        "curves_swin_aug",
    )

    print("\n=== Ensemble: Focal DN121 + B + CE C (best overall) ===")
    plot_cm(
        "ensemble_focal_dn121_bc",
        "Best Ensemble (Focal DN121 + B + CE C) — Normalised Confusion Matrix",
        "cm_ensemble_best.png",
    )

    print("\n=== No-aug baseline F1 comparison bar chart ===")
    plot_macro_f1_bar(
        models=[
            "Custom CNN", "EfficientNet-B0", "BEiT-Base",
            "EfficientNet-B2", "ResNet-50", "DenseNet-121",
            "Swin-Tiny", "ConvNeXT-Tiny", "ViT-Base",
        ],
        f1s=[0.5751, 0.5962, 0.6267, 0.6404, 0.6599, 0.6624, 0.7231, 0.7397, 0.7483],
        title="Phase 1 No-Augmentation — Macro F1 by Model",
        save_name="bar_noaug_f1.png",
        highlight_idx=8,
    )

    print("\n=== Focal loss comparison bar chart ===")
    plot_macro_f1_bar(
        models=[
            "ResNet-50 CE", "ResNet-50 Focal",
            "ViT-Base CE", "ViT-Base Focal",
            "Swin-Tiny CE", "Swin-Tiny Focal",
            "DenseNet-121 CE", "DenseNet-121 Focal",
            "ConvNeXT CE", "ConvNeXT Focal",
        ],
        f1s=[0.7474, 0.7562, 0.7483, 0.7512, 0.7880, 0.7740, 0.7666, 0.7849, 0.7884, 0.7972],
        title="Phase 2 — CE vs Focal Loss Macro F1",
        save_name="bar_focal_f1.png",
        highlight_idx=-1,
    )

    print("\n=== Ensemble progression bar chart ===")
    plot_macro_f1_bar(
        models=[
            "Naive aug ensemble",
            "A+B+C (focal RN50)",
            "Baseline B'+C' (no strat.)",
            "CE DN121 + B + CE C",
            "B+C source-stratified",
            "Focal DN121 + B + Focal C",
            "Focal DN121 + B + CE C",
        ],
        f1s=[0.7891, 0.7968, 0.8005, 0.8020, 0.8084, 0.8014, 0.8122],
        title="Phase 3 — Ensemble Macro F1 Progression",
        save_name="bar_ensemble_f1.png",
        highlight_idx=6,
    )

    print(f"\nAll plots saved to {FIG_DIR}")
