"""
Temporary results viewer — loads saved JSON/npy files and displays everything.
No training. Run from the MosquitoProject root.

Usage:
    python view_results.py
    python view_results.py efficientnet_b0_aug efficientnet_b0_no_aug
"""

import sys
import json
import glob
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")          # headless-safe; swap to "TkAgg" if you want pop-up windows
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parent
METRICS_DIR = ROOT / "results" / "metrics"
HISTORY_DIR = ROOT / "results" / "history"
CM_DIR      = ROOT / "results" / "confusion_matrices"
OUT_DIR     = ROOT / "results" / "overview"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = [
    "aedes_albopictus",
    "aedes_aegypti",
    "aedes_japonicus_koreicus",
    "anopheles",
    "culiseta",
    "culex",
]
SHORT = {
    "aedes_albopictus":          "albopictus",
    "aedes_aegypti":             "aegypti",
    "aedes_japonicus_koreicus":  "japonicus",
    "anopheles":                 "anopheles ⚠",
    "culiseta":                  "culiseta",
    "culex":                     "culex",
}

# ─── Helpers ──────────────────────────────────────────────────────────────────

def load(exp_name: str):
    mf = METRICS_DIR / f"{exp_name}_metrics.json"
    hf = HISTORY_DIR / f"{exp_name}_history.json"
    cf = CM_DIR      / f"{exp_name}_cm.npy"
    if not mf.exists():
        return None, None, None
    m = json.loads(mf.read_text())
    h = json.loads(hf.read_text()) if hf.exists() else None
    c = np.load(cf)               if cf.exists() else None
    return m, h, c


def discover_experiments():
    paths = sorted(METRICS_DIR.glob("*_metrics.json"))
    return [p.stem.replace("_metrics", "") for p in paths]


def fmt(v, pct=True):
    if v is None:
        return "  —  "
    return f"{v*100:5.1f}%" if pct else f"{v:.4f}"


def fmt_time(s):
    if s is None or s == 0:
        return "  —  "
    m, sec = divmod(int(s), 60)
    return f"{m}m {sec:02d}s" if m else f"{sec}s"


def color_val(val, lo=0.0, hi=1.0):
    """ANSI colour: red below lo, green above hi, yellow in between."""
    if val is None:
        return ""
    if val < lo:
        return "\033[91m"   # red
    if val >= hi:
        return "\033[92m"   # green
    return "\033[93m"       # yellow

RESET = "\033[0m"

# ─── 1. Summary table ─────────────────────────────────────────────────────────

def print_summary(experiments):
    print("\n" + "="*110)
    print("  RESULTS SUMMARY")
    print("="*110)
    header = (
        f"{'Experiment':<35} {'Acc':>7} {'P-mac':>7} {'R-mac':>7} {'F1-mac':>7} "
        f"{'Anom.R':>7} {'Size':>8} {'Ep.Time':>9} {'Train':>9} {'BestEp':>7}"
    )
    print(header)
    print("-"*110)

    for exp in experiments:
        m, _, _ = load(exp)
        if m is None:
            print(f"  {exp:<33}  (no results file)")
            continue
        ano_r = m["per_class_recall"].get("anopheles")
        c = color_val(ano_r, lo=0.05, hi=0.40)
        print(
            f"  {exp:<33} "
            f"{fmt(m['accuracy']):>7} "
            f"{fmt(m['precision_macro']):>7} "
            f"{fmt(m['recall_macro']):>7} "
            f"{fmt(m['f1_macro']):>7} "
            f"{c}{fmt(ano_r):>7}{RESET} "
            f"{m.get('model_size_mb', 0):>6.1f}MB "
            f"{fmt_time(m.get('avg_epoch_time_s')):>9} "
            f"{fmt_time(m.get('total_train_time_s')):>9} "
            f"{m.get('best_epoch', '—'):>7}"
        )
    print("="*110)


# ─── 2. Per-class table ───────────────────────────────────────────────────────

def print_per_class(experiments):
    print("\n" + "="*100)
    print("  PER-CLASS METRICS  (P = precision, R = recall, F1 = F1-score)")
    print("="*100)

    col_w = max(len(e) for e in experiments) + 2

    # Header
    row = f"{'Class':<28}"
    for exp in experiments:
        label = exp[:col_w-2]
        row += f"{'P':>5} {'R':>5} {'F1':>5}  ".rjust(col_w)
    print(row)
    print("-"*100)

    for cls in CLASSES:
        row = f"{SHORT.get(cls, cls):<28}"
        for exp in experiments:
            m, _, _ = load(exp)
            if m is None:
                row += " " * col_w
                continue
            p  = m["per_class_precision"].get(cls, 0)
            r  = m["per_class_recall"].get(cls, 0)
            f1 = m["per_class_f1"].get(cls, 0)
            c = color_val(r, lo=0.10, hi=0.50) if cls == "anopheles" else ""
            rst = RESET if c else ""
            row += f"{c}{p*100:5.1f} {r*100:5.1f} {f1*100:5.1f}{rst}  "
        print(row)

    # Per-source accuracy
    print("-"*100)
    for src in ["hf", "amid"]:
        row = f"{'Source acc (' + src + ')':<28}"
        for exp in experiments:
            m, _, _ = load(exp)
            if m is None:
                row += " " * 20
                continue
            v = m.get("per_source_accuracy", {}).get(src)
            cell = f"{v*100:5.1f}%" if v is not None else "  —  "
            row += f"{'':>5} {cell:>5} {'':>5}  "
        print(row)
    print("="*100)


# ─── 3. Training curves ───────────────────────────────────────────────────────

def plot_training_curves(experiments):
    valid = [(e, *load(e)) for e in experiments]
    valid = [(e, m, h, c) for e, m, h, c in valid if h is not None]
    if not valid:
        print("  No history files found — skipping training curves.")
        return

    n = len(valid)
    fig, axes = plt.subplots(n, 2, figsize=(14, 4 * n), squeeze=False)
    fig.suptitle("Training Curves", fontsize=14, fontweight="bold")

    for row, (exp, m, h, _) in enumerate(valid):
        epochs = range(1, len(h["train_loss"]) + 1)

        # Loss
        ax = axes[row][0]
        ax.plot(epochs, h["train_loss"], label="train loss", color="#2196F3")
        ax.plot(epochs, h["val_loss"],   label="val loss",   color="#F44336")
        ax.set_title(f"{exp} — Loss")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # Accuracy
        ax = axes[row][1]
        ax.plot(epochs, [v*100 for v in h["train_acc"]], label="train acc", color="#2196F3")
        ax.plot(epochs, [v*100 for v in h["val_acc"]],   label="val acc",   color="#F44336")
        best_ep = m.get("best_epoch", 0)
        if best_ep:
            ax.axvline(best_ep, color="gray", linestyle="--", linewidth=1, label=f"best (ep {best_ep})")
        ax.set_title(f"{exp} — Accuracy")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Accuracy (%)")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 102)

    plt.tight_layout()
    out = OUT_DIR / "training_curves.png"
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  [saved] {out}")


# ─── 4. Confusion matrices ────────────────────────────────────────────────────

def plot_confusion_matrices(experiments):
    valid = [(e, *load(e)) for e in experiments]
    valid = [(e, m, h, c) for e, m, h, c in valid if c is not None]
    if not valid:
        print("  No confusion matrix files found — skipping.")
        return

    short_labels = [SHORT.get(cls, cls) for cls in CLASSES]
    cmap = LinearSegmentedColormap.from_list("wg", ["white", "#1565C0"])

    n = len(valid)
    cols = min(n, 3)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(7 * cols, 6 * rows), squeeze=False)
    fig.suptitle("Confusion Matrices (normalised by true class)", fontsize=14, fontweight="bold")

    for idx, (exp, m, _, cm) in enumerate(valid):
        ax = axes[idx // cols][idx % cols]
        cm_norm = cm.astype(float)
        row_sums = cm_norm.sum(axis=1, keepdims=True)
        cm_norm = np.divide(cm_norm, row_sums, where=row_sums != 0)

        im = ax.imshow(cm_norm, vmin=0, vmax=1, cmap=cmap, aspect="auto")
        ax.set_xticks(range(len(CLASSES)))
        ax.set_yticks(range(len(CLASSES)))
        ax.set_xticklabels(short_labels, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(short_labels, fontsize=8)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"{exp}\nacc={m['accuracy']*100:.1f}%  F1={m['f1_macro']*100:.1f}%", fontsize=9)

        for i in range(len(CLASSES)):
            for j in range(len(CLASSES)):
                val = cm_norm[i, j]
                txt = f"{val:.2f}"
                color = "white" if val > 0.55 else "black"
                ax.text(j, i, txt, ha="center", va="center", fontsize=7, color=color)

        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # hide empty axes
    for idx in range(len(valid), rows * cols):
        axes[idx // cols][idx % cols].set_visible(False)

    plt.tight_layout()
    out = OUT_DIR / "confusion_matrices.png"
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  [saved] {out}")


# ─── 5. Per-class recall bar chart ───────────────────────────────────────────

def plot_per_class_recall(experiments):
    valid = [(e, load(e)[0]) for e in experiments]
    valid = [(e, m) for e, m in valid if m is not None]
    if not valid:
        return

    x = np.arange(len(CLASSES))
    width = 0.8 / len(valid)
    colors = plt.cm.tab10(np.linspace(0, 0.9, len(valid)))

    fig, ax = plt.subplots(figsize=(13, 5))
    for i, (exp, m) in enumerate(valid):
        recalls = [m["per_class_recall"].get(cls, 0) * 100 for cls in CLASSES]
        bars = ax.bar(x + i * width - 0.4 + width/2, recalls, width, label=exp, color=colors[i], alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels([SHORT.get(c, c) for c in CLASSES], rotation=20, ha="right")
    ax.set_ylabel("Recall (%)")
    ax.set_title("Per-Class Recall Across Experiments")
    ax.legend(fontsize=8, bbox_to_anchor=(1, 1), loc="upper left")
    ax.set_ylim(0, 110)
    ax.axhline(50, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.grid(axis="y", alpha=0.3)

    # highlight anopheles column
    ano_idx = CLASSES.index("anopheles")
    ax.axvspan(ano_idx - 0.45, ano_idx + 0.45, color="red", alpha=0.05)

    plt.tight_layout()
    out = OUT_DIR / "per_class_recall.png"
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  [saved] {out}")


# ─── 6. Aug vs No-Aug comparison ─────────────────────────────────────────────

def plot_aug_comparison(experiments):
    aug_exps = [e for e in experiments if "_aug" in e or "_no_aug" in e]
    if len(aug_exps) < 2:
        return

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    fig.suptitle("Augmentation Ablation — EfficientNet-B0", fontsize=13, fontweight="bold")

    colors = {"no_aug": "#78909C", "aug": "#1E88E5"}
    for exp in aug_exps:
        m, h, _ = load(exp)
        if h is None:
            continue
        key = "no_aug" if "no_aug" in exp else "aug"
        label = "No Augmentation" if key == "no_aug" else "With Augmentation"
        epochs = range(1, len(h["train_acc"]) + 1)

        axes[0].plot(epochs, [v*100 for v in h["val_loss"]],
                     label=label, color=colors[key])
        axes[1].plot(epochs, [v*100 for v in h["val_acc"]],
                     label=label, color=colors[key])

    axes[0].set_title("Validation Loss")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")
    axes[0].legend(); axes[0].grid(True, alpha=0.3)

    axes[1].set_title("Validation Accuracy (%)")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Accuracy (%)")
    axes[1].legend(); axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    out = OUT_DIR / "aug_comparison.png"
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  [saved] {out}")


# ─── main ─────────────────────────────────────────────────────────────────────

def main():
    if len(sys.argv) > 1:
        experiments = sys.argv[1:]
    else:
        experiments = discover_experiments()

    if not experiments:
        print("No results found in results/metrics/")
        return

    print(f"\nLoaded experiments: {experiments}")

    print_summary(experiments)
    print_per_class(experiments)

    print("\nGenerating plots...")
    plot_training_curves(experiments)
    plot_confusion_matrices(experiments)
    plot_per_class_recall(experiments)
    plot_aug_comparison(experiments)

    print(f"\nAll plots saved to: {OUT_DIR}")
    print("Open the PNGs in your file explorer or VS Code image viewer.\n")


if __name__ == "__main__":
    main()
