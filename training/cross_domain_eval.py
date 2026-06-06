"""
cross_domain_eval.py — Ablation: cross-domain generalisation (4-class).

Professor's suggestion: remove Anopheles and Culiseta (HF-only classes),
then evaluate cross-domain generalisation in both directions:
  A: train on AMID,           test on HF  (Mosquito Alert)
  B: train on HF (Mosquito Alert), test on AMID

4 classes: aedes_albopictus, aedes_aegypti, aedes_japonicus_koreicus, culex
Model: ConvNeXT-Tiny + Focal Loss (γ=2.0) — Phase II best single model.

Run:
    python training/cross_domain_eval.py
"""

import sys
import json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, recall_score, accuracy_score
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torchvision.transforms as T

from config import (
    MANIFEST_CSV, DATA_224, CHECKPOINT_DIR, RESULTS_DIR,
    SEED, NUM_WORKERS, PIN_MEMORY,
    FOCAL_GAMMA, FOCAL_LR, FOCAL_EPOCHS, FOCAL_BATCH,
    IMAGENET_MEAN, IMAGENET_STD,
)

# ── 4-class setup ─────────────────────────────────────────────────────────────
CROSS_CLASSES = [
    "aedes_albopictus",
    "aedes_aegypti",
    "aedes_japonicus_koreicus",
    "culex",
]
CROSS_CLASS_TO_IDX = {c: i for i, c in enumerate(CROSS_CLASSES)}
EXCLUDED_CLASSES   = {"anopheles", "culiseta"}

CKPT_XD_A = CHECKPOINT_DIR / "cross_domain_amid_to_hf.pth"
CKPT_XD_B = CHECKPOINT_DIR / "cross_domain_hf_to_amid.pth"
VAL_FRAC   = 0.15

# ── Transforms ────────────────────────────────────────────────────────────────
_norm = T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)

train_transforms = T.Compose([
    T.RandomResizedCrop(224, scale=(0.7, 1.0)),
    T.RandomHorizontalFlip(),
    T.RandomVerticalFlip(),
    T.RandomRotation(30),
    T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),
    T.ToTensor(),
    _norm,
])

val_transforms = T.Compose([
    T.Resize(256),
    T.CenterCrop(224),
    T.ToTensor(),
    _norm,
])


# ── Data helpers ──────────────────────────────────────────────────────────────

def load_filtered_manifest():
    """Load manifest, drop OSL rows and the two excluded classes."""
    df = pd.read_csv(MANIFEST_CSV)
    df = df[df["split_set"] != "osl"]
    df = df[~df["label"].isin(EXCLUDED_CLASSES)].reset_index(drop=True)
    return df


def make_cross_domain_split(df, train_source):
    """
    Build train/val/test DataFrames for one cross-domain direction.
      train_source : 'amid' or 'hf'
      test          : all images from the opposite source
      val           : 15% of train_source, stratified by label
    """
    test_source = "hf" if train_source == "amid" else "amid"

    train_pool = df[df["source"] == train_source].copy()
    test_df    = df[df["source"] == test_source].copy()

    train_idx, val_idx = train_test_split(
        train_pool.index,
        test_size=VAL_FRAC,
        stratify=train_pool["label"],
        random_state=SEED,
    )
    train_df = train_pool.loc[train_idx].reset_index(drop=True)
    val_df   = train_pool.loc[val_idx].reset_index(drop=True)
    test_df  = test_df.reset_index(drop=True)

    return train_df, val_df, test_df


class CrossDomainDataset(Dataset):
    def __init__(self, df, transform=None):
        self.df        = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row   = self.df.iloc[idx]
        path  = DATA_224 / row["label"] / row["filename"]
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, CROSS_CLASS_TO_IDX[row["label"]]

    def make_sampler(self):
        counts  = self.df["label"].value_counts().to_dict()
        total   = len(self.df)
        weights = self.df["label"].map(lambda l: total / counts[l]).values
        return WeightedRandomSampler(
            torch.from_numpy(weights.astype(np.float64)),
            num_samples=len(weights),
            replacement=True,
        )


# ── Focal Loss ────────────────────────────────────────────────────────────────

class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, logits, targets):
        ce   = F.cross_entropy(logits, targets, reduction="none")
        pt   = torch.exp(-ce)
        return (((1 - pt) ** self.gamma) * ce).mean()


# ── Training helpers ──────────────────────────────────────────────────────────

def train_one_epoch(model, loader, criterion, optimizer, scaler, device):
    model.train()
    total_loss = 0.0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        with torch.amp.autocast(device_type="cuda"):
            loss = criterion(model(images), labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item() * images.size(0)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    for images, labels in loader:
        preds = model(images.to(device)).argmax(dim=1).cpu()
        all_preds.append(preds)
        all_labels.append(labels)
    preds  = torch.cat(all_preds).numpy()
    labels = torch.cat(all_labels).numpy()
    f1      = f1_score(labels, preds, average="macro", zero_division=0)
    acc     = accuracy_score(labels, preds)
    recall  = recall_score(labels, preds, average=None,
                            labels=list(range(len(CROSS_CLASSES))), zero_division=0)
    return f1, acc, recall


# ── Train one direction ───────────────────────────────────────────────────────

def train_direction(direction_name, train_df, val_df, test_df, ckpt_path, device):
    sep = "=" * 55
    print(f"\n{sep}")
    print(f"  Direction : {direction_name}")
    print(f"  Train: {len(train_df):,}  Val: {len(val_df):,}  Test: {len(test_df):,}")
    print(sep)

    train_ds = CrossDomainDataset(train_df, transform=train_transforms)
    val_ds   = CrossDomainDataset(val_df,   transform=val_transforms)
    test_ds  = CrossDomainDataset(test_df,  transform=val_transforms)

    train_loader = DataLoader(train_ds, batch_size=FOCAL_BATCH,
                              sampler=train_ds.make_sampler(),
                              num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)
    val_loader   = DataLoader(val_ds,  batch_size=FOCAL_BATCH, shuffle=False,
                              num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)
    test_loader  = DataLoader(test_ds, batch_size=FOCAL_BATCH, shuffle=False,
                              num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)

    model     = timm.create_model("convnext_tiny", pretrained=True,
                                   num_classes=len(CROSS_CLASSES)).to(device)
    criterion = FocalLoss(gamma=FOCAL_GAMMA)
    optimizer = torch.optim.AdamW(model.parameters(), lr=FOCAL_LR, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=FOCAL_EPOCHS)
    scaler    = torch.amp.GradScaler()

    best_f1, best_epoch = 0.0, 0
    history = []

    for epoch in range(1, FOCAL_EPOCHS + 1):
        train_loss          = train_one_epoch(model, train_loader, criterion,
                                              optimizer, scaler, device)
        val_f1, val_acc, _  = evaluate(model, val_loader, device)
        scheduler.step()

        history.append({
            "epoch":      epoch,
            "train_loss": round(train_loss, 4),
            "val_f1":     round(val_f1,     4),
            "val_acc":    round(val_acc,     4),
        })

        if val_f1 > best_f1:
            best_f1    = val_f1
            best_epoch = epoch
            torch.save(model.state_dict(), ckpt_path)

        if epoch % 10 == 0 or epoch == 1:
            print(f"  Ep {epoch:3d}/{FOCAL_EPOCHS}  "
                  f"loss={train_loss:.4f}  "
                  f"val_F1={100*val_f1:.1f}%  "
                  f"val_acc={100*val_acc:.1f}%")

    print(f"\n  Best val F1: {100*best_f1:.1f}% @ epoch {best_epoch}")

    # ── Evaluate on held-out source ───────────────────────────────────────────
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    test_f1, test_acc, test_recall = evaluate(model, test_loader, device)

    print(f"\n  Test results ({direction_name}):")
    print(f"    Macro F1 : {100*test_f1:.1f}%")
    print(f"    Accuracy : {100*test_acc:.1f}%")
    print(f"  Per-class recall:")
    for cls, r in zip(CROSS_CLASSES, test_recall):
        print(f"    {cls:<35} {100*r:.1f}%")

    return {
        "direction":        direction_name,
        "n_train":          len(train_df),
        "n_val":            len(val_df),
        "n_test":           len(test_df),
        "best_val_f1":      round(float(best_f1),  4),
        "best_epoch":       best_epoch,
        "test_f1":          round(float(test_f1),  4),
        "test_acc":         round(float(test_acc), 4),
        "per_class_recall": {
            cls: round(float(r), 4)
            for cls, r in zip(CROSS_CLASSES, test_recall)
        },
        "history": history,
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def run():
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"4 classes: {CROSS_CLASSES}")
    print(f"Excluded : {sorted(EXCLUDED_CLASSES)}\n")

    df = load_filtered_manifest()
    print(f"Filtered dataset: {len(df):,} images")
    print(df.groupby(["label", "source"]).size().unstack(fill_value=0).to_string())
    print()

    all_results = []

    # Direction A: train AMID → test HF
    tr_a, val_a, te_a = make_cross_domain_split(df, train_source="amid")
    all_results.append(
        train_direction("AMID → HF", tr_a, val_a, te_a, CKPT_XD_A, device)
    )

    # Direction B: train HF → test AMID
    tr_b, val_b, te_b = make_cross_domain_split(df, train_source="hf")
    all_results.append(
        train_direction("HF → AMID", tr_b, val_b, te_b, CKPT_XD_B, device)
    )

    # ── Summary ───────────────────────────────────────────────────────────────
    sep = "=" * 55
    print(f"\n{sep}")
    print("  CROSS-DOMAIN EVALUATION SUMMARY")
    print(sep)
    print(f"  {'Direction':<20} {'Test F1':>8}  {'Test Acc':>9}")
    print(f"  {'-'*42}")
    for r in all_results:
        print(f"  {r['direction']:<20} {100*r['test_f1']:8.1f}%  {100*r['test_acc']:9.1f}%")
    print(sep)

    out_path = RESULTS_DIR / "metrics" / "cross_domain_eval.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    run()
