"""
Model 2C — Swin-Tiny + Focal Loss (Novelty 1).
Aug transforms only, mode='class' sampler, FOCAL_EPOCHS=50.

Two independent imbalance mechanisms:
  - Sampler (mode='class'): data-level balancing — equal class frequency per batch
  - FocalLoss (gamma only, no alpha): gradient-level — suppresses easy samples,
    amplifies hard ones regardless of class

Run:
    python training/train_focal_swin.py
"""

import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import timm
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.amp import GradScaler
from torch.utils.data import DataLoader

from config import (
    FOCAL_BATCH, FOCAL_LR, FOCAL_EPOCHS, FOCAL_GAMMA,
    SWIN_WEIGHT_DECAY,
    CKPT_FOCAL_SWIN, CLASSES, NUM_WORKERS, PIN_MEMORY,
    RESULTS_DIR, SEED,
)
from data.splits import make_splits
from data.dataset import MosquitoDataset
from data.transforms import train_transforms, val_transforms
from models.focal_loss import FocalLoss
from training.engine import train_one_epoch, evaluate, full_evaluate, save_results


def run() -> None:
    exp_name  = "focal_swin_tiny"
    ckpt_path = CKPT_FOCAL_SWIN

    print(f"\n{'='*60}")
    print(f"  {exp_name}")
    print(f"{'='*60}")

    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── Data ──────────────────────────────────────────────────────────────────
    df = make_splits()

    train_ds = MosquitoDataset("train", df, image_size=224, transform=train_transforms)
    val_ds   = MosquitoDataset("val",   df, image_size=224, transform=val_transforms)
    test_ds  = MosquitoDataset("test",  df, image_size=224, transform=val_transforms)
    test_df  = df[df["split"] == "test"].reset_index(drop=True)

    sampler = train_ds.make_weighted_sampler(mode="class")
    train_loader = DataLoader(
        train_ds, batch_size=FOCAL_BATCH, sampler=sampler,
        num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY,
    )
    val_loader = DataLoader(
        val_ds, batch_size=FOCAL_BATCH, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY,
    )
    test_loader = DataLoader(
        test_ds, batch_size=FOCAL_BATCH, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY,
    )

    # ── Model ─────────────────────────────────────────────────────────────────
    model = timm.create_model(
        "swin_tiny_patch4_window7_224", pretrained=True, num_classes=len(CLASSES)
    )
    model = model.to(device)

    optimizer = AdamW(model.parameters(), lr=FOCAL_LR, weight_decay=SWIN_WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=FOCAL_EPOCHS)
    scaler    = GradScaler("cuda")
    criterion = FocalLoss(gamma=FOCAL_GAMMA)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = 0.0
    best_epoch   = 1
    epoch_times  = []

    # ── Training loop ─────────────────────────────────────────────────────────
    for epoch in range(FOCAL_EPOCHS):
        t0 = time.time()
        tl, ta = train_one_epoch(model, train_loader, optimizer, criterion, scaler, device)
        vl, va = evaluate(model, val_loader, criterion, device)
        scheduler.step()
        elapsed = time.time() - t0
        epoch_times.append(elapsed)

        history["train_loss"].append(tl)
        history["val_loss"].append(vl)
        history["train_acc"].append(ta)
        history["val_acc"].append(va)

        if va > best_val_acc:
            best_val_acc = va
            best_epoch   = epoch + 1
            torch.save(model.state_dict(), ckpt_path)

        if (epoch + 1) % 5 == 0:
            print(f"  Epoch {epoch+1:3d}/{FOCAL_EPOCHS} | "
                  f"train loss {tl:.4f} acc {ta:.4f} | "
                  f"val loss {vl:.4f} acc {va:.4f} | "
                  f"{elapsed:.1f}s")

    # ── Final evaluation ──────────────────────────────────────────────────────
    print(f"\nLoading best checkpoint (epoch {best_epoch}, val acc {best_val_acc:.4f})")
    model.load_state_dict(torch.load(ckpt_path, map_location=device))

    metrics, cm = full_evaluate(
        model, test_loader, device, CLASSES, test_df,
        avg_epoch_time_s=float(np.mean(epoch_times)),
        total_train_time_s=float(sum(epoch_times)),
        best_epoch=best_epoch,
        best_val_acc=best_val_acc,
        exp_name=exp_name,
    )
    save_results(exp_name, history, metrics, cm, RESULTS_DIR)

    print(f"\n  Test acc  : {metrics['accuracy']:.4f}")
    print(f"  Macro F1  : {metrics['f1_macro']:.4f}")
    print(f"  Anoph. R  : {metrics['per_class_recall'].get('anopheles', 0):.4f}")


if __name__ == "__main__":
    run()
