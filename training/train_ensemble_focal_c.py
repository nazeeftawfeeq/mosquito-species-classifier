"""
Trains Member C' — ConvNeXT-Tiny + Focal Loss + AMID-heavy combined sampler.
Replaces the CE-trained Model C to test whether focal loss + source stratification
together improve the ensemble further.

  C'  ConvNeXT-Tiny  Focal + combined (hf=0.5, amid=2.0)  ensemble_convnext_focal_c.pth

After training, evaluate A'' + B + C' where:
  A'' = focal DenseNet-121  (focal_densenet121_best.pth)
  B   = Swin-Tiny HF-heavy  (ensemble_swin_tiny.pth)
  C'  = ConvNeXT focal AMID-heavy (ensemble_convnext_focal_c.pth)

Run:
    python training/train_ensemble_focal_c.py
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
    CNXT_BATCH, CNXT_LR, CNXT_EPOCHS, CNXT_WEIGHT_DECAY,
    FOCAL_GAMMA, ENS_AMID_HEAVY,
    CKPT_ENS_B, CKPT_ENS_FOCAL_C, CKPT_FOCAL_DN121,
    CLASSES, NUM_WORKERS, PIN_MEMORY, RESULTS_DIR, SEED,
)
from data.splits import make_splits
from data.dataset import MosquitoDataset
from data.transforms import train_transforms, val_transforms
from models.focal_loss import FocalLoss
from models.ensemble import EnsembleModel
from training.engine import train_one_epoch, evaluate, full_evaluate, save_results


def run():
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    df      = make_splits()
    test_ds = MosquitoDataset("test", df, image_size=224, transform=val_transforms)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False,
                             num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)

    # ── Train Member C': ConvNeXT focal + AMID-heavy ──────────────────────────
    print(f"\n{'='*60}")
    print(f"  Member C' — ConvNeXT-Tiny Focal (AMID-heavy: hf={ENS_AMID_HEAVY[0]}, amid={ENS_AMID_HEAVY[1]})")
    print(f"{'='*60}")

    train_ds = MosquitoDataset("train", df, image_size=224, transform=train_transforms)
    val_ds   = MosquitoDataset("val",   df, image_size=224, transform=val_transforms)

    hf_w, amid_w = ENS_AMID_HEAVY
    sampler      = train_ds.make_weighted_sampler(mode="combined", hf_w=hf_w, amid_w=amid_w)
    train_loader = DataLoader(train_ds, batch_size=CNXT_BATCH, sampler=sampler,
                              num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)
    val_loader   = DataLoader(val_ds,   batch_size=CNXT_BATCH, shuffle=False,
                              num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)

    model_c = timm.create_model("convnext_tiny", pretrained=True, num_classes=len(CLASSES)).to(device)

    optimizer = AdamW(model_c.parameters(), lr=CNXT_LR, weight_decay=CNXT_WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=CNXT_EPOCHS)
    scaler    = GradScaler("cuda")
    criterion = FocalLoss(gamma=FOCAL_GAMMA)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = 0.0
    best_epoch   = 1
    epoch_times  = []

    for epoch in range(CNXT_EPOCHS):
        t0 = time.time()
        tl, ta = train_one_epoch(model_c, train_loader, optimizer, criterion, scaler, device)
        vl, va = evaluate(model_c, val_loader, criterion, device)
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
            torch.save(model_c.state_dict(), CKPT_ENS_FOCAL_C)

        if (epoch + 1) % 5 == 0:
            print(f"  Epoch {epoch+1:3d}/{CNXT_EPOCHS} | "
                  f"train loss {tl:.4f} acc {ta:.4f} | "
                  f"val loss {vl:.4f} acc {va:.4f} | "
                  f"{elapsed:.1f}s")

    print(f"\nBest epoch {best_epoch}, val acc {best_val_acc:.4f}")

    # ── Evaluate C' standalone ────────────────────────────────────────────────
    model_c.load_state_dict(torch.load(CKPT_ENS_FOCAL_C, map_location=device))
    metrics_c, cm_c = full_evaluate(
        model_c, test_loader, device, CLASSES, test_df,
        avg_epoch_time_s=float(np.mean(epoch_times)),
        total_train_time_s=float(sum(epoch_times)),
        best_epoch=best_epoch, best_val_acc=best_val_acc,
        exp_name="ensemble_convnext_focal_c",
    )
    save_results("ensemble_convnext_focal_c", history, metrics_c, cm_c, RESULTS_DIR)
    print(f"\n  C' standalone — Acc {metrics_c['accuracy']:.4f}  F1 {metrics_c['f1_macro']:.4f}  "
          f"Anoph R {metrics_c['per_class_recall'].get('anopheles', 0):.4f}")

    # ── Evaluate focal DN121 + B + C' ensemble ────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  Evaluating focal DN121 + B + C' ensemble")
    print(f"{'='*60}")

    dn121 = timm.create_model("densenet121",                   pretrained=False, num_classes=len(CLASSES)).to(device)
    swin  = timm.create_model("swin_tiny_patch4_window7_224",  pretrained=False, num_classes=len(CLASSES)).to(device)

    dn121.load_state_dict(torch.load(CKPT_FOCAL_DN121, map_location=device))
    swin.load_state_dict(torch.load(CKPT_ENS_B,        map_location=device))

    ensemble = EnsembleModel([dn121, swin, model_c]).to(device)
    metrics_ens, cm_ens = full_evaluate(
        ensemble, test_loader, device, CLASSES, test_df,
        avg_epoch_time_s=0.0, total_train_time_s=0.0,
        best_epoch=0, best_val_acc=0.0, exp_name="ensemble_focal_dn121_b_focal_c",
    )
    save_results("ensemble_focal_dn121_b_focal_c", {}, metrics_ens, cm_ens, RESULTS_DIR)

    print(f"\n  Ensemble — Acc {metrics_ens['accuracy']:.4f}  F1 {metrics_ens['f1_macro']:.4f}  "
          f"Anoph R {metrics_ens['per_class_recall'].get('anopheles', 0):.4f}  "
          f"HF {metrics_ens['per_source_accuracy'].get('hf', 0):.4f}  "
          f"AMID {metrics_ens['per_source_accuracy'].get('amid', 0):.4f}")


if __name__ == "__main__":
    run()
