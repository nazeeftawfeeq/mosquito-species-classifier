"""
Phase 3 — N2: Source-Stratified Ensemble.

Members:
  A  ResNet-50 + Focal   hf=1.0  amid=1.0  REUSED from focal_resnet50 checkpoint
  B  Swin-Tiny + CE      hf=2.0  amid=0.5  trained fresh (HF-heavy)
  C  ConvNeXT-Tiny + CE  hf=0.5  amid=2.0  trained fresh (AMID-heavy)

Evaluates: A alone, B alone, C alone, A+B+C equal ensemble.

Run:
    python training/train_ensemble.py
"""

import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn as nn
import timm
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.amp import GradScaler
from torch.utils.data import DataLoader

from config import (
    SWIN_BATCH, SWIN_LR, SWIN_EPOCHS, SWIN_WEIGHT_DECAY,
    CNXT_BATCH, CNXT_LR, CNXT_EPOCHS, CNXT_WEIGHT_DECAY,
    ENS_HF_HEAVY, ENS_AMID_HEAVY,
    CKPT_FOCAL_RN50, CKPT_ENS_B, CKPT_ENS_C,
    CLASSES, NUM_WORKERS, PIN_MEMORY, RESULTS_DIR, SEED,
)
from data.splits import make_splits
from data.dataset import MosquitoDataset
from data.transforms import train_transforms, val_transforms
from models.ensemble import EnsembleModel
from training.engine import train_one_epoch, evaluate, full_evaluate, save_results


# ─── Shared training loop ─────────────────────────────────────────────────────

def train_member(model, epochs, batch_size, lr, weight_decay, hf_w, amid_w,
                 ckpt_path, exp_name, df, device):
    train_ds = MosquitoDataset("train", df, image_size=224, transform=train_transforms)
    val_ds   = MosquitoDataset("val",   df, image_size=224, transform=val_transforms)

    sampler      = train_ds.make_weighted_sampler(mode="combined", hf_w=hf_w, amid_w=amid_w)
    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler,
                              num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                              num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)

    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    scaler    = GradScaler("cuda")
    criterion = nn.CrossEntropyLoss()

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = 0.0
    best_epoch   = 1
    epoch_times  = []

    for epoch in range(epochs):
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
            print(f"  Epoch {epoch+1:3d}/{epochs} | "
                  f"train loss {tl:.4f} acc {ta:.4f} | "
                  f"val loss {vl:.4f} acc {va:.4f} | "
                  f"{elapsed:.1f}s")

    return history, epoch_times, best_epoch, best_val_acc


# ─── Main ─────────────────────────────────────────────────────────────────────

def run():
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    df      = make_splits()
    test_ds = MosquitoDataset("test", df, image_size=224, transform=val_transforms)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False,
                             num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)

    # ── Member B: Swin-Tiny, CE, combined hf=2.0 amid=0.5 ────────────────────
    print(f"\n{'='*60}")
    print(f"  Member B — Swin-Tiny  (HF-heavy: hf={ENS_HF_HEAVY[0]}, amid={ENS_HF_HEAVY[1]})")
    print(f"{'='*60}")
    model_b = timm.create_model(
        "swin_tiny_patch4_window7_224", pretrained=True, num_classes=len(CLASSES)
    ).to(device)
    hist_b, times_b, ep_b, acc_b = train_member(
        model_b, SWIN_EPOCHS, SWIN_BATCH, SWIN_LR, SWIN_WEIGHT_DECAY,
        *ENS_HF_HEAVY, CKPT_ENS_B, "ensemble_swin_b", df, device,
    )

    # ── Member C: ConvNeXT-Tiny, CE, combined hf=0.5 amid=2.0 ────────────────
    print(f"\n{'='*60}")
    print(f"  Member C — ConvNeXT-Tiny  (AMID-heavy: hf={ENS_AMID_HEAVY[0]}, amid={ENS_AMID_HEAVY[1]})")
    print(f"{'='*60}")
    model_c = timm.create_model(
        "convnext_tiny", pretrained=True, num_classes=len(CLASSES)
    ).to(device)
    hist_c, times_c, ep_c, acc_c = train_member(
        model_c, CNXT_EPOCHS, CNXT_BATCH, CNXT_LR, CNXT_WEIGHT_DECAY,
        *ENS_AMID_HEAVY, CKPT_ENS_C, "ensemble_convnext_c", df, device,
    )

    # ── Load best checkpoints ─────────────────────────────────────────────────
    model_b.load_state_dict(torch.load(CKPT_ENS_B, map_location=device))
    model_c.load_state_dict(torch.load(CKPT_ENS_C, map_location=device))

    model_a = timm.create_model("resnet50", pretrained=False, num_classes=len(CLASSES)).to(device)
    model_a.load_state_dict(torch.load(CKPT_FOCAL_RN50, map_location=device))

    # ── Individual evaluations ────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  Evaluating individual members")
    print(f"{'='*60}")

    for tag, model, hist, times, ep, acc in [
        ("ensemble_rn50_a",     model_a, {},     [],      0,    0.0),
        ("ensemble_swin_b",     model_b, hist_b, times_b, ep_b, acc_b),
        ("ensemble_convnext_c", model_c, hist_c, times_c, ep_c, acc_c),
    ]:
        print(f"\n  -- {tag}")
        metrics, cm = full_evaluate(
            model, test_loader, device, CLASSES, test_df,
            avg_epoch_time_s=float(np.mean(times)) if times else 0.0,
            total_train_time_s=float(sum(times)) if times else 0.0,
            best_epoch=ep, best_val_acc=acc, exp_name=tag,
        )
        save_results(tag, hist, metrics, cm, RESULTS_DIR)

    # ── A+B+C ensemble ────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  Evaluating A+B+C ensemble")
    print(f"{'='*60}")
    ensemble = EnsembleModel([model_a, model_b, model_c]).to(device)
    metrics_ens, cm_ens = full_evaluate(
        ensemble, test_loader, device, CLASSES, test_df,
        avg_epoch_time_s=0.0, total_train_time_s=0.0,
        best_epoch=0, best_val_acc=0.0, exp_name="ensemble_abc",
    )
    save_results("ensemble_abc", {}, metrics_ens, cm_ens, RESULTS_DIR)

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  Phase 3 Summary")
    print(f"{'='*60}")
    print(f"  {'Model':<22} {'Acc':>6}  {'F1':>6}  {'HF Acc':>8}  {'AMID Acc':>9}")
    print(f"  {'-'*55}")

    import json
    for tag in ["ensemble_rn50_a", "ensemble_swin_b", "ensemble_convnext_c", "ensemble_abc"]:
        p = RESULTS_DIR / "metrics" / f"{tag}_metrics.json"
        with open(p) as f:
            m = json.load(f)
        hf   = m["per_source_accuracy"].get("hf",   0.0)
        amid = m["per_source_accuracy"].get("amid",  0.0)
        print(f"  {tag:<22} {m['accuracy']:.4f}  {m['f1_macro']:.4f}  {hf:.4f}    {amid:.4f}")


if __name__ == "__main__":
    run()
