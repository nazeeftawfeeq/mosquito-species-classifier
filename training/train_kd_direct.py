"""
KD Direct — Ensemble teacher → MobileNetV3-Small student (no intermediate stage).

Teacher : Focal DN121 + Swin-B + ConvNeXT-C  (mean-softmax ensemble)
Student : MobileNetV3-Small (fresh, ImageNet pretrained)
Loss    : alpha * FocalLoss(hard) + beta * KLDiv(student/T || teacher_probs)

Ablation: tests whether the 41x capacity gap (62.3M→1.5M) can be bridged
in a single step. Compare results against kd_stage2_mobilenetv3 metrics.

Run:
    python training/train_kd_direct.py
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
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader

from config import (
    KD_ALPHA, KD_BETA, KD_TEMPERATURE, KD_EPOCHS,
    MOBILENET_BATCH, MOBILENET_LR, MOBILENET_WEIGHT_DECAY,
    FOCAL_GAMMA, ENS_BALANCED,
    CKPT_FOCAL_DN121, CKPT_ENS_B, CKPT_ENS_C, CHECKPOINT_DIR,
    CLASSES, NUM_WORKERS, PIN_MEMORY, RESULTS_DIR, SEED,
)
from data.splits import make_splits
from data.dataset import MosquitoDataset
from data.transforms import train_transforms, val_transforms
from models.kd_loss import KDLoss
from models.ensemble import EnsembleModel
from training.engine import evaluate, full_evaluate, save_results

import torch.nn as nn

CKPT_KD_DIRECT = CHECKPOINT_DIR / "kd_direct_mobilenetv3.pth"


def kd_train_one_epoch(student, teacher, loader, optimizer, criterion, scaler, device):
    student.train()
    teacher.eval()
    total_loss = total_correct = total_samples = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)

        with torch.no_grad():
            teacher_probs = teacher(images)

        with autocast("cuda"):
            student_logits = student(images)
            loss = criterion(student_logits, teacher_probs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        preds = student_logits.argmax(dim=1)
        total_loss    += loss.item() * images.size(0)
        total_correct += (preds == labels).sum().item()
        total_samples += images.size(0)

    return total_loss / total_samples, total_correct / total_samples


def run():
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── Teacher (full ensemble) ───────────────────────────────────────────────
    dn121_t = timm.create_model("densenet121",                  pretrained=False, num_classes=len(CLASSES)).to(device)
    swin    = timm.create_model("swin_tiny_patch4_window7_224", pretrained=False, num_classes=len(CLASSES)).to(device)
    cnxt    = timm.create_model("convnext_tiny",                pretrained=False, num_classes=len(CLASSES)).to(device)

    dn121_t.load_state_dict(torch.load(CKPT_FOCAL_DN121, map_location=device, weights_only=True))
    swin.load_state_dict(   torch.load(CKPT_ENS_B,       map_location=device, weights_only=True))
    cnxt.load_state_dict(   torch.load(CKPT_ENS_C,       map_location=device, weights_only=True))

    teacher = EnsembleModel([dn121_t, swin, cnxt]).to(device)
    for p in teacher.parameters():
        p.requires_grad_(False)
    print("Teacher loaded (Focal DN121 + Swin-B + ConvNeXT-C)")

    # ── Data ──────────────────────────────────────────────────────────────────
    df = make_splits()

    train_ds = MosquitoDataset("train", df, image_size=224, transform=train_transforms)
    val_ds   = MosquitoDataset("val",   df, image_size=224, transform=val_transforms)
    test_ds  = MosquitoDataset("test",  df, image_size=224, transform=val_transforms)
    test_df  = df[df["split"] == "test"].reset_index(drop=True)

    hf_w, amid_w = ENS_BALANCED
    sampler      = train_ds.make_weighted_sampler(mode="combined", hf_w=hf_w, amid_w=amid_w)

    train_loader = DataLoader(train_ds, batch_size=MOBILENET_BATCH, sampler=sampler,
                              num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)
    val_loader   = DataLoader(val_ds,   batch_size=MOBILENET_BATCH, shuffle=False,
                              num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)
    test_loader  = DataLoader(test_ds,  batch_size=MOBILENET_BATCH, shuffle=False,
                              num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)

    # ── Student ───────────────────────────────────────────────────────────────
    student = timm.create_model("mobilenetv3_small_100", pretrained=True,
                                num_classes=len(CLASSES)).to(device)

    optimizer = AdamW(student.parameters(), lr=MOBILENET_LR,
                      weight_decay=MOBILENET_WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=KD_EPOCHS)
    scaler    = GradScaler("cuda")
    criterion = KDLoss(alpha=KD_ALPHA, beta=KD_BETA, temperature=KD_TEMPERATURE,
                       gamma=FOCAL_GAMMA, teacher_is_probs=True)
    val_ce    = nn.CrossEntropyLoss()

    history      = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = 0.0
    best_epoch   = 1
    epoch_times  = []

    print(f"\n{'='*60}")
    print(f"  KD Direct — Ensemble → MobileNetV3-Small  ({KD_EPOCHS} epochs)")
    print(f"{'='*60}")

    for epoch in range(KD_EPOCHS):
        t0 = time.time()
        tl, ta = kd_train_one_epoch(student, teacher, train_loader,
                                    optimizer, criterion, scaler, device)
        vl, va = evaluate(student, val_loader, val_ce, device)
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
            torch.save(student.state_dict(), CKPT_KD_DIRECT)

        if (epoch + 1) % 5 == 0:
            print(f"  Epoch {epoch+1:3d}/{KD_EPOCHS} | "
                  f"train loss {tl:.4f} acc {ta:.4f} | "
                  f"val loss {vl:.4f} acc {va:.4f} | "
                  f"{elapsed:.1f}s")

    print(f"\nBest epoch {best_epoch}, val acc {best_val_acc:.4f}")
    student.load_state_dict(torch.load(CKPT_KD_DIRECT, map_location=device, weights_only=True))

    metrics, cm = full_evaluate(
        student, test_loader, device, CLASSES, test_df,
        avg_epoch_time_s=float(np.mean(epoch_times)),
        total_train_time_s=float(sum(epoch_times)),
        best_epoch=best_epoch, best_val_acc=best_val_acc,
        exp_name="kd_direct_mobilenetv3",
    )
    save_results("kd_direct_mobilenetv3", history, metrics, cm, RESULTS_DIR)
    print(f"\n  Test acc : {metrics['accuracy']:.4f}")
    print(f"  Macro F1 : {metrics['f1_macro']:.4f}")
    print(f"  Anoph. R : {metrics['per_class_recall'].get('anopheles', 0):.4f}")


if __name__ == "__main__":
    run()
