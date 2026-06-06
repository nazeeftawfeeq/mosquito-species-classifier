"""
KD Stage 2 — DenseNet-121 student (Stage 1) → MobileNetV3-Small student.

Teacher : KD Stage 1 DenseNet-121  (outputs raw logits)
Student : MobileNetV3-Small (fresh, ImageNet pretrained)
Loss    : alpha * FocalLoss(hard) + beta * KLDiv(student/T || softmax(teacher/T))

Run after train_kd_stage1.py has produced kd_student_densenet121.pth.

Run:
    python training/train_kd_stage2.py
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
    KD_ALPHA, KD_BETA, KD_TEMPERATURE, KD_EPOCHS, ENS_BALANCED,
    MOBILENET_BATCH, MOBILENET_LR, MOBILENET_WEIGHT_DECAY,
    FOCAL_GAMMA, CKPT_KD_INTER, CKPT_KD_FINAL,
    CLASSES, NUM_WORKERS, PIN_MEMORY, RESULTS_DIR, SEED,
)
from data.splits import make_splits
from data.dataset import MosquitoDataset
from data.transforms import train_transforms, val_transforms
from models.kd_loss import KDLoss
from training.engine import evaluate, full_evaluate, save_results

import torch.nn as nn


def kd_train_one_epoch(student, teacher, loader, optimizer, criterion, scaler, device):
    student.train()
    teacher.eval()
    total_loss = total_correct = total_samples = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)

        with torch.no_grad():
            teacher_logits = teacher(images)

        with autocast("cuda"):
            student_logits = student(images)
            loss = criterion(student_logits, teacher_logits, labels)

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

    # ── Teacher ───────────────────────────────────────────────────────────────
    teacher = timm.create_model("densenet121", pretrained=False,
                                num_classes=len(CLASSES)).to(device)
    teacher.load_state_dict(torch.load(CKPT_KD_INTER, map_location=device))
    for p in teacher.parameters():
        p.requires_grad_(False)
    print(f"Teacher loaded: KD Stage 1 DenseNet-121 ({CKPT_KD_INTER.name})")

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
                       gamma=FOCAL_GAMMA, teacher_is_probs=False)
    val_ce    = nn.CrossEntropyLoss()

    history      = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = 0.0
    best_epoch   = 1
    epoch_times  = []

    print(f"\n{'='*60}")
    print(f"  KD Stage 2 — DenseNet-121 → MobileNetV3-Small  ({KD_EPOCHS} epochs)")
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
            torch.save(student.state_dict(), CKPT_KD_FINAL)

        if (epoch + 1) % 5 == 0:
            print(f"  Epoch {epoch+1:3d}/{KD_EPOCHS} | "
                  f"train loss {tl:.4f} acc {ta:.4f} | "
                  f"val loss {vl:.4f} acc {va:.4f} | "
                  f"{elapsed:.1f}s")

    print(f"\nBest epoch {best_epoch}, val acc {best_val_acc:.4f}")
    student.load_state_dict(torch.load(CKPT_KD_FINAL, map_location=device))

    metrics, cm = full_evaluate(
        student, test_loader, device, CLASSES, test_df,
        avg_epoch_time_s=float(np.mean(epoch_times)),
        total_train_time_s=float(sum(epoch_times)),
        best_epoch=best_epoch, best_val_acc=best_val_acc,
        exp_name="kd_stage2_mobilenetv3",
    )
    save_results("kd_stage2_mobilenetv3", history, metrics, cm, RESULTS_DIR)
    print(f"\n  Test acc : {metrics['accuracy']:.4f}")
    print(f"  Macro F1 : {metrics['f1_macro']:.4f}")
    print(f"  Anoph. R : {metrics['per_class_recall'].get('anopheles', 0):.4f}")


if __name__ == "__main__":
    run()
