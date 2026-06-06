"""
Evaluates a naive equal ensemble of the 3 best aug baselines
(ResNet-50, Swin-Tiny, ConvNeXT-Tiny) as a no-stratification control for N2.
No training — loads existing checkpoints.

Run:
    python training/eval_naive_ensemble.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import timm
from torch.utils.data import DataLoader

from config import CLASSES, NUM_WORKERS, PIN_MEMORY, RESULTS_DIR, SEED, CHECKPOINT_DIR
from data.splits import make_splits
from data.dataset import MosquitoDataset
from data.transforms import val_transforms
from models.ensemble import EnsembleModel
from training.engine import full_evaluate, save_results

CKPT_RN50_AUG = CHECKPOINT_DIR / "resnet50_baseline_aug.pth"
CKPT_SWIN_AUG = CHECKPOINT_DIR / "swin_tiny_baseline_aug.pth"
CKPT_CNXT_AUG = CHECKPOINT_DIR / "convnext_tiny_aug.pth"


def run():
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    df      = make_splits()
    test_ds = MosquitoDataset("test", df, image_size=224, transform=val_transforms)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False,
                             num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)

    rn50 = timm.create_model("resnet50",                      pretrained=False, num_classes=len(CLASSES)).to(device)
    swin = timm.create_model("swin_tiny_patch4_window7_224",  pretrained=False, num_classes=len(CLASSES)).to(device)
    cnxt = timm.create_model("convnext_tiny",                 pretrained=False, num_classes=len(CLASSES)).to(device)

    rn50.load_state_dict(torch.load(CKPT_RN50_AUG,  map_location=device))
    swin.load_state_dict(torch.load(CKPT_SWIN_AUG,  map_location=device))
    cnxt.load_state_dict(torch.load(CKPT_CNXT_AUG,  map_location=device))

    ensemble = EnsembleModel([rn50, swin, cnxt]).to(device)

    print(f"\nEvaluating naive aug ensemble (RN50 + Swin + ConvNeXT, equal weights) ...")
    metrics, cm = full_evaluate(
        ensemble, test_loader, device, CLASSES, test_df,
        avg_epoch_time_s=0.0, total_train_time_s=0.0,
        best_epoch=0, best_val_acc=0.0, exp_name="ensemble_naive_aug",
    )
    save_results("ensemble_naive_aug", {}, metrics, cm, RESULTS_DIR)

    print(f"\n  Acc     : {metrics['accuracy']:.4f}")
    print(f"  Macro F1: {metrics['f1_macro']:.4f}")
    print(f"  HF Acc  : {metrics['per_source_accuracy'].get('hf', 0):.4f}")
    print(f"  AMID Acc: {metrics['per_source_accuracy'].get('amid', 0):.4f}")
    print(f"  Anoph R : {metrics['per_class_recall'].get('anopheles', 0):.4f}")


if __name__ == "__main__":
    run()
