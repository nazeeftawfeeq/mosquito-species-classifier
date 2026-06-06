"""
openmax_fit.py – Phase V (N4): Fit Weibull distributions for OpenMax.

For each ensemble member (focal DN121, Swin-B, ConvNeXT-C):
  1. Run the train split through the ensemble (val_transforms, no aug)
  2. Keep only correctly-classified samples (ensemble majority vote)
  3. Per class: compute Mean Activation Vector (MAV) from penultimate embeddings
  4. Fit Weibull_min to the OSL_WEIBULL_TAIL largest distances from MAV
  5. Save MAVs + Weibull params to results/openmax/weibull_params.json

Penultimate embeddings extracted via timm's pre_logits API:
  forward_head(forward_features(x), pre_logits=True)
  -> focal DN121  : 1024-dim
  -> Swin-Tiny    : 768-dim
  -> ConvNeXT-Tiny: 768-dim

Run:
    python training/openmax_fit.py
"""

import sys
import json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn.functional as F
import timm
from scipy.stats import weibull_min
from torch.utils.data import DataLoader

from config import (
    CKPT_FOCAL_DN121, CKPT_ENS_B, CKPT_ENS_C,
    CLASSES, NUM_WORKERS, PIN_MEMORY, RESULTS_DIR, SEED,
    OSL_WEIBULL_TAIL,
)
from data.splits import make_splits
from data.dataset import MosquitoDataset
from data.transforms import val_transforms

MEMBER_NAMES = ["focal_dn121", "swin_tiny", "convnext_tiny"]
BATCH_SIZE   = 64
OPENMAX_DIR  = RESULTS_DIR / "openmax"
OPENMAX_DIR.mkdir(parents=True, exist_ok=True)


def get_embedding(model, images):
    """Penultimate embedding via timm pre_logits — no grad, returns CPU numpy."""
    features  = model.forward_features(images)
    embedding = model.forward_head(features, pre_logits=True)  # (B, D)
    return embedding.cpu().numpy()


def run():
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── Dataset ───────────────────────────────────────────────────────────────
    df = make_splits()
    train_ds = MosquitoDataset("train", df, image_size=224, transform=val_transforms)
    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY,
    )
    print(f"Train set: {len(train_ds):,} images | Batches: {len(train_loader)}")

    # ── Load ensemble members ─────────────────────────────────────────────────
    dn121 = timm.create_model("densenet121",                  pretrained=False, num_classes=len(CLASSES)).to(device)
    swin  = timm.create_model("swin_tiny_patch4_window7_224", pretrained=False, num_classes=len(CLASSES)).to(device)
    cnxt  = timm.create_model("convnext_tiny",                pretrained=False, num_classes=len(CLASSES)).to(device)

    dn121.load_state_dict(torch.load(CKPT_FOCAL_DN121, map_location=device, weights_only=True))
    swin.load_state_dict( torch.load(CKPT_ENS_B,        map_location=device, weights_only=True))
    cnxt.load_state_dict( torch.load(CKPT_ENS_C,        map_location=device, weights_only=True))

    members = [dn121, swin, cnxt]
    for m in members:
        m.eval()
    print("Ensemble members loaded.\n")

    # ── Pass 1: collect ensemble predictions ──────────────────────────────────
    # We do two passes to avoid holding 3×N embeddings + logits in GPU RAM at once.
    print("Pass 1/2 — ensemble predictions ...")
    all_true_labels = []
    all_ens_preds   = []

    with torch.no_grad():
        for bi, (images, labels) in enumerate(train_loader):
            images = images.to(device)
            probs = [F.softmax(m(images), dim=1) for m in members]
            ens_preds = torch.stack(probs, dim=0).mean(dim=0).argmax(dim=1)
            all_true_labels.append(labels.numpy())
            all_ens_preds.append(ens_preds.cpu().numpy())
            if (bi + 1) % 50 == 0:
                print(f"  {bi+1}/{len(train_loader)}")

    all_true_labels = np.concatenate(all_true_labels)  # (N,)
    all_ens_preds   = np.concatenate(all_ens_preds)    # (N,)
    correct_mask    = all_ens_preds == all_true_labels

    n_correct = correct_mask.sum()
    print(f"Total: {len(all_true_labels):,} | Correctly classified: {n_correct:,} "
          f"({100*n_correct/len(all_true_labels):.1f}%)\n")

    # ── Pass 2: collect penultimate embeddings ────────────────────────────────
    print("Pass 2/2 — penultimate embeddings ...")
    all_embeddings = [[] for _ in members]

    with torch.no_grad():
        for bi, (images, _) in enumerate(train_loader):
            images = images.to(device)
            for i, m in enumerate(members):
                all_embeddings[i].append(get_embedding(m, images))
            if (bi + 1) % 50 == 0:
                print(f"  {bi+1}/{len(train_loader)}")

    for i in range(len(members)):
        all_embeddings[i] = np.concatenate(all_embeddings[i], axis=0)  # (N, D_i)

    dims = [all_embeddings[i].shape[1] for i in range(len(members))]
    print(f"\nEmbedding dims: {dict(zip(MEMBER_NAMES, dims))}")

    # ── Weibull fitting ───────────────────────────────────────────────────────
    weibull_params = {}

    for mi, (m_name, embs) in enumerate(zip(MEMBER_NAMES, all_embeddings)):
        weibull_params[m_name] = {}
        print(f"\n[{m_name}]  dim={embs.shape[1]}  tail_size={OSL_WEIBULL_TAIL}")

        for ci, cls_name in enumerate(CLASSES):
            mask  = correct_mask & (all_true_labels == ci)
            n     = int(mask.sum())

            if n == 0:
                print(f"  {cls_name:<35} n=0  → skipped")
                weibull_params[m_name][cls_name] = None
                continue

            class_embs = embs[mask]               # (n, D)
            mav        = class_embs.mean(axis=0)  # (D,)
            dists      = np.linalg.norm(class_embs - mav, axis=1)  # (n,)

            tail_size  = min(OSL_WEIBULL_TAIL, n)
            tail_dists = np.sort(dists)[-tail_size:]

            # floc=0: distances are non-negative, distribution starts at 0
            shape, loc, scale = weibull_min.fit(tail_dists, floc=0)

            weibull_params[m_name][cls_name] = {
                "mav":      mav.tolist(),
                "shape":    float(shape),
                "loc":      float(loc),
                "scale":    float(scale),
                "n_correct": n,
                "embed_dim": int(embs.shape[1]),
            }
            print(f"  {cls_name:<35} n={n:5d}  tail={tail_size}  "
                  f"shape={shape:.3f}  scale={scale:.3f}")

    # ── Save ──────────────────────────────────────────────────────────────────
    out_path = OPENMAX_DIR / "weibull_params.json"
    with open(out_path, "w") as f:
        json.dump(weibull_params, f, indent=2)

    print(f"\nSaved → {out_path}")
    print("Next: run training/openmax_eval.py")


if __name__ == "__main__":
    run()
