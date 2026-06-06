"""
openmax_eval.py – Phase V (N4): OpenMax open-set recognition evaluation.

Uses Weibull params from openmax_fit.py to score every test image (closed-set)
and every OSL image (OOD), then computes:
  - AUROC and FPR95 for OpenMax vs MSP baseline
  - Threshold sweep: test rejection rate vs OOD detection rate
  - Closed-set F1 / anoph recall at default threshold τ=0.5

OOD scoring strategy: per-member OpenMax unknown score → ensemble = max across members.
  "If any specialist is very unsure → reject."

MSP baseline: score = 1 - max(ensemble softmax). No fitting required.

Run:
    python training/openmax_eval.py
"""

import sys
import json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import timm
from PIL import Image
from scipy.stats import weibull_min
from scipy.special import softmax as scipy_softmax
from sklearn.metrics import roc_auc_score, roc_curve, f1_score, recall_score
from torch.utils.data import Dataset, DataLoader

from config import (
    CKPT_FOCAL_DN121, CKPT_ENS_B, CKPT_ENS_C,
    CLASSES, NUM_WORKERS, PIN_MEMORY, RESULTS_DIR, SEED, OSL_DIR,
)
from data.splits import make_splits
from data.dataset import MosquitoDataset
from data.transforms import val_transforms

MEMBER_NAMES = ["focal_dn121", "swin_tiny", "convnext_tiny"]
BATCH_SIZE   = 64
OPENMAX_DIR  = RESULTS_DIR / "openmax"
DEFAULT_TAU  = 0.5
THRESHOLDS   = np.round(np.arange(0.05, 0.96, 0.05), 2)


# ── OSL dataset (images only, no manifest) ────────────────────────────────────
class OslDataset(Dataset):
    def __init__(self, transform=None):
        self.paths     = sorted(OSL_DIR.glob("*.jpg"))
        self.transform = transform
        assert len(self.paths) > 0, f"No images found in {OSL_DIR}"

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img


# ── Weibull helpers ───────────────────────────────────────────────────────────
def precompute_weibull_arrays(weibull_member):
    """Pack JSON Weibull params into numpy arrays for vectorized scoring."""
    mavs   = np.stack([np.array(weibull_member[cls]["mav"])   for cls in CLASSES])  # (C, D)
    shapes = np.array([weibull_member[cls]["shape"]           for cls in CLASSES])  # (C,)
    locs   = np.array([weibull_member[cls]["loc"]             for cls in CLASSES])  # (C,)
    scales = np.array([weibull_member[cls]["scale"]           for cls in CLASSES])  # (C,)
    return mavs, shapes, locs, scales


def openmax_unknown_score(embs, logits, mavs, shapes, locs, scales):
    """
    Vectorized OpenMax unknown score for a batch.

    For each sample:
      w_c   = WeibullCDF(dist(emb, MAV_c))  — outlier probability for class c
      logit_hat_c = logit_c * (1 - w_c)     — penalized logit
      unk_logit   = sum(logit_c * w_c)       — mass shifted to unknown
      OpenMax probs = softmax([logit_hat_0..C-1, unk_logit])
      unknown score = OpenMax probs[-1]

    Returns (B,) float array.
    """
    dists     = np.linalg.norm(embs[:, None, :] - mavs[None, :, :], axis=2)  # (B, C)
    ws        = weibull_min.cdf(dists, shapes, loc=locs, scale=scales)         # (B, C)
    logit_hat = logits * (1 - ws)                                              # (B, C)
    unk_logit = (logits * ws).sum(axis=1, keepdims=True)                       # (B, 1)
    openmax   = scipy_softmax(np.hstack([logit_hat, unk_logit]), axis=1)       # (B, C+1)
    return openmax[:, -1]                                                       # (B,)


def fpr_at_tpr95(y_binary, scores):
    """FPR at the operating point where TPR = 95%."""
    fpr, tpr, _ = roc_curve(y_binary, scores)
    idx = np.searchsorted(tpr, 0.95)
    return float(fpr[min(idx, len(fpr) - 1)])


# ── Scoring loop ──────────────────────────────────────────────────────────────
def score_loader(members, weibull_arrays, loader, device, is_osl=False):
    """
    Run loader through ensemble and compute per-image scores.

    Returns:
      unknown_scores : (N,)   ensemble OpenMax unknown score (max across members)
      true_labels    : (N,)   true class index (-1 for OSL)
      ens_probs      : (N, C) mean-softmax ensemble probabilities (6 classes)
    """
    all_unknown, all_labels, all_probs = [], [], []

    with torch.no_grad():
        for batch in loader:
            if is_osl:
                images = batch.to(device)
                labels = np.full(images.size(0), -1)
            else:
                images, labels_t = batch
                images = images.to(device)
                labels = labels_t.numpy()

            member_unknown = []
            member_probs   = []

            for m_name, m in zip(MEMBER_NAMES, members):
                feats  = m.forward_features(images)
                embs   = m.forward_head(feats, pre_logits=True).cpu().numpy()  # (B, D)
                logits = m.forward_head(feats).cpu().numpy()                   # (B, C)
                probs  = scipy_softmax(logits, axis=1)                         # (B, C)

                mavs, shapes, locs, scales = weibull_arrays[m_name]
                unk = openmax_unknown_score(embs, logits, mavs, shapes, locs, scales)

                member_unknown.append(unk)
                member_probs.append(probs)

            # Max across members: any specialist very unsure → reject
            ens_unknown = np.max( np.stack(member_unknown, axis=0), axis=0)  # (B,)
            ens_probs   = np.mean(np.stack(member_probs,   axis=0), axis=0)  # (B, C)

            all_unknown.append(ens_unknown)
            all_labels.append(labels)
            all_probs.append(ens_probs)

    return (
        np.concatenate(all_unknown),
        np.concatenate(all_labels),
        np.vstack(all_probs),
    )


# ── Main ──────────────────────────────────────────────────────────────────────
def run():
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── Weibull params ────────────────────────────────────────────────────────
    params_path = OPENMAX_DIR / "weibull_params.json"
    with open(params_path) as f:
        weibull_params = json.load(f)
    weibull_arrays = {m: precompute_weibull_arrays(weibull_params[m]) for m in MEMBER_NAMES}
    print(f"Weibull params loaded from {params_path}")

    # ── Ensemble ──────────────────────────────────────────────────────────────
    dn121 = timm.create_model("densenet121",                  pretrained=False, num_classes=len(CLASSES)).to(device)
    swin  = timm.create_model("swin_tiny_patch4_window7_224", pretrained=False, num_classes=len(CLASSES)).to(device)
    cnxt  = timm.create_model("convnext_tiny",                pretrained=False, num_classes=len(CLASSES)).to(device)

    dn121.load_state_dict(torch.load(CKPT_FOCAL_DN121, map_location=device, weights_only=True))
    swin.load_state_dict( torch.load(CKPT_ENS_B,        map_location=device, weights_only=True))
    cnxt.load_state_dict( torch.load(CKPT_ENS_C,        map_location=device, weights_only=True))

    members = [dn121, swin, cnxt]
    for m in members:
        m.eval()
    print("Ensemble loaded.\n")

    # ── Datasets ──────────────────────────────────────────────────────────────
    df = make_splits()

    test_ds = MosquitoDataset("test", df, image_size=224, transform=val_transforms)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)

    osl_ds = OslDataset(transform=val_transforms)
    osl_loader = DataLoader(osl_ds, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)

    print(f"Test (closed-set): {len(test_ds):,} images")
    print(f"OSL  (OOD)       : {len(osl_ds):,} images\n")

    # ── Score ─────────────────────────────────────────────────────────────────
    print("Scoring test set ...")
    test_unknown, test_labels, test_probs = score_loader(
        members, weibull_arrays, test_loader, device)

    print("Scoring OSL set ...")
    osl_unknown, _, osl_probs = score_loader(
        members, weibull_arrays, osl_loader, device, is_osl=True)

    # ── AUROC / FPR95 ─────────────────────────────────────────────────────────
    # Binary label: 0 = in-distribution (test), 1 = OOD (osl)
    binary  = np.concatenate([np.zeros(len(test_unknown)), np.ones(len(osl_unknown))])
    om_sc   = np.concatenate([test_unknown, osl_unknown])
    msp_sc  = np.concatenate([1 - test_probs.max(axis=1), 1 - osl_probs.max(axis=1)])

    auroc_om  = roc_auc_score(binary, om_sc)
    fpr95_om  = fpr_at_tpr95(binary, om_sc)
    auroc_msp = roc_auc_score(binary, msp_sc)
    fpr95_msp = fpr_at_tpr95(binary, msp_sc)

    # ── Closed-set at DEFAULT_TAU ─────────────────────────────────────────────
    accept      = test_unknown <= DEFAULT_TAU
    n_accepted  = int(accept.sum())
    n_rejected  = int((~accept).sum())
    test_preds  = test_probs.argmax(axis=1)

    # "Full" recall: rejection counts as a miss for that class
    recall_full = recall_score(test_labels, test_preds, average=None,
                               labels=list(range(len(CLASSES))), zero_division=0)
    anoph_idx   = CLASSES.index("anopheles")

    # "Accepted-only" F1 and anoph recall (model accuracy when it is confident)
    if n_accepted > 0:
        acc_labels = test_labels[accept]
        acc_preds  = test_preds[accept]
        f1_acc     = f1_score(acc_labels, acc_preds, average="macro", zero_division=0)
        r_acc      = recall_score(acc_labels, acc_preds, average=None,
                                  labels=list(range(len(CLASSES))), zero_division=0)
        anoph_r_acc = float(r_acc[anoph_idx])
    else:
        f1_acc = anoph_r_acc = 0.0

    osl_det_rate = float((osl_unknown > DEFAULT_TAU).mean())

    # ── Threshold sweep ───────────────────────────────────────────────────────
    sweep = []
    print(f"\n{'τ':>5}  {'test_reject%':>13}  {'osl_detect%':>12}")
    print("-" * 37)
    for tau in THRESHOLDS:
        tr = float((test_unknown > tau).mean())
        od = float((osl_unknown  > tau).mean())
        sweep.append({"tau": float(tau), "test_rejection": round(tr, 4),
                      "osl_detection": round(od, 4)})
        print(f"{tau:5.2f}  {100*tr:13.1f}%  {100*od:12.1f}%")

    # ── Print summary ─────────────────────────────────────────────────────────
    sep = "=" * 58
    print(f"\n{sep}")
    print("  PHASE V — OPEN-SET RECOGNITION RESULTS")
    print(sep)
    print(f"  {'Method':<14} {'AUROC':>7}  {'FPR95':>7}")
    print(f"  {'-'*32}")
    print(f"  {'OpenMax':14} {auroc_om:7.4f}  {fpr95_om:7.4f}")
    print(f"  {'MSP (baseline)':14} {auroc_msp:7.4f}  {fpr95_msp:7.4f}")
    print(f"\n  At τ = {DEFAULT_TAU}:")
    print(f"    Accepted  : {n_accepted:,} / {len(test_labels):,} test images")
    print(f"    Rejected  : {n_rejected:,} ({100*n_rejected/len(test_labels):.1f}% of test)")
    print(f"    OSL det.  : {100*osl_det_rate:.1f}% of OOD images correctly flagged")
    print(f"    F1 macro (accepted only)   : {100*f1_acc:.1f}%")
    print(f"    Anoph recall (full test)   : {100*float(recall_full[anoph_idx]):.1f}%")
    print(f"    Anoph recall (accepted)    : {100*anoph_r_acc:.1f}%")
    print(f"\n  Per-class recall (full test — rejection counts as miss):")
    for i, cls in enumerate(CLASSES):
        print(f"    {cls:<35} {100*recall_full[i]:.1f}%")
    print(sep)

    # ── Save ──────────────────────────────────────────────────────────────────
    results = {
        "exp_name":      "openmax_ensemble",
        "n_test":        int(len(test_labels)),
        "n_osl":         int(len(osl_unknown)),
        "auroc_openmax": round(float(auroc_om),  4),
        "fpr95_openmax": round(float(fpr95_om),  4),
        "auroc_msp":     round(float(auroc_msp), 4),
        "fpr95_msp":     round(float(fpr95_msp), 4),
        "default_threshold": DEFAULT_TAU,
        "at_threshold": {
            "test_rejection_rate":   round(n_rejected / len(test_labels), 4),
            "osl_detection_rate":    round(osl_det_rate, 4),
            "f1_macro_accepted":     round(float(f1_acc), 4),
            "anoph_recall_full":     round(float(recall_full[anoph_idx]), 4),
            "anoph_recall_accepted": round(anoph_r_acc, 4),
        },
        "per_class_recall_full": {
            cls: round(float(recall_full[i]), 4) for i, cls in enumerate(CLASSES)
        },
        "threshold_sweep": sweep,
    }

    out_path = RESULTS_DIR / "metrics" / "openmax_ensemble_metrics.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    run()
