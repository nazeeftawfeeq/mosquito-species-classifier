"""
eval_ood_methods.py – N4 extended: 5-method OOD detection comparison.

Methods evaluated (all applied to the same 3-member ensemble):
  MSP          1 - max(mean-softmax)              Hendrycks & Gimpel 2017
  MaxLogit     -max(mean-logit)                   Hendrycks et al. 2022
  Energy       -T*log(sum(exp(logit/T))), T=1     Liu et al. 2020
  Mahalanobis  min-class Mahalanobis distance      Lee et al. 2018
               (PCA-reduced embeddings, n_components=128)
  OpenMax      Weibull-penalised unknown score     Bendale & Boult 2016

OOD set: 8,261 AMID non-mosquito images (OSL partition).

Run:
    python training/eval_ood_methods.py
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
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data import Dataset, DataLoader

from config import (
    CKPT_FOCAL_DN121, CKPT_ENS_B, CKPT_ENS_C,
    CLASSES, NUM_WORKERS, PIN_MEMORY, RESULTS_DIR, SEED, OSL_DIR,
)
from data.splits import make_splits
from data.dataset import MosquitoDataset
from data.transforms import val_transforms

MEMBER_NAMES   = ["focal_dn121", "swin_tiny", "convnext_tiny"]
BATCH_SIZE     = 64
ENERGY_T       = 1.0
PCA_COMPONENTS = 128          # reduce embeddings before Mahalanobis fitting
OPENMAX_DIR    = RESULTS_DIR / "openmax"


# ── OSL dataset ───────────────────────────────────────────────────────────────

class OslDataset(Dataset):
    def __init__(self, transform=None):
        self.paths     = sorted(OSL_DIR.glob("*.jpg"))
        self.transform = transform
        assert len(self.paths) > 0, f"No images found in {OSL_DIR}"

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        return self.transform(img) if self.transform else img


# ── Feature extraction ────────────────────────────────────────────────────────

def extract_features(members, loader, device, is_osl=False):
    """
    Extract logits and penultimate embeddings for all members in one pass.

    Returns:
        logits_list : list of (N, C) arrays, one per member
        embs_list   : list of (N, D) arrays, one per member
        labels      : (N,) int array; -1 for OSL images
    """
    all_logits = [[] for _ in members]
    all_embs   = [[] for _ in members]
    all_labels = []

    with torch.no_grad():
        for batch in loader:
            if is_osl:
                images = batch.to(device)
                labels = np.full(images.size(0), -1)
            else:
                images, lbl = batch
                images = images.to(device)
                labels = lbl.numpy()

            for i, m in enumerate(members):
                feats  = m.forward_features(images)
                embs   = m.forward_head(feats, pre_logits=True).cpu().numpy()
                logits = m.forward_head(feats).cpu().numpy()
                all_logits[i].append(logits)
                all_embs[i].append(embs)

            all_labels.append(labels)

    return (
        [np.vstack(l) for l in all_logits],
        [np.vstack(e) for e in all_embs],
        np.concatenate(all_labels),
    )


# ── Scoring functions ─────────────────────────────────────────────────────────

def score_msp(logits_list):
    """1 - max(mean-softmax). Higher = more OOD."""
    probs    = [scipy_softmax(l, axis=1) for l in logits_list]
    ens_prob = np.stack(probs, axis=0).mean(axis=0)   # (N, C)
    return 1.0 - ens_prob.max(axis=1)


def score_maxlogit(logits_list):
    """-max(mean-logit). Higher = more OOD."""
    mean_logits = np.stack(logits_list, axis=0).mean(axis=0)  # (N, C)
    return -mean_logits.max(axis=1)


def score_energy(logits_list, T=ENERGY_T):
    """-T * log(sum(exp(logit/T))) on mean logits. Higher = more OOD."""
    mean_logits = np.stack(logits_list, axis=0).mean(axis=0)  # (N, C)
    return -T * np.log(np.exp(mean_logits / T).sum(axis=1))


def fit_pca(train_embs_list):
    """
    Fit one PCA per member on training embeddings.
    Reduces embedding dimension from 768/1024 → PCA_COMPONENTS (128).
    Fitted on training data only; same transform applied to test/OSL.
    """
    pcas = []
    for mi, embs in enumerate(train_embs_list):
        n_comp = min(PCA_COMPONENTS, embs.shape[1], embs.shape[0])
        pca = PCA(n_components=n_comp, whiten=True, random_state=42)
        pca.fit(embs)
        var_explained = pca.explained_variance_ratio_.sum()
        print(f"  {MEMBER_NAMES[mi]}: {embs.shape[1]}d → {n_comp}d  "
              f"({100*var_explained:.1f}% variance retained)")
        pcas.append(pca)
    return pcas


def apply_pca(embs_list, pcas):
    """Transform embeddings with fitted PCA objects."""
    return [pca.transform(embs) for pca, embs in zip(pcas, embs_list)]


def fit_mahalanobis(train_embs_list, train_labels):
    """
    Fit class-conditional Gaussian with tied covariance for each ensemble member.

    Returns list of (means, precision) tuples — one per member.
      means     : (C, D) class mean vectors
      precision : (D, D) inverse of the pooled covariance matrix
    """
    params = []
    C = len(CLASSES)

    for mi, embs in enumerate(train_embs_list):
        D = embs.shape[1]
        means = np.zeros((C, D))

        for c in range(C):
            mask = train_labels == c
            if mask.sum() > 0:
                means[c] = embs[mask].mean(axis=0)

        # Pooled (tied) covariance across all classes
        cov     = np.zeros((D, D))
        n_total = 0
        for c in range(C):
            mask = train_labels == c
            n_c  = mask.sum()
            if n_c > 1:
                diff    = embs[mask] - means[c]   # (n_c, D)
                cov    += diff.T @ diff
                n_total += n_c

        cov /= max(n_total - C, 1)
        precision = np.linalg.pinv(cov)           # pseudoinverse for stability

        dims = embs.shape[1]
        print(f"  Member {MEMBER_NAMES[mi]}: dim={dims}, "
              f"cov rank={np.linalg.matrix_rank(cov)}/{dims}")
        params.append((means, precision))

    return params


def score_mahalanobis(embs_list, mahal_params):
    """
    OOD score = mean across members of min-class squared Mahalanobis distance.
    Higher = more OOD.

    Uses the decomposition:
      (x-µ)^T P (x-µ) = xPx - 2*xP·µ + µPµ
    to avoid recomputing x^T P x per class.
    """
    member_scores = []

    for embs, (means, prec) in zip(embs_list, mahal_params):
        N, D = embs.shape
        C    = len(CLASSES)

        X_prec = embs @ prec              # (N, D)  — computed once per member
        xPx    = (X_prec * embs).sum(1)  # (N,)

        class_dists = np.zeros((N, C))
        for c in range(C):
            mu         = means[c]                      # (D,)
            xPmu       = X_prec @ mu                   # (N,)
            muPmu      = float(mu @ prec @ mu)         # scalar
            class_dists[:, c] = xPx - 2.0 * xPmu + muPmu

        member_scores.append(class_dists.min(axis=1))  # (N,) min over classes

    return np.stack(member_scores, axis=0).mean(axis=0)  # mean across members


def score_openmax(embs_list, logits_list, weibull_params):
    """
    OpenMax unknown score — max across members (same logic as openmax_eval.py).
    Requires weibull_params.json from openmax_fit.py.
    """
    def _weibull_arrays(wp_member):
        mavs   = np.stack([np.array(wp_member[c]["mav"])   for c in CLASSES])
        shapes = np.array([wp_member[c]["shape"]           for c in CLASSES])
        locs   = np.array([wp_member[c]["loc"]             for c in CLASSES])
        scales = np.array([wp_member[c]["scale"]           for c in CLASSES])
        return mavs, shapes, locs, scales

    def _unknown_score(embs, logits, mavs, shapes, locs, scales):
        dists     = np.linalg.norm(embs[:, None, :] - mavs[None, :, :], axis=2)
        ws        = weibull_min.cdf(dists, shapes, loc=locs, scale=scales)
        logit_hat = logits * (1 - ws)
        unk_logit = (logits * ws).sum(axis=1, keepdims=True)
        om_probs  = scipy_softmax(np.hstack([logit_hat, unk_logit]), axis=1)
        return om_probs[:, -1]

    member_scores = []
    for m_name, embs, logits in zip(MEMBER_NAMES, embs_list, logits_list):
        wp = weibull_params[m_name]
        mavs, shapes, locs, scales = _weibull_arrays(wp)
        member_scores.append(_unknown_score(embs, logits, mavs, shapes, locs, scales))

    return np.max(np.stack(member_scores, axis=0), axis=0)  # max across members


# ── Metric helpers ────────────────────────────────────────────────────────────

def fpr_at_tpr95(y_true, scores):
    fpr, tpr, _ = roc_curve(y_true, scores)
    idx = np.searchsorted(tpr, 0.95)
    return float(fpr[min(idx, len(fpr) - 1)])


def evaluate(name, binary, scores):
    auroc = roc_auc_score(binary, scores)
    fpr95 = fpr_at_tpr95(binary, scores)
    return auroc, fpr95


# ── Main ──────────────────────────────────────────────────────────────────────

def run():
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    # ── Load ensemble ─────────────────────────────────────────────────────────
    dn121 = timm.create_model("densenet121",                  pretrained=False, num_classes=len(CLASSES)).to(device)
    swin  = timm.create_model("swin_tiny_patch4_window7_224", pretrained=False, num_classes=len(CLASSES)).to(device)
    cnxt  = timm.create_model("convnext_tiny",                pretrained=False, num_classes=len(CLASSES)).to(device)

    dn121.load_state_dict(torch.load(CKPT_FOCAL_DN121, map_location=device, weights_only=True))
    swin.load_state_dict( torch.load(CKPT_ENS_B,       map_location=device, weights_only=True))
    cnxt.load_state_dict( torch.load(CKPT_ENS_C,       map_location=device, weights_only=True))

    members = [dn121, swin, cnxt]
    for m in members:
        m.eval()
    print("Ensemble loaded.")

    # ── Datasets ──────────────────────────────────────────────────────────────
    df       = make_splits()
    train_ds = MosquitoDataset("train", df, image_size=224, transform=val_transforms)
    test_ds  = MosquitoDataset("test",  df, image_size=224, transform=val_transforms)
    osl_ds   = OslDataset(transform=val_transforms)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)
    osl_loader   = DataLoader(osl_ds,   batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)

    print(f"Train: {len(train_ds):,} | Test: {len(test_ds):,} | OSL: {len(osl_ds):,}\n")

    # ── Extract features ──────────────────────────────────────────────────────
    print("Extracting training features (for Mahalanobis) ...")
    tr_logits, tr_embs, tr_labels = extract_features(members, train_loader, device)

    print("Extracting test features ...")
    te_logits, te_embs, te_labels = extract_features(members, test_loader,  device)

    print("Extracting OSL features ...")
    os_logits, os_embs, _         = extract_features(members, osl_loader,   device, is_osl=True)

    # ── PCA + Mahalanobis fitting ─────────────────────────────────────────────
    print(f"\nFitting PCA (n_components={PCA_COMPONENTS}) per member ...")
    pcas = fit_pca(tr_embs)

    tr_embs_pca = apply_pca(tr_embs, pcas)
    te_embs_pca = apply_pca(te_embs, pcas)
    os_embs_pca = apply_pca(os_embs, pcas)

    print("\nFitting Mahalanobis parameters on PCA-reduced embeddings ...")
    mahal_params = fit_mahalanobis(tr_embs_pca, tr_labels)

    # ── Load Weibull params for OpenMax ───────────────────────────────────────
    weibull_path = OPENMAX_DIR / "weibull_params.json"
    if weibull_path.exists():
        with open(weibull_path) as f:
            weibull_params = json.load(f)
        run_openmax = True
        print(f"\nWeibull params loaded from {weibull_path}")
    else:
        run_openmax = False
        print(f"\nWARNING: {weibull_path} not found — skipping OpenMax. "
              "Run openmax_fit.py first.")

    # ── Compute OOD scores ────────────────────────────────────────────────────
    print("\nScoring ...")
    scores = {}

    for split_name, logits_l, embs_l, embs_pca_l in [
        ("test", te_logits, te_embs, te_embs_pca),
        ("osl",  os_logits, os_embs, os_embs_pca),
    ]:
        scores[split_name] = {
            "msp":         score_msp(logits_l),
            "maxlogit":    score_maxlogit(logits_l),
            "energy":      score_energy(logits_l),
            "mahalanobis": score_mahalanobis(embs_pca_l, mahal_params),
        }
        if run_openmax:
            scores[split_name]["openmax"] = score_openmax(embs_l, logits_l, weibull_params)

    # ── AUROC / FPR95 ─────────────────────────────────────────────────────────
    # binary: 0 = in-distribution (test), 1 = OOD (osl)
    binary = np.concatenate([
        np.zeros(len(scores["test"]["msp"])),
        np.ones( len(scores["osl"]["msp"])),
    ])

    methods = ["msp", "maxlogit", "energy", "mahalanobis"]
    if run_openmax:
        methods.append("openmax")

    results = {}
    sep = "=" * 52
    print(f"\n{sep}")
    print("  N4 OOD DETECTION — METHOD COMPARISON")
    print(sep)
    print(f"  {'Method':<16} {'AUROC':>7}  {'FPR95':>7}")
    print(f"  {'-'*36}")

    for method in methods:
        combined = np.concatenate([scores["test"][method], scores["osl"][method]])
        auroc, fpr95 = evaluate(method, binary, combined)
        results[method] = {"auroc": round(auroc, 4), "fpr95": round(fpr95, 4)}
        print(f"  {method.capitalize():<16} {auroc:7.4f}  {fpr95:7.4f}")

    print(sep)
    print(f"\n  Test set : {len(te_labels):,} images")
    print(f"  OSL set  : {len(os_logits[0]):,} images")

    # ── Save ──────────────────────────────────────────────────────────────────
    out = {
        "exp_name":   "ood_methods_comparison",
        "n_test":     int(len(te_labels)),
        "n_osl":      int(len(os_logits[0])),
        "energy_T":   ENERGY_T,
        "methods":    results,
    }
    out_path = RESULTS_DIR / "metrics" / "ood_methods_comparison.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    run()
