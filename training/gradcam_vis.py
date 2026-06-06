"""
gradcam_vis.py — Phase VI: Grad-CAM visualizations across the ensemble pipeline.

Models: Focal DenseNet-121 (Member A), Swin-Tiny (Member B),
        ConvNeXT-Tiny (Member C), MobileNetV3-Small (KD Student).

Narrative: same image shown through all 4 models — reveals what each
specialist attends to and whether compression preserves focus.

Output:
  results/gradcam/gradcam_grid.png  — main paper figure (4 rows x 5 cols)
  results/gradcam/<class>_<model>.png — individual overlays

Run:
    python training/gradcam_vis.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import timm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from config import (
    CKPT_FOCAL_DN121, CKPT_ENS_B, CKPT_ENS_C, CKPT_KD_FINAL,
    CLASSES, RESULTS_DIR, SEED, DATA_224,
)
from data.splits import make_splits

GRADCAM_DIR = RESULTS_DIR / "gradcam"
GRADCAM_DIR.mkdir(parents=True, exist_ok=True)

# Classes to show as rows (3 minority + 1 majority for contrast)
SHOW_CLASSES = [
    "anopheles",
    "aedes_japonicus_koreicus",
    "culiseta",
    "aedes_albopictus",
]

# Prefer clean AMID lab images where the class has them; HF-only otherwise
PREFER_AMID = {"aedes_japonicus_koreicus", "aedes_albopictus"}

MODEL_LABELS = [
    "Focal DenseNet-121\n(Member A)",
    "Swin-Tiny\n(Member B)",
    "ConvNeXT-Tiny\n(Member C)",
    "MobileNetV3\n(KD Student)",
]

# Friendly row labels
CLASS_LABELS = {
    "anopheles":                 "Anopheles",
    "aedes_japonicus_koreicus":  "Ae. japonicus",
    "culiseta":                  "Culiseta",
    "aedes_albopictus":          "Ae. albopictus",
}


# ── Reshape transform for Swin ────────────────────────────────────────────────
# timm 1.0.x Swin uses (B, H, W, C) internally — already spatial, just permute.
# Older timm used (B, H*W, C) — reshape first. Handle both.
def reshape_transform_swin(tensor):
    if tensor.ndim == 4:
        # (B, H, W, C) → (B, C, H, W)
        return tensor.permute(0, 3, 1, 2).contiguous()
    # (B, H*W, C) → (B, C, H, W)
    B, L, C = tensor.shape
    H = W = int(L ** 0.5)
    return tensor.reshape(B, H, W, C).permute(0, 3, 1, 2).contiguous()


# ── Model loading ─────────────────────────────────────────────────────────────
def load_models(device):
    n = len(CLASSES)
    dn121 = timm.create_model("densenet121",                  pretrained=False, num_classes=n).to(device)
    swin  = timm.create_model("swin_tiny_patch4_window7_224", pretrained=False, num_classes=n).to(device)
    cnxt  = timm.create_model("convnext_tiny",                pretrained=False, num_classes=n).to(device)
    mob   = timm.create_model("mobilenetv3_small_100",        pretrained=False, num_classes=n).to(device)

    dn121.load_state_dict(torch.load(CKPT_FOCAL_DN121, map_location=device, weights_only=True))
    swin.load_state_dict( torch.load(CKPT_ENS_B,       map_location=device, weights_only=True))
    cnxt.load_state_dict( torch.load(CKPT_ENS_C,       map_location=device, weights_only=True))
    mob.load_state_dict(  torch.load(CKPT_KD_FINAL,    map_location=device, weights_only=True))

    for m in [dn121, swin, cnxt, mob]:
        m.eval()

    return dn121, swin, cnxt, mob


# ── Target layers ─────────────────────────────────────────────────────────────
def get_target_layers(dn121, swin, cnxt, mob):
    return [
        [dn121.features.denseblock4],            # last dense block (B,C,H,W)
        [swin.layers[-1].blocks[-1].norm1],      # last Swin block norm (needs reshape)
        [cnxt.stages[-1].blocks[-1].conv_dw],    # last depthwise conv (B,C,H,W)
        [mob.blocks[-2][-1]],                    # last SE inverted-residual block (B,C,H,W)
    ]


# ── Helpers ───────────────────────────────────────────────────────────────────
def tensor_to_rgb(img_tensor):
    """Denormalize ImageNet-normalised tensor → float32 HWC [0,1]."""
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img  = img_tensor.cpu().numpy().transpose(1, 2, 0)
    img  = std * img + mean
    return np.clip(img, 0, 1)


def val_transform(img_pil, image_size=224):
    from torchvision import transforms
    tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])
    return tf(img_pil)


def select_images(df, models, device, use_confidence=True):
    """
    use_confidence=True  : pick highest-confidence correctly classified image,
                           preferring AMID source where available.
    use_confidence=False : pick randomly from test set (seed fixed).
    """
    test_df = df[df["split"] == "test"]
    selected = {}

    for cls in SHOW_CLASSES:
        cls_df = test_df[test_df["label"] == cls].copy()
        class_idx = CLASSES.index(cls)

        if not use_confidence:
            row = cls_df.sample(n=1, random_state=SEED).iloc[0]
            selected[cls] = DATA_224 / cls / row["filename"]
            print(f"  {cls}: {row['filename']}  (random)")
            continue

        # Prefer AMID source for cleaner backgrounds
        if cls in PREFER_AMID:
            amid_df = cls_df[cls_df["source"] == "amid"]
            if len(amid_df) > 0:
                cls_df = amid_df

        best_path = None
        best_conf = -1.0

        for _, row in cls_df.iterrows():
            img_path   = DATA_224 / cls / row["filename"]
            img_tensor = val_transform(Image.open(img_path).convert("RGB"))

            with torch.no_grad():
                inp = img_tensor.unsqueeze(0).to(device)
                probs = torch.stack([
                    torch.softmax(m(inp), dim=1) for m in models
                ]).mean(0)

            pred = probs.argmax(dim=1).item()
            conf = probs[0, class_idx].item()

            if pred == class_idx and conf > best_conf:
                best_conf = conf
                best_path = img_path

        if best_path is None:
            print(f"  WARNING: no correct prediction for {cls}, using fallback")
            row = cls_df.sample(n=1, random_state=SEED).iloc[0]
            best_path = DATA_224 / cls / row["filename"]

        selected[cls] = best_path
        print(f"  {cls}: {best_path.name}  (conf={best_conf:.3f})")

    return selected


def run_gradcam(model, target_layers, reshape, img_tensor, class_idx, device):
    """Return (H, W) CAM array for one image."""
    cam_obj = GradCAM(model=model, target_layers=target_layers,
                      reshape_transform=reshape)
    targets = [ClassifierOutputTarget(class_idx)]
    grayscale_cam = cam_obj(
        input_tensor=img_tensor.unsqueeze(0).to(device),
        targets=targets,
    )
    return grayscale_cam[0]   # (H, W)


# ── Main ──────────────────────────────────────────────────────────────────────
def run():
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    dn121, swin, cnxt, mob = load_models(device)
    models = [dn121, swin, cnxt, mob]
    target_layers_list = get_target_layers(dn121, swin, cnxt, mob)
    reshape_fns = [None, reshape_transform_swin, None, None]

    USE_CONFIDENCE = False   # ← toggle: True = best confident, False = random

    df = make_splits()
    print(f"Selecting images (use_confidence={USE_CONFIDENCE}) ...")
    selected = select_images(df, models, device, use_confidence=USE_CONFIDENCE)
    print()

    n_rows = len(SHOW_CLASSES)
    n_cols = len(models) + 1   # +1 for original image

    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(3.5 * n_cols, 3.5 * n_rows),
                             dpi=150)
    plt.subplots_adjust(hspace=0.04, wspace=0.04)

    # Column headers
    for col_idx, title in enumerate(["Original"] + MODEL_LABELS):
        axes[0, col_idx].set_title(title, fontsize=8, pad=6)

    for row_idx, cls in enumerate(SHOW_CLASSES):
        img_path  = selected[cls]
        class_idx = CLASSES.index(cls)

        img_pil    = Image.open(img_path).convert("RGB")
        img_tensor = val_transform(img_pil)
        img_rgb    = tensor_to_rgb(img_tensor)

        # Row label
        axes[row_idx, 0].set_ylabel(CLASS_LABELS[cls], fontsize=9,
                                    rotation=90, labelpad=8, va="center")

        # Original image (col 0)
        axes[row_idx, 0].imshow(img_rgb)
        axes[row_idx, 0].axis("off")

        # Grad-CAM overlays (cols 1–4)
        for col_idx, (model, tl, reshape) in enumerate(
                zip(models, target_layers_list, reshape_fns), start=1):

            model_short = ["dn121", "swin", "cnxt", "mob"][col_idx - 1]
            print(f"  GradCAM: {cls} × {model_short} ...", end=" ", flush=True)

            cam  = run_gradcam(model, tl, reshape, img_tensor, class_idx, device)
            overlay = show_cam_on_image(img_rgb, cam, use_rgb=True)

            axes[row_idx, col_idx].imshow(overlay)
            axes[row_idx, col_idx].axis("off")

            # Save individual overlay
            ind_path = GRADCAM_DIR / f"{cls}_{model_short}.png"
            Image.fromarray(overlay).save(ind_path)
            print("done")

    fig.suptitle(
        "Grad-CAM: Ensemble Member Attention Maps and KD Student",
        fontsize=11, y=1.005,
    )

    suffix   = "confident" if USE_CONFIDENCE else "random"
    out_path = GRADCAM_DIR / f"gradcam_grid_{suffix}.png"
    plt.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"\nSaved grid → {out_path}")
    print(f"Individual overlays → {GRADCAM_DIR}/")


if __name__ == "__main__":
    run()
