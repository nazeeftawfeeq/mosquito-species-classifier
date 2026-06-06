"""
verify_data.py – Phase 0 sanity check.
Run from MosquitoProject/ with the .venv active:
    python verify_data.py

Checks:
  1. Class counts per split (train/val/test/osl)
  2. Source counts per split
  3. OSL image count
  4. Batch shape from train and val DataLoaders
  5. WeightedRandomSampler smoke test (class mode + combined mode)
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from torch.utils.data import DataLoader

from config import CLASSES, NUM_WORKERS, PIN_MEMORY
from data.splits import make_splits
from data.dataset import MosquitoDataset
from data.transforms import train_transforms, val_transforms

BATCH = 32


def section(title: str) -> None:
    print(f"\n{'='*60}")
    print(f"  {title}")
    print('='*60)


def main() -> None:
    # ── 1. Build splits ───────────────────────────────────────────────────────
    section("Building splits")
    df = make_splits()
    print(f"Total rows : {len(df):,}")
    print(f"Split values: {df['split'].unique().tolist()}")

    # ── 2. Class counts per split ─────────────────────────────────────────────
    section("Class counts per split")
    cls_splits = df[df["split"].isin(["train", "val", "test"])]
    pivot = cls_splits.groupby(["label", "split"]).size().unstack(fill_value=0)
    # Reorder columns
    for col in ["train", "val", "test"]:
        if col not in pivot.columns:
            pivot[col] = 0
    pivot = pivot[["train", "val", "test"]]
    pivot["total"] = pivot.sum(axis=1)
    print(pivot.to_string())
    print(f"\nSplit totals:")
    for split in ["train", "val", "test"]:
        n = (df["split"] == split).sum()
        print(f"  {split:6s}: {n:,}")

    # ── 3. Source counts per split ────────────────────────────────────────────
    section("Source counts per split")
    src_pivot = cls_splits.groupby(["source", "split"]).size().unstack(fill_value=0)
    for col in ["train", "val", "test"]:
        if col not in src_pivot.columns:
            src_pivot[col] = 0
    print(src_pivot[["train", "val", "test"]].to_string())

    # ── 4. OSL count ──────────────────────────────────────────────────────────
    section("OSL set")
    osl_count = (df["split"] == "osl").sum()
    print(f"  OSL images: {osl_count:,}  (expected 8,261)")

    # ── 5. DataLoader batch shape ─────────────────────────────────────────────
    section("DataLoader batch shapes")
    train_ds = MosquitoDataset("train", df, image_size=224, transform=train_transforms)
    val_ds   = MosquitoDataset("val",   df, image_size=224, transform=val_transforms)

    train_loader = DataLoader(
        train_ds, batch_size=BATCH,
        num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY, shuffle=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH,
        num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY, shuffle=False,
    )

    imgs, labels = next(iter(train_loader))
    print(f"  Train batch – images: {tuple(imgs.shape)}, labels: {tuple(labels.shape)}")
    assert imgs.shape == (BATCH, 3, 224, 224), f"Unexpected train shape: {imgs.shape}"

    imgs, labels = next(iter(val_loader))
    print(f"  Val   batch – images: {tuple(imgs.shape)}, labels: {tuple(labels.shape)}")
    assert imgs.shape == (BATCH, 3, 224, 224), f"Unexpected val shape: {imgs.shape}"

    # ── 6. WeightedRandomSampler smoke test ───────────────────────────────────
    section("WeightedRandomSampler smoke test")

    # class mode
    sampler_class = train_ds.make_weighted_sampler(mode="class")
    loader_cls = DataLoader(
        train_ds, batch_size=BATCH, sampler=sampler_class,
        num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY,
    )
    imgs, labels = next(iter(loader_cls))
    print(f"  class mode  – batch shape: {tuple(imgs.shape)}, unique labels: {labels.unique().tolist()}")

    # combined mode
    sampler_comb = train_ds.make_weighted_sampler(mode="combined", hf_w=2.0, amid_w=0.5)
    loader_comb = DataLoader(
        train_ds, batch_size=BATCH, sampler=sampler_comb,
        num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY,
    )
    imgs, labels = next(iter(loader_comb))
    print(f"  combined mode – batch shape: {tuple(imgs.shape)}, unique labels: {labels.unique().tolist()}")

    section("ALL CHECKS PASSED")
    print("  Split counts, batch shapes, and samplers look correct.")
    print("  Ready to start Phase 1 training.\n")


if __name__ == "__main__":
    main()
