"""
dataset.py – MosquitoDataset and WeightedRandomSampler factory.
"""

from pathlib import Path
from typing import Optional, Literal

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import DATA_224, DATA_512, CLASS_TO_IDX


class MosquitoDataset(Dataset):
    """
    Parameters
    ----------
    split        : 'train' | 'val' | 'test' | 'osl'
    image_size   : 224 -> data_224/, 512 -> data_512/
    transform    : torchvision transform pipeline
    manifest_df  : pre-split DataFrame (output of make_splits())
    include_osl  : if True, include rows with split='osl'
    """

    def __init__(
        self,
        split: str,
        manifest_df: pd.DataFrame,
        image_size: int = 224,
        transform=None,
        include_osl: bool = False,
    ):
        self.transform  = transform
        self.img_root   = DATA_224 if image_size == 224 else DATA_512

        if include_osl:
            self.df = manifest_df[manifest_df["split"].isin([split, "osl"])].reset_index(drop=True)
        else:
            self.df = manifest_df[manifest_df["split"] == split].reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row   = self.df.iloc[idx]
        path  = self.img_root / row["label"] / row["filename"]
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        label = CLASS_TO_IDX.get(row["label"], -1)
        return image, label

    # ── Sampler factory ───────────────────────────────────────────────────────
    def make_weighted_sampler(
        self,
        mode: Literal["class", "source", "combined"] = "class",
        hf_w: float = 1.0,
        amid_w: float = 1.0,
    ) -> WeightedRandomSampler:
        """
        mode='class'    : weight = 1 / class_frequency  (fixes 109:1 imbalance)
        mode='source'   : weight = hf_w or amid_w per row
        mode='combined' : class_weight × source_weight
        """
        df = self.df

        # Class weights
        class_counts = df["label"].value_counts().to_dict()
        total        = len(df)
        class_w      = {cls: total / cnt for cls, cnt in class_counts.items()}
        per_sample_class_w = df["label"].map(class_w).values.astype(np.float64)

        if mode == "class":
            weights = per_sample_class_w

        elif mode == "source":
            per_sample_source_w = np.where(df["source"].values == "hf", hf_w, amid_w)
            weights = per_sample_source_w.astype(np.float64)

        elif mode == "combined":
            per_sample_source_w = np.where(df["source"].values == "hf", hf_w, amid_w)
            weights = per_sample_class_w * per_sample_source_w.astype(np.float64)

        else:
            raise ValueError(f"Unknown mode: {mode!r}")

        return WeightedRandomSampler(
            weights=torch.from_numpy(weights).double(),
            num_samples=len(weights),
            replacement=True,
        )
