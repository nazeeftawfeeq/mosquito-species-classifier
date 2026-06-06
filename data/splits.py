"""
splits.py – stratified split on (label, source) with class-specific ratios.
Returns the manifest DataFrame with a 'split' column added.
OSL rows (split_set='osl') get split='osl' and are never in train/val/test.
No files are written – purely in-memory.

Rare classes (n < 150 or hard to evaluate reliably) use 60/10/30 to give
more test samples for reliable recall estimation.
All other classes use the standard 70/15/15.
"""

import pandas as pd
from sklearn.model_selection import train_test_split

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import MANIFEST_CSV, TRAIN_FRAC, VAL_FRAC, SEED

# Classes with too few test samples under 70/15/15 for reliable recall measurement
RARE_CLASSES    = {"anopheles", "aedes_japonicus_koreicus", "culiseta"}
RARE_TRAIN_FRAC = 0.60
RARE_VAL_FRAC   = 0.10


def make_splits(manifest_path=MANIFEST_CSV, seed=SEED) -> pd.DataFrame:
    df = pd.read_csv(manifest_path)

    # OSL rows stay as-is
    osl_mask = df["split_set"] == "osl"
    df.loc[osl_mask, "split"] = "osl"

    cls_df = df[~osl_mask].copy()

    for label in cls_df["label"].unique():
        grp = cls_df[cls_df["label"] == label]

        if label in RARE_CLASSES:
            t_frac = RARE_TRAIN_FRAC
            v_frac = RARE_VAL_FRAC
        else:
            t_frac = TRAIN_FRAC
            v_frac = VAL_FRAC

        holdout_frac = 1.0 - t_frac

        # Stratify on source if more than one source exists for this label
        strat = grp["source"] if grp["source"].nunique() > 1 else None

        train_idx, temp_idx = train_test_split(
            grp.index,
            test_size=holdout_frac,
            stratify=strat,
            random_state=seed,
        )

        temp_grp  = cls_df.loc[temp_idx]
        strat_temp = temp_grp["source"] if temp_grp["source"].nunique() > 1 else None

        val_frac_of_temp = v_frac / holdout_frac
        val_idx, test_idx = train_test_split(
            temp_idx,
            test_size=1.0 - val_frac_of_temp,
            stratify=strat_temp,
            random_state=seed,
        )

        df.loc[train_idx, "split"] = "train"
        df.loc[val_idx,   "split"] = "val"
        df.loc[test_idx,  "split"] = "test"

    return df
