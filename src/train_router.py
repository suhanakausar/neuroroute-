import os
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.router import DEFAULT_ROUTER_PATH, TIER_ORDER, LearnedRouter

TRAIN_CSV = os.path.join("data", "train.csv")
RESULTS_TRAIN_CSV = os.path.join("data", "results_train.csv")


def load_training_frame(train_path: str = TRAIN_CSV, results_path: str = RESULTS_TRAIN_CSV) -> pd.DataFrame:
    train_df = pd.read_csv(train_path)
    results_df = pd.read_csv(results_path)

    pivoted = results_df.pivot_table(
        index="id",
        columns="tier",
        values="correct",
        aggfunc="first",
    )
    pivoted.columns = [f"correct_{col}" for col in pivoted.columns]
    merged = train_df.merge(pivoted, on="id", how="inner")

    required_cols = [f"correct_{tier}" for tier in TIER_ORDER]
    merged = merged.dropna(subset=required_cols).reset_index(drop=True)
    for col in required_cols:
        merged[col] = merged[col].astype(int)
    return merged


def print_calibration_report(y_true: np.ndarray, y_prob: np.ndarray, tier: str) -> None:
    acc = float(np.mean((y_prob >= 0.5).astype(int) == y_true))
    mean_pred = float(np.mean(y_prob))
    mean_obs = float(np.mean(y_true))
    print(f"  {tier:6s} | val_acc={acc:.3f} | mean_pred={mean_pred:.3f} vs actual={mean_obs:.3f}")

    bins = [(0.0, 0.5), (0.5, 0.8), (0.8, 1.01)]
    for lo, hi in bins:
        mask = (y_prob >= lo) & (y_prob < hi)
        if np.any(mask):
            p_avg = float(np.mean(y_prob[mask]))
            o_avg = float(np.mean(y_true[mask]))
            count = int(np.sum(mask))
            print(f"    bin [{lo:.1f}, {min(hi, 1.0):.1f}): n={count:3d}, pred={p_avg:.3f}, actual={o_avg:.3f}")


def main() -> int:
    if not os.path.exists(TRAIN_CSV) or not os.path.exists(RESULTS_TRAIN_CSV):
        print(
            "Training data not found (need data/train.csv and data/results_train.csv).\n"
            "Run data collection first:\n"
            "  python src/build_dataset.py\n"
            "  python src/run_all_tiers.py --split train"
        )
        return 0

    df = load_training_frame()
    if len(df) < 10:
        print(f"Not enough complete rows in {RESULTS_TRAIN_CSV} to split/train (found {len(df)}).")
        return 0

    questions = df["question"].astype(str).tolist()
    indices = np.arange(len(df))
    train_idx, val_idx = train_test_split(indices, test_size=0.20, random_state=42)

    train_q = [questions[i] for i in train_idx]
    val_q = [questions[i] for i in val_idx]
    train_labels = {
        tier: df.iloc[train_idx][f"correct_{tier}"].tolist()
        for tier in TIER_ORDER
    }

    val_router = LearnedRouter().fit(train_q, train_labels)
    val_preds = {tier: [] for tier in TIER_ORDER}
    for q in val_q:
        p = val_router.predict_proba(q)
        for tier in TIER_ORDER:
            val_preds[tier].append(p[tier])

    print(f"Validation check on {len(val_idx)} held-out training questions:")
    for tier in TIER_ORDER:
        y_true = df.iloc[val_idx][f"correct_{tier}"].to_numpy(dtype=int)
        y_prob = np.asarray(val_preds[tier], dtype=float)
        print_calibration_report(y_true, y_prob, tier)

    # Fit final router on full training split and save to data/router.pkl
    full_labels = {tier: df[f"correct_{tier}"].tolist() for tier in TIER_ORDER}
    final_router = LearnedRouter().fit(questions, full_labels)
    final_router.save(DEFAULT_ROUTER_PATH)
    print(f"Saved trained LearnedRouter to {DEFAULT_ROUTER_PATH} ({len(df)} training rows).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
