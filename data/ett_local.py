"""
Local preprocessing for ETT-small (ETTm1/ETTm2/ETTh1/ETTh2) from CSV files.
This overrides benchpots.datasets.preprocess_ett to avoid empty val/test splits.
"""

import os
import pandas as pd
from sklearn.preprocessing import StandardScaler

from benchpots.utils.logging import logger, print_final_dataset_info
from benchpots.utils.missingness import create_missingness
from benchpots.utils.sliding import sliding_window


def _load_ett_csv(local_root: str, subset: str) -> pd.DataFrame:
    # subset: ETTm1 / ETTm2 / ETTh1 / ETTh2
    file_path = os.path.join(local_root, "ETT-small", f"{subset}.csv")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"ETT csv not found: {file_path}")

    df = pd.read_csv(file_path)

    # try to find time column
    time_col = None
    for cand in ["date", "datetime", "time", "timestamp"]:
        if cand in df.columns:
            time_col = cand
            break

    if time_col is None:
        raise ValueError(f"Cannot find time column in {file_path}. Columns={df.columns.tolist()}")

    df[time_col] = pd.to_datetime(df[time_col])
    df = df.set_index(time_col).sort_index()
    return df


def preprocess_ett(
    subset,
    rate,
    n_steps,
    pattern: str = "point",
    local_path: str = None,
    split: tuple = (0.7, 0.1, 0.2),  # train/val/test ratios
    **kwargs,
) -> dict:
    """
    Load and preprocess ETT from local CSV.
    """
    all_subset_names = ["ETTm1", "ETTm2", "ETTh1", "ETTh2"]
    assert subset in all_subset_names, f"subset should be one of {all_subset_names}, but got {subset}"
    assert 0 <= rate < 1, f"rate must be in [0, 1), but got {rate}"
    assert n_steps > 0, f"n_steps must be > 0, but got {n_steps}"

    if local_path is None:
        # project_root/data/all_datasets
        here = os.path.abspath(os.path.dirname(__file__))
        local_path = os.path.join(here, "all_datasets")

    df = _load_ett_csv(local_path, subset)

    feature_names = df.columns.tolist()
    df["datetime"] = pd.to_datetime(df.index)

    # ---- row-based split to avoid empty val/test ----
    n = len(df)
    train_end = int(n * split[0])
    val_end = int(n * (split[0] + split[1]))

    train_set = df.iloc[:train_end]
    val_set = df.iloc[train_end:val_end]
    test_set = df.iloc[val_end:]

    logger.info(f"[ETT-local] split sizes: train={len(train_set)}, val={len(val_set)}, test={len(test_set)}")

    scaler = StandardScaler()
    train_set_X = scaler.fit_transform(train_set.loc[:, feature_names])
    val_set_X = scaler.transform(val_set.loc[:, feature_names])
    test_set_X = scaler.transform(test_set.loc[:, feature_names])

    train_X = sliding_window(train_set_X, n_steps)
    val_X = sliding_window(val_set_X, n_steps)
    test_X = sliding_window(test_set_X, n_steps)

    processed_dataset = {
        "n_steps": n_steps,
        "n_features": train_X.shape[-1],
        "scaler": scaler,
        "train_X": train_X,
        "val_X": val_X,
        "test_X": test_X,
    }

    if rate > 0:
        train_X_ori = train_X
        val_X_ori = val_X
        test_X_ori = test_X

        train_X = create_missingness(train_X, rate, pattern, **kwargs)
        val_X = create_missingness(val_X, rate, pattern, **kwargs)
        test_X = create_missingness(test_X, rate, pattern, **kwargs)

        processed_dataset["train_X"] = train_X
        processed_dataset["train_X_ori"] = train_X_ori

        processed_dataset["val_X"] = val_X
        processed_dataset["val_X_ori"] = val_X_ori

        processed_dataset["test_X"] = test_X
        processed_dataset["test_X_ori"] = test_X_ori
    else:
        logger.warning("rate is 0, no missing values are artificially added.")

    print_final_dataset_info(train_X, val_X, test_X)
    return processed_dataset
