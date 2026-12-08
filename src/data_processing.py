"""Load, deduplicate and split the image dataset."""
import hashlib
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

from .feature_extraction import CLASS_NAMES, IMAGE_EXTENSIONS


def load_and_clean_data(data_path="data/raw"):
    root = Path(data_path)
    if not root.exists():
        raise FileNotFoundError(f"Dataset folder not found: {root}")

    rows = []
    for label in CLASS_NAMES:
        class_dir = root / label
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Expected class folder: {class_dir}")
        for path in sorted(class_dir.rglob("*")):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                rows.append({"filepath": str(path), "label": label})

    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError(f"No images found under {root}/intact and {root}/damaged")

    df["md5"] = df["filepath"].map(
        lambda p: hashlib.md5(Path(p).read_bytes()).hexdigest()
    )
    duplicated = df[df["md5"].duplicated(keep=False)]
    conflicting = (
        duplicated.groupby("md5")["label"].nunique().loc[lambda s: s > 1].index
    )
    clean = (
        df[~df["md5"].isin(conflicting)]
        .drop_duplicates("md5", keep="first")
        .drop(columns="md5")
        .reset_index(drop=True)
    )
    print(f"Images found: {len(df)}; after exact deduplication: {len(clean)}")
    print(clean["label"].value_counts().reindex(CLASS_NAMES, fill_value=0))
    return clean


def split_dataset(df, random_state=42):
    """Stratified 70/15/15 split: train/validation/test."""
    labels = df["label"].map({"intact": 0, "damaged": 1})
    indices = range(len(df))
    train_idx, temp_idx = train_test_split(
        list(indices), test_size=0.30, random_state=random_state, stratify=labels
    )
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=0.50, random_state=random_state,
        stratify=labels.iloc[temp_idx]
    )

    def subset(idx):
        part = df.iloc[idx]
        x = part["filepath"].reset_index(drop=True)
        y = part["label"].map({"intact": 0, "damaged": 1}).reset_index(drop=True)
        return x, y

    X_train, y_train = subset(train_idx)
    X_val, y_val = subset(val_idx)
    X_test, y_test = subset(test_idx)
    print(f"Train: {len(X_train)} ({len(X_train)/len(df):.1%})")
    print(f"Validation: {len(X_val)} ({len(X_val)/len(df):.1%})")
    print(f"Test: {len(X_test)} ({len(X_test)/len(df):.1%})")
    return X_train, X_val, X_test, y_train, y_val, y_test
