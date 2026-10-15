"""Preprocessing of the official UNSW-NB15 train/test partition.

Part 1 - Cleaning (decision log, 2026-10-15):
1. Remove every row of a group with identical features and contradictory binary labels.
2. Keep one copy of each repeated row, inside train and inside test separately.
3. Remove from test every row whose features already appear in the ORIGINAL train set.

Part 2 - Model input (decision log, 2026-10-15):
4. Split the clean train set into train (80%) and validation (20%), stratified by attack family.
5. Drop id, stcpb and dtcpb (40 features remain: 37 numeric, 3 categorical).
6. Categorical columns: keep the values that cover 99% of TRAIN rows, map the rest to "other",
   and one-hot encode. Result: 37 numeric + 19 binary = 56 columns.
Every rule is learned on the train part only and applied unchanged to validation and test.
Scaling is not done here: it lives inside each model pipeline.

Run from the repository root:
    python src/preprocessing.py
"""

import json  # saves the learned category levels as a readable text file
from pathlib import Path  # handles file paths in a way that works on any operating system

import pandas as pd  # library for tables (DataFrames)
from sklearn.model_selection import train_test_split  # splits a table into two parts

SEED = 42  # fixed random seed used everywhere in the project

# Repository root: this file lives in src/, so the root is one level up
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"              # original files, never modified
PROCESSED = ROOT / "data" / "processed"  # generated files, recreated by this script

TRAIN_FILE = "UNSW_NB15_training-set.csv"
TEST_FILE = "UNSW_NB15_testing-set.csv"

# Columns that are not flow features: row identifier and the two labels
NON_FEATURES = ["id", "attack_cat", "label"]
LABELS = ["label", "attack_cat"]

# Columns removed before modelling (decision log): row number and random TCP sequence numbers
DROP = ["id", "stcpb", "dtcpb"]
CATEGORICAL = ["proto", "service", "state"]   # text columns that need one-hot encoding
TTL_COLS = ["sttl", "dttl", "ct_state_ttl"]   # TTL shortcut columns, used for the ablation
COVERAGE = 0.99                               # share of train rows the kept categories must cover
OTHER = "other"                               # name of the group for rare or unseen values
VAL_SIZE = 0.20                               # share of the clean train set used as validation


# ---------------------------------------------------------------- Part 1: cleaning

def load_raw():
    """Read the official train and test CSV files and return them as two DataFrames."""
    train = pd.read_csv(RAW / TRAIN_FILE)  # read_csv: turns a CSV file into a DataFrame
    test = pd.read_csv(RAW / TEST_FILE)
    return train, test


def feature_columns(df):
    """Return the list of the 42 flow feature columns (everything except id and labels)."""
    return [c for c in df.columns if c not in NON_FEATURES]


def remove_conflicts(df, features):
    """Drop every row whose group of identical features has more than one binary label."""
    # transform("nunique"): for each row, the number of distinct labels in its group
    n_labels = df.groupby(features, dropna=False)["label"].transform("nunique")
    return df[n_labels == 1]


def clean_partition(df, features):
    """Remove label conflicts first, then keep the first copy of each repeated row."""
    no_conflicts = remove_conflicts(df, features)
    # drop_duplicates: keeps the first appearance of each feature combination
    return no_conflicts.drop_duplicates(subset=features, keep="first")


def remove_seen_in_train(test_df, train_original, features):
    """Drop test rows whose features appear anywhere in the original (uncleaned) train set."""
    seen = train_original[features].drop_duplicates()  # unique feature rows of train
    # indicator=True adds "_merge"; "left_only" means the test row does not exist in train
    marked = test_df.merge(seen, on=features, how="left", indicator=True)
    return marked[marked["_merge"] == "left_only"].drop(columns="_merge")


# ---------------------------------------------------------------- Part 2: model input

def fit_category_levels(train_df):
    """Learn, from train only, which values of each categorical column are kept."""
    levels = {}
    for col in CATEGORICAL:
        # value_counts(normalize=True): share of rows of each value, from most to least frequent
        shares = train_df[col].value_counts(normalize=True)
        # keep values until their cumulative share reaches COVERAGE (the value that crosses it is kept)
        n_keep = int((shares.cumsum() < COVERAGE).sum()) + 1
        levels[col] = shares.index[:n_keep].tolist()
    return levels


def encode(df, levels):
    """Drop unused columns, map rare or unseen categories to 'other' and one-hot encode them."""
    X = df.drop(columns=DROP + LABELS)  # keep only the 40 model features
    for col in CATEGORICAL:
        kept = levels[col]
        # where: keep the value if it is in the kept list, otherwise replace it with OTHER
        values = X[col].where(X[col].isin(kept), OTHER)
        # Categorical with a fixed list of categories: every split gets exactly the same columns
        X[col] = pd.Categorical(values, categories=kept + [OTHER])
    # get_dummies: one 0/1 column per category, named like "proto_tcp"
    return pd.get_dummies(X, columns=CATEGORICAL, dtype=int)


def save_split(X, df, name):
    """Save the feature matrix and its two label columns for one split."""
    out = X.copy()
    out["label"] = df["label"].to_numpy()          # binary label: 1 = attack, 0 = normal
    out["attack_cat"] = df["attack_cat"].to_numpy()  # attack family, used for per-family results
    out.to_csv(PROCESSED / f"{name}.csv", index=False)  # index=False: no extra index column


def summary(df, name):
    """Print row count and the share of attack and normal rows of a DataFrame."""
    n = len(df)
    attacks = int(df["label"].sum())  # label is 1 for attacks, so the sum counts attacks
    print(f"{name:<15} {n:>8,} rows | attacks: {attacks:>7,} ({attacks / n:.1%}) "
          f"| normal: {n - attacks:>7,} ({(n - attacks) / n:.1%})")


def main():
    """Run cleaning, split, encoding, and save every split to data/processed/."""
    train, test = load_raw()
    features = feature_columns(train)
    assert len(features) == 42, f"Expected 42 features, found {len(features)}"  # safety check

    # Part 1: cleaning
    train_clean = clean_partition(train, features)
    test_clean = remove_seen_in_train(clean_partition(test, features), train, features)

    # Part 2: split the clean train set; stratify by attack family so small families
    # (Worms, Backdoor) appear in both parts with the same proportion
    train_part, val_part = train_test_split(
        train_clean, test_size=VAL_SIZE, stratify=train_clean["attack_cat"], random_state=SEED)

    levels = fit_category_levels(train_part)  # learned on the train part only

    PROCESSED.mkdir(parents=True, exist_ok=True)  # create the folder if it does not exist
    splits = {
        "train": train_part,          # used to fit models
        "val": val_part,              # used to choose the threshold and compare models
        "test": test_clean,           # main evaluation, used once at the end
        "test_official": test,        # full official test set, reported only for comparability
    }
    n_cols = None
    for name, df in splits.items():
        X = encode(df, levels)
        if n_cols is None:
            n_cols = X.shape[1]
        assert X.shape[1] == n_cols, f"{name} has {X.shape[1]} columns, expected {n_cols}"
        save_split(X, df, name)
        summary(df, name)

    # Save the learned levels: the edge deployment (phase 4) must encode flows the same way
    with open(PROCESSED / "category_levels.json", "w") as f:
        json.dump(levels, f, indent=2)

    print(f"Model input columns: {n_cols}")
    for col, kept in levels.items():
        print(f"  {col}: {kept} + ['{OTHER}']")
    print(f"Saved to {PROCESSED}")


# Runs main() only when the file is executed directly, not when it is imported
if __name__ == "__main__":
    main()