"""Sensitivity of the cleaning to the deduplication key (AUDIT.md, finding 1).

The cleaning in src/preprocessing.py finds duplicates on 42 columns, which include stcpb and
dtcpb. The models drop those two columns (40 remain) and the VQC uses 4. This script counts
what the 42-column key leaves behind:
  [1] duplicate and label-conflict groups inside train_clean on the 40 model columns
  [2] validation rows whose 40-column vector also appears in the training part (seed 42)
  [3] clean-test rows whose 40-column vector also appears in the original train file
  [4] distinct 4-angle vectors in each VQC subset, mixed-label groups and overlap with the
      2,000 training rows
It prints counts only: no rows, no metrics, no model is trained or scored. Nothing is written.
Test rows are only counted; no decision in the protocol depends on this output.

Usage, from the repository root:  python -m scripts.dedup_sensitivity
"""
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.preprocessing import (DROP, LABELS, VAL_SIZE, clean_partition, feature_columns,
                               load_raw, remove_seen_in_train)
from src.reduction import to_angles

SEED = 42                                        # same split as src/preprocessing.py
DATA = Path("data/processed")
INPUT_JSON = Path("models/vqc_input.json")       # VQC columns, scaler and subsample positions
EVAL_JSON = Path("models/vqc_eval_split.json")   # evaluation set positions inside val.csv


def groups(df, key):
    # groups: one row per distinct combination of `key`, with its size and its lowest and
    # highest binary label (lo != hi means the group has both labels)
    return (df.groupby(key, dropna=False)["label"]
              .agg(n="size", lo="min", hi="max").reset_index())


def group_counts(df, key):
    # group_counts: counts that describe repetition of `key` inside one table
    g = groups(df, key)
    dup, mixed = g[g["n"] > 1], g[g["lo"] != g["hi"]]
    return {"rows": len(df), "distinct": len(g),
            "dup_groups": len(dup), "rows_in_dup_groups": int(dup["n"].sum()),
            "surplus_rows": len(df) - len(g),
            "mixed_label_groups": len(mixed), "rows_in_mixed_groups": int(mixed["n"].sum())}


def overlap_counts(df, ref, key):
    # overlap_counts: how many rows of `df` have a `key` vector that also exists in `ref`,
    # and how many of those meet the opposite label in `ref`
    g = groups(ref, key).drop(columns="n")
    m = df[key + ["label"]].merge(g, on=key, how="left")      # NaN keys match each other in merge
    seen = m["lo"].notna()
    opposite = seen & (((m["label"] == 1) & (m["lo"] == 0)) | ((m["label"] == 0) & (m["hi"] == 1)))
    return {"rows": len(df), "seen_in_ref": int(seen.sum()), "share_seen": float(seen.mean()),
            "seen_with_opposite_label": int(opposite.sum())}


def show(title, counts):
    # show: prints one dict of counts on one line; shares with 4 decimals, integers with commas
    body = ", ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v:,}"
                     for k, v in counts.items())
    print(f"  {title:<28} {body}")


def angle_table(csv_name, positions, scaler):
    # angle_table: the 4 angles the VQC receives for the stored row positions, plus the label
    df = pd.read_csv(DATA / csv_name).iloc[positions]
    out = pd.DataFrame(to_angles(df, scaler), columns=scaler["columns"])
    out["label"] = df["label"].to_numpy()
    return out


def main():
    # main: rebuilds the cleaning and the seed-42 split in the original columns and prints [1]-[4]
    train, test = load_raw()                                  # read-only
    key42 = feature_columns(train)                            # key used by the cleaning
    key40 = [c for c in key42 if c not in DROP]               # columns the models receive
    assert len(key42) == 42 and len(key40) == 40, (len(key42), len(key40))

    train_clean = clean_partition(train, key42)
    test_clean = remove_seen_in_train(clean_partition(test, key42), train, key42)
    tr, va = train_test_split(train_clean, test_size=VAL_SIZE,
                              stratify=train_clean["attack_cat"], random_state=SEED)
    # Same tables as the pipeline: row counts must match the files written by preprocessing.py
    for name, df in (("train", tr), ("val", va), ("test", test_clean)):
        saved = pd.read_csv(DATA / f"{name}.csv", usecols=LABELS)
        assert len(saved) == len(df) and (saved["label"].to_numpy() == df["label"].to_numpy()).all(), \
            f"{name}: rebuilt table differs from data/processed/{name}.csv"

    print("[1] train_clean, repetition by key")
    show("42 columns (cleaning key)", group_counts(train_clean, key42))
    show("40 columns (model input)", group_counts(train_clean, key40))

    print("[2] validation rows also present in the training part (seed 42)")
    show("42 columns", overlap_counts(va, tr, key42))
    show("40 columns", overlap_counts(va, tr, key40))

    print("[3] clean-test rows also present in train")
    show("42 col, original train", overlap_counts(test_clean, train, key42))
    show("40 col, original train", overlap_counts(test_clean, train, key40))
    show("40 col, training part", overlap_counts(test_clean, tr, key40))

    spec = json.loads(INPUT_JSON.read_text())
    cols, scaler = spec["columns"], spec["scaler"]
    subsets = {name: angle_table(s["file"], s["positions"], scaler)
               for name, s in spec["subsets"].items()}
    ev = json.loads(EVAL_JSON.read_text())["eval"]
    subsets["eval"] = angle_table(ev["file"], ev["positions"], scaler)

    print(f"[4] VQC subsets, {len(cols)} angles {cols}")
    for name in ("train", "val", "eval", "test"):
        show(f"{name}: repetition", group_counts(subsets[name], cols))
    for name in ("val", "eval", "test"):
        show(f"{name}: seen in train 2,000", overlap_counts(subsets[name], subsets["train"], cols))


if __name__ == "__main__":
    main()
