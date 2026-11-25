"""Duplicate counts of the UNSW-NB15 official train/test CSV files (docs/AUDIT.md, finding 10).

scripts/check_data.py counts duplicated rows over all columns. The `id` column is unique per
row, so that count is always 0. This script repeats the count without `id`, so that it measures
real repeated flows. It is read-only and writes nothing; scripts/check_data.py is not changed.

Counts per file (a row is a duplicate if an earlier row has the same values in the given columns):
  - features + labels: all columns except id
  - features only: all columns except id, label and attack_cat
  - features only, without stcpb and dtcpb (random TCP sequence numbers, dropped before modelling)
  - conflicting groups: groups of identical features (without stcpb and dtcpb) whose rows carry
    both binary labels, and the number of rows in those groups
The files start with a UTF-8 byte order mark, so they are read with encoding="utf-8-sig".
Run from the repository root: python -m scripts.check_duplicates
"""

from pathlib import Path

import pandas as pd

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
FILES = {"train": RAW_DIR / "UNSW_NB15_training-set.csv",
         "test": RAW_DIR / "UNSW_NB15_testing-set.csv"}
LABELS = ["label", "attack_cat"]
SEQ = ["stcpb", "dtcpb"]


def counts(df):
    # counts: duplicate rows under each column set and label-conflict groups
    feats = [c for c in df.columns if c not in ["id"] + LABELS]
    feats_noseq = [c for c in feats if c not in SEQ]
    n_lab = df.groupby(feats_noseq, dropna=False)["label"].transform("nunique")
    conflict = df[n_lab > 1]
    n_groups = conflict.groupby(feats_noseq, dropna=False).ngroups if len(conflict) else 0
    return {"rows": len(df),
            "dup_features_and_labels": int(df.duplicated(subset=feats + LABELS).sum()),
            "dup_features_only": int(df.duplicated(subset=feats).sum()),
            "dup_features_without_stcpb_dtcpb": int(df.duplicated(subset=feats_noseq).sum()),
            "conflicting_label_groups": int(n_groups),
            "rows_in_conflicting_groups": int(len(conflict))}


def main():
    # main: read each file and print its duplicate counts
    rows = {}
    for name, path in FILES.items():
        df = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
        assert df.columns[0] == "id", f"{path}: first column is {df.columns[0]!r}, expected 'id'"
        rows[name] = counts(df)
    print(pd.DataFrame(rows).to_string())


if __name__ == "__main__":
    main()
