"""Quick sanity check of the UNSW-NB15 official train/test CSV files."""

from pathlib import Path

import pandas as pd

# Folder with the raw CSV files (read-only, never modified by this script).
RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

# Official partition files to inspect.
FILES = {
    "train": RAW_DIR / "UNSW_NB15_training-set.csv",
    "test": RAW_DIR / "UNSW_NB15_testing-set.csv",
}


def report(name: str, df: pd.DataFrame) -> None:
    """Print shape, columns, label counts, duplicates and missing values of one file."""
    print("=" * 70)
    print(f"{name.upper()} SET")
    print("=" * 70)

    # Number of rows and columns.
    print(f"Shape: {df.shape}")

    # All column names, in file order.
    print(f"\nColumns ({len(df.columns)}):")
    print(list(df.columns))

    # Class balance for the binary label and the attack category.
    for col in ("label", "attack_cat"):
        print(f"\nValue counts of '{col}':")
        if col in df.columns:
            print(df[col].value_counts(dropna=False).to_string())
        else:
            print(f"  column '{col}' not found")

    # Fully identical rows (all columns equal).
    print(f"\nDuplicated rows: {df.duplicated().sum()}")

    # Missing values, only for columns that have any.
    missing = df.isna().sum()
    missing = missing[missing > 0]
    print("\nMissing values per column:")
    print(missing.to_string() if not missing.empty else "  none")
    print()


def main() -> None:
    """Load each file and print its report."""
    for name, path in FILES.items():
        # low_memory=False avoids mixed-type warnings from chunked parsing.
        df = pd.read_csv(path, low_memory=False)
        report(name, df)


if __name__ == "__main__":
    main()
