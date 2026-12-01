
import pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold


# ==========================================
# 1. Project paths
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_CSV = PROJECT_ROOT / "data" / "processed_metadata.csv"

OUTPUT_CSV = PROJECT_ROOT / "data" / "split_metadata.csv"


# ==========================================
# 2. Load processed metadata
# ==========================================

df = pd.read_csv(INPUT_CSV)

# Use the first 8 characters as a provisional group ID
df["group_id"] = df["image_id"].astype(str).str[:-2]

print("Total images:", len(df))
print("Total groups:", df["group_id"].nunique())


# ==========================================
# 3. First split: Training + Validation / Testing
# ==========================================

splitter_1 = StratifiedGroupKFold(
    n_splits=7,
    shuffle=True,
    random_state=42
)

train_val_indices, test_indices = next(
    splitter_1.split(
        df,
        y=df["classe"],
        groups=df["group_id"]
    )
)

train_val_df = df.iloc[train_val_indices].copy()
test_df = df.iloc[test_indices].copy()


# ==========================================
# 4. Second split: Training / Validation
# ==========================================

splitter_2 = StratifiedGroupKFold(
    n_splits=6,
    shuffle=True,
    random_state=42
)

train_indices, val_indices = next(
    splitter_2.split(
        train_val_df,
        y=train_val_df["classe"],
        groups=train_val_df["group_id"]
    )
)

train_df = train_val_df.iloc[train_indices].copy()
val_df = train_val_df.iloc[val_indices].copy()


# ==========================================
# 5. Assign split labels
# ==========================================

train_df["split"] = "train"
val_df["split"] = "validation"
test_df["split"] = "test"

final_df = pd.concat(
    [train_df, val_df, test_df],
    ignore_index=True
)


# ==========================================
# 6. Check group leakage
# ==========================================

train_groups = set(train_df["group_id"])
val_groups = set(val_df["group_id"])
test_groups = set(test_df["group_id"])

assert train_groups.isdisjoint(val_groups)
assert train_groups.isdisjoint(test_groups)
assert val_groups.isdisjoint(test_groups)

assert len(final_df) == len(df)
assert final_df["image_id"].nunique() == df["image_id"].nunique()


# ==========================================
# 7. Export split metadata
# ==========================================

final_df.to_csv(OUTPUT_CSV, index=False)


# ==========================================
# 8. Print summary
# ==========================================

print("\n========== SPLIT SUMMARY ==========")

for name, subset in [
    ("Training", train_df),
    ("Validation", val_df),
    ("Testing", test_df)
]:

    print(f"\n{name}")
    print("Images:", len(subset))
    print("Percentage:", round(len(subset) / len(df) * 100, 2), "%")
    print("Groups:", subset["group_id"].nunique())

    print("\nClass distribution:")
    print(
        subset["classe"]
        .value_counts()
        .sort_index()
        .to_string()
    )

print("\nNo group overlap detected.")
print("Split metadata saved to:", OUTPUT_CSV)
print("\nData splitting completed!")
