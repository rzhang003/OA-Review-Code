# pip install pandas matplotlib openpyxl

import os
import re

import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# SETTINGS
# ============================================================

mapping_file = "func_brain_mapping_results_brainnetome_ho_sub_suit.xlsx"

study_col = "Study ID"
weight_col = "patient_n"
region_col = "mapped_label"

# Mechanistic filter:
# - Use "Yes" to include only mechanistic rows
# - Use "No" to include only non-mechanistic rows
# - Use None to include all rows
mechanistic_col = "Mechanistic?"
mechanistic_filter = "Yes"

if mechanistic_filter is None:
    mechanistic_suffix = "all"
else:
    mechanistic_suffix = mechanistic_filter.strip().lower()

output_dir = f"func_atlas_specific_region_weight_plots_mechanistic_{mechanistic_suffix}"

# Region retention rule:
# 1.0 = include all regions
# 0.30 = include top 30%
top_percent_within_each_atlas = 1.0


# ============================================================
# HELPERS
# ============================================================

def safe_filename(text):
    text = str(text).strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text


def normalize_label(x):
    if pd.isna(x):
        return ""

    text = str(x).strip().lower()
    text = text.replace("_", " ")
    text = text.replace("-", " ")
    text = text.replace("–", " ")
    text = text.replace("/", " ")
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


def classify_atlas(row):
    """
    Assign each row to a plotting/map group using both atlas and atlas_source.

    Expected groups for current pipeline:
    - BrainNetome
    - Harvard-Oxford subcortical
    - SUIT cerebellum
    - Unassigned
    """

    atlas = str(row.get("atlas", "")).lower()
    atlas_source = str(row.get("atlas_source", "")).lower()
    combined = f"{atlas} {atlas_source}"

    if "brainnetome" in combined or "bna" in combined:
        return "BrainNetome"

    if (
        ("harvard" in combined and "oxford" in combined and "sub" in combined)
        or "ho subcortical" in combined
        or "subcortical" in combined
    ):
        return "Harvard-Oxford subcortical"

    if "suit" in combined or "cerebell" in combined:
        return "SUIT cerebellum"

    return "Unassigned"


def apply_mechanistic_filter(df):
    """
    Filter rows using the Mechanistic? column.

    mechanistic_filter options:
    - "Yes": keep rows where Mechanistic? == Yes
    - "No": keep rows where Mechanistic? == No
    - None: do not filter
    """

    if mechanistic_filter is None:
        print("\n=== MECHANISTIC FILTER ===")
        print("Mechanistic filter disabled.")
        return df

    before_filter_n = len(df)

    df = df.copy()
    df[mechanistic_col] = df[mechanistic_col].astype(str).str.strip()

    df = df[
        df[mechanistic_col].str.lower() == mechanistic_filter.strip().lower()
    ].copy()

    after_filter_n = len(df)

    print("\n=== MECHANISTIC FILTER ===")
    print(f"Column: {mechanistic_col}")
    print(f"Keeping rows where {mechanistic_col} == {mechanistic_filter}")
    print(f"Rows before filter: {before_filter_n}")
    print(f"Rows after filter:  {after_filter_n}")
    print(f"Rows removed:       {before_filter_n - after_filter_n}")

    if df.empty:
        raise RuntimeError(
            f"No rows remain after filtering {mechanistic_col} == {mechanistic_filter}."
        )

    return df


def summarize_region_weights(atlas_df):
    """
    Remove duplicate study-region contributions within one atlas group,
    then sum weighted patient counts per mapped region.
    """

    atlas_df = atlas_df.copy()

    atlas_df["region_norm"] = atlas_df[region_col].apply(normalize_label)

    before_n = len(atlas_df)

    atlas_df = atlas_df.drop_duplicates(
        subset=[study_col, "atlas_group", "region_norm"]
    ).copy()

    after_n = len(atlas_df)

    region_weights = (
        atlas_df.dropna(subset=[region_col])
        .groupby(["atlas_group", region_col], as_index=False)[weight_col]
        .sum()
        .rename(columns={weight_col: "total_weight"})
        .sort_values("total_weight", ascending=False)
    )

    return region_weights, before_n, after_n


def apply_region_filter(region_weights, atlas_group):
    """
    Include top percentage of regions within each atlas group.
    With top_percent_within_each_atlas = 1.0, all regions are included.
    """

    region_weights = region_weights.copy()

    if region_weights.empty:
        region_weights["included"] = []
        region_weights["retention_rule"] = []
        region_weights["rank_within_atlas"] = []
        return region_weights, 0

    region_weights = region_weights.sort_values(
        "total_weight",
        ascending=False
    ).reset_index(drop=True)

    region_weights["rank_within_atlas"] = range(1, len(region_weights) + 1)

    n_keep = int(len(region_weights) * top_percent_within_each_atlas)

    if n_keep < 1:
        n_keep = 1

    if top_percent_within_each_atlas >= 1:
        cutoff_weight = region_weights["total_weight"].min()
        rule = "All regions included within atlas"
    else:
        cutoff_weight = region_weights.loc[n_keep - 1, "total_weight"]
        rule = (
            f"Top {top_percent_within_each_atlas * 100:.0f}% "
            "of regions within atlas, including ties"
        )

    region_weights["included"] = (
        region_weights["total_weight"] >= cutoff_weight
    )

    region_weights["retention_rule"] = rule

    n_included = int(region_weights["included"].sum())

    return region_weights, n_included


def plot_region_weights(region_weights, atlas_group, output_dir):
    """
    Save one horizontal bar plot for one atlas group.
    """

    if region_weights.empty:
        print(f"No regions to plot for {atlas_group}.")
        return

    plot_df = region_weights.sort_values(
        "total_weight",
        ascending=True
    )

    plt.figure(
        figsize=(12, max(8, len(plot_df) * 0.3))
    )

    plt.barh(
        plot_df[region_col],
        plot_df["total_weight"]
    )

    rule = str(region_weights["retention_rule"].iloc[0])
    n_included = int(region_weights["included"].sum())
    n_total = len(region_weights)

    plt.xlabel("Total weighted patient count")
    plt.ylabel("Mapped atlas region")
    plt.title(
        f"{atlas_group}: brain regions by weighted patient count\n"
        f"Mechanistic? = {mechanistic_filter if mechanistic_filter is not None else 'All'} | "
        f"included: {rule} ({n_included}/{n_total})"
    )

    plt.tight_layout()

    filename = (
        f"{safe_filename(atlas_group)}_"
        f"mechanistic_{mechanistic_suffix}_"
        f"region_weights.png"
    )

    output_path = os.path.join(output_dir, filename)

    plt.savefig(output_path, dpi=300)
    plt.close()

    print(f"Saved plot: {output_path}")


# ============================================================
# LOAD MAPPING OUTPUT
# ============================================================

df = pd.read_excel(mapping_file)

required_cols = [
    study_col,
    weight_col,
    region_col,
    "atlas",
    "atlas_source",
    mechanistic_col,
]

missing = [c for c in required_cols if c not in df.columns]

if missing:
    raise ValueError(f"Missing required columns: {missing}")


# ============================================================
# APPLY MECHANISTIC FILTER
# ============================================================

df = apply_mechanistic_filter(df)


# ============================================================
# CLEAN WEIGHTS
# ============================================================

df[weight_col] = pd.to_numeric(
    df[weight_col],
    errors="coerce"
).fillna(1)

df = df.dropna(subset=[region_col]).copy()


# ============================================================
# CLASSIFY ATLAS GROUPS
# ============================================================

df["atlas_group"] = df.apply(classify_atlas, axis=1)

print("\n=== ATLAS GROUP COUNTS BEFORE DUPLICATE REMOVAL ===")
print(df["atlas_group"].value_counts(dropna=False).to_string())


# ============================================================
# OUTPUT DIRECTORY
# ============================================================

os.makedirs(output_dir, exist_ok=True)


# ============================================================
# SUM WEIGHTS AND PLOT BY ATLAS
# ============================================================

all_region_weights = []
all_included_regions = []

atlas_groups = [
    "BrainNetome",
    "Harvard-Oxford subcortical",
    "SUIT cerebellum",
    "Unassigned",
]

for atlas_group in atlas_groups:

    atlas_df = df[df["atlas_group"] == atlas_group].copy()

    if atlas_df.empty:
        print(f"\nNo rows found for {atlas_group}; skipping.")
        continue

    print(f"\n=== {atlas_group.upper()} ===")

    region_weights, before_n, after_n = summarize_region_weights(atlas_df)

    print(f"Rows before duplicate removal: {before_n}")
    print(f"Rows after duplicate removal:  {after_n}")
    print(f"Duplicates removed:            {before_n - after_n}")

    if region_weights.empty:
        print(f"No region weights found for {atlas_group}; skipping.")
        continue

    region_weights, n_keep = apply_region_filter(
        region_weights=region_weights,
        atlas_group=atlas_group
    )

    rule = region_weights["retention_rule"].iloc[0]

    print(f"Retention rule: {rule}")
    print(f"Total regions: {len(region_weights)}")
    print(f"Regions included: {n_keep}")

    included = region_weights[
        region_weights["included"]
    ].sort_values(
        "total_weight",
        ascending=False
    )

    print("\nRegions included:")
    for _, row in included.iterrows():
        print(f"{row[region_col]}: {row['total_weight']}")

    # Save atlas-specific summary table
    summary_filename = (
        f"{safe_filename(atlas_group)}_"
        f"mechanistic_{mechanistic_suffix}_"
        f"region_weights_summary.xlsx"
    )

    summary_path = os.path.join(output_dir, summary_filename)

    region_weights.sort_values(
        "total_weight",
        ascending=False
    ).to_excel(
        summary_path,
        index=False
    )

    print(f"Saved summary table: {summary_path}")

    # Save atlas-specific included-only table
    included_filename = (
        f"{safe_filename(atlas_group)}_"
        f"mechanistic_{mechanistic_suffix}_"
        f"included_regions.xlsx"
    )

    included_path = os.path.join(output_dir, included_filename)

    included.to_excel(
        included_path,
        index=False
    )

    print(f"Saved included-region table: {included_path}")

    # Save atlas-specific plot
    plot_region_weights(
        region_weights=region_weights,
        atlas_group=atlas_group,
        output_dir=output_dir
    )

    all_region_weights.append(region_weights)
    all_included_regions.append(included)


# ============================================================
# SAVE COMBINED TABLES
# ============================================================

if all_region_weights:
    combined_region_weights = pd.concat(
        all_region_weights,
        ignore_index=True
    )

    combined_summary_path = os.path.join(
        output_dir,
        f"all_atlases_mechanistic_{mechanistic_suffix}_region_weights_summary.xlsx"
    )

    combined_region_weights.sort_values(
        ["atlas_group", "total_weight"],
        ascending=[True, False]
    ).to_excel(
        combined_summary_path,
        index=False
    )

    print(f"\nSaved combined summary table: {combined_summary_path}")


if all_included_regions:
    combined_included_regions = pd.concat(
        all_included_regions,
        ignore_index=True
    )

    combined_included_path = os.path.join(
        output_dir,
        f"all_atlases_mechanistic_{mechanistic_suffix}_included_regions.xlsx"
    )

    combined_included_regions.sort_values(
        ["atlas_group", "total_weight"],
        ascending=[True, False]
    ).to_excel(
        combined_included_path,
        index=False
    )

    print(f"Saved combined included-region table: {combined_included_path}")


# ============================================================
# PRINT FINAL SUMMARY
# ============================================================

print("\n=== COMPLETE ===")
print(f"Mechanistic filter: {mechanistic_filter if mechanistic_filter is not None else 'All'}")
print(f"Outputs saved in: {output_dir}")