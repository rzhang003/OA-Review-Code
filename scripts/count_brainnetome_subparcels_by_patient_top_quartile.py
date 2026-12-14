
# pip install pandas openpyxl

import math
import re
from pathlib import Path

import pandas as pd


# ============================================================
# USER SETTINGS
# ============================================================

mapping_files = [
    "directional_structural_brain_mapping_results_brainnetome_ho_sub_suit_jhu.xlsx",
    "directional_functional_brain_mapping_results_brainnetome_ho_sub_suit_jhu.xlsx",
]

STUDY_COL = "Study ID"
PATIENT_COL = "patient_n"
REGION_COL = "mapped_label"
ATLAS_COL = "atlas"
ATLAS_SOURCE_COL = "atlas_source"

OUTPUT_FILE = "brainnetome_top_quartile_subparcels_by_patient_count.xlsx"


# ============================================================
# FILTERS / TOGGLES
# ============================================================

MECHANISTIC_COL = "Mechanistic?"
MECHANISTIC_FILTER = "No"   # "Yes", "No", or None

GROUP_BRAINNETOME_SUBPARCELS = True
KEEP_HEMISPHERE_SEPARATE = True

TOP_PERCENT = 25
MISSING_PATIENT_N = 1


# ============================================================
# HELPERS
# ============================================================

def norm(value):
    if pd.isna(value):
        return ""
    return str(value).strip().lower()


def is_brainnetome(row):
    text = " ".join([
        norm(row.get(ATLAS_COL, "")),
        norm(row.get(ATLAS_SOURCE_COL, "")),
    ])
    return "brainnetome" in text or "bna" in text


def split_regions(value):
    if pd.isna(value):
        return []
    return [x.strip() for x in str(value).split(";") if x.strip()]


def parent_region(label):
    """
    Collapse fine BrainNetome subparcels:
        IPL_L_6_1  -> IPL_L_6_*
        IPL_L_6_5  -> IPL_L_6_*
        Hipp_R_2_2 -> Hipp_R_2_*
    """
    label = re.sub(r"\s+", "", str(label).strip())

    m = re.match(
        r"^(?P<region>.+)_(?P<hemi>[LR])_(?P<n>\d+)_(?P<sub>\d+|\*)$",
        label,
        flags=re.I,
    )

    if not m:
        return label

    region = m.group("region")
    hemi = m.group("hemi").upper()
    n = m.group("n")

    if KEEP_HEMISPHERE_SEPARATE:
        return f"{region}_{hemi}_{n}_*"

    return f"{region}_BILATERAL_{n}_*"


# ============================================================
# LOAD INPUT
# ============================================================

frames = []

for file in mapping_files:
    path = Path(file)

    if not path.exists():
        raise FileNotFoundError(f"Mapping file not found: {file}")

    df = pd.read_excel(path)

    required = [
        STUDY_COL,
        PATIENT_COL,
        REGION_COL,
        ATLAS_COL,
        ATLAS_SOURCE_COL,
    ]

    if MECHANISTIC_FILTER is not None:
        required.append(MECHANISTIC_COL)

    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(f"{file} missing columns: {missing}")

    frames.append(df)

df = pd.concat(frames, ignore_index=True)

print(f"Rows loaded: {len(df)}")

df = df[df[STUDY_COL].notna()].copy()
df[STUDY_COL] = df[STUDY_COL].astype(str).str.strip()
df = df[df[STUDY_COL] != ""].copy()

df[PATIENT_COL] = pd.to_numeric(
    df[PATIENT_COL],
    errors="coerce",
).fillna(MISSING_PATIENT_N)

if MECHANISTIC_FILTER is not None:
    df = df[
        df[MECHANISTIC_COL]
        .astype(str)
        .str.strip()
        .str.lower()
        == str(MECHANISTIC_FILTER).strip().lower()
    ].copy()

df = df[df.apply(is_brainnetome, axis=1)].copy()

if df.empty:
    raise RuntimeError("No BrainNetome rows remain after filtering.")


# ============================================================
# EXPAND + GROUP REGIONS
# ============================================================

rows = []

for _, row in df.iterrows():
    for region in split_regions(row[REGION_COL]):

        grouped_region = (
            parent_region(region)
            if GROUP_BRAINNETOME_SUBPARCELS
            else region
        )

        rows.append({
            STUDY_COL: row[STUDY_COL],
            "region": grouped_region,
            "original_mapped_label": region,
            PATIENT_COL: float(row[PATIENT_COL]),
        })

expanded = pd.DataFrame(rows)

if expanded.empty:
    raise RuntimeError("No region mappings were generated.")


# ============================================================
# DEDUPLICATE STUDY × REGION
# ============================================================

# One study contributes its patient_n only once to the same subparcel,
# even if duplicate rows for that subparcel occur.
study_region = (
    expanded
    .groupby([STUDY_COL, "region"], as_index=False)
    .agg(patient_n=(PATIENT_COL, "max"))
)


# ============================================================
# SUM PATIENT COUNT PER REGION
# ============================================================

region_counts = (
    study_region
    .groupby("region", as_index=False)
    .agg(
        patient_count=("patient_n", "sum"),
        distinct_study_count=(STUDY_COL, "nunique"),
        study_ids=(
            STUDY_COL,
            lambda x: "; ".join(sorted(set(map(str, x))))
        ),
    )
)

subparcel_info = (
    expanded
    .groupby("region", as_index=False)
    .agg(
        n_distinct_subparcels=("original_mapped_label", "nunique"),
        contributing_subparcels=(
            "original_mapped_label",
            lambda x: "; ".join(sorted(set(map(str, x))))
        ),
    )
)

region_counts = region_counts.merge(
    subparcel_info,
    on="region",
    how="left",
)

region_counts = region_counts.sort_values(
    ["patient_count", "distinct_study_count", "region"],
    ascending=[False, False, True],
).reset_index(drop=True)

region_counts["rank_by_patient_count"] = (
    region_counts["patient_count"]
    .rank(method="min", ascending=False)
    .astype(int)
)


# ============================================================
# TOP QUARTILE ONLY
# ============================================================

if not 0 < TOP_PERCENT <= 100:
    raise ValueError("TOP_PERCENT must be between 0 and 100.")

n_total = len(region_counts)
n_keep = max(1, math.ceil(n_total * TOP_PERCENT / 100.0))

# Include ties at the top-quartile cutoff.
cutoff = region_counts.iloc[n_keep - 1]["patient_count"]

top_quartile = region_counts[
    region_counts["patient_count"] >= cutoff
].copy()

top_quartile["patient_count_cutoff"] = cutoff
top_quartile["top_percent_requested"] = TOP_PERCENT


# ============================================================
# SAVE
# ============================================================

output_path = Path(OUTPUT_FILE)

with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
    top_quartile.to_excel(
        writer,
        sheet_name="top_quartile",
        index=False,
    )

    region_counts.to_excel(
        writer,
        sheet_name="all_regions",
        index=False,
    )

    study_region.to_excel(
        writer,
        sheet_name="study_region_contributions",
        index=False,
    )


# ============================================================
# PRINT
# ============================================================

print("\n=== TOP QUARTILE BY PATIENT COUNT ===")
print(f"Total regions: {n_total}")
print(f"Nominal top 25%: {n_keep}")
print(f"Patient-count cutoff: {cutoff:g}")
print(f"Regions retained including ties: {len(top_quartile)}")

print(
    top_quartile[
        [
            "region",
            "patient_count",
            "distinct_study_count",
            "rank_by_patient_count",
            "n_distinct_subparcels",
        ]
    ].to_string(index=False)
)

print(f"\nSaved: {output_path}")
