# pip install pandas openpyxl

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
REGION_COL = "mapped_label"
ATLAS_COL = "atlas"
ATLAS_SOURCE_COL = "atlas_source"
ATLAS_INDEX_COL = "atlas_index"

OUTPUT_FILE = "brainnetome_region_study_counts.xlsx"


# ============================================================
# FILTERS
# ============================================================

# "Yes" = mechanistic only
# "No"  = non-mechanistic only
# None  = no mechanistic filter
MECHANISTIC_COL = "Mechanistic?"
MECHANISTIC_FILTER = "No"


# ============================================================
# BRAINNETOME GROUPING TOGGLE
# ============================================================

# True:
#   Collapse small BrainNetome subparcels into their larger anatomical
#   parent region before counting DISTINCT studies.
#
# Examples:
#   IPL_L_6_1  -> IPL_L_6_*
#   IPL_L_6_2  -> IPL_L_6_*
#   IPL_L_6_6  -> IPL_L_6_*
#
#   Hipp_L_2_1 -> Hipp_L_2_*
#   Hipp_L_2_2 -> Hipp_L_2_*
#
# If different studies report different subparcels of the same larger
# parent region, they will all contribute to the parent-region count.
#
# A single study is still counted only ONCE for a given parent region.
GROUP_BRAINNETOME_SUBPARCELS = True


# True:
#   Keep left and right hemispheres as separate larger regions:
#       MFG_L_7_* and MFG_R_7_*
#
# False:
#   Collapse across hemisphere as well:
#       MFG_BILATERAL_7_*
#
# Recommended: True.
KEEP_HEMISPHERE_SEPARATE = True


# Also save the original fine-grained BrainNetome parcel counts
# for comparison.
SAVE_FINE_PARCEL_COUNTS = True


# ============================================================
# HELPERS
# ============================================================

def normalize_text(value):
    if pd.isna(value):
        return ""
    return str(value).strip().lower()


def parse_index_values(value):
    """
    Parse atlas_index cells such as:
        211
        211.0
        "211; 213"
        "211, 213"
    """
    if pd.isna(value):
        return []

    text = str(value).strip()

    if not text or text.lower() in {"nan", "none"}:
        return []

    numbers = re.findall(r"\d+(?:\.0)?", text)

    return sorted(
        {
            int(float(number))
            for number in numbers
        }
    )


def is_brainnetome_row(row):
    text = " ".join(
        [
            normalize_text(row.get(ATLAS_COL, "")),
            normalize_text(row.get(ATLAS_SOURCE_COL, "")),
        ]
    )

    return (
        "brainnetome" in text
        or "bna" in text
    )


def split_region_terms(value):
    """
    Split a mapped_label cell into individual region terms.

    Supports semicolon-separated mappings if they occur.
    """
    if pd.isna(value):
        return []

    text = str(value).strip()

    if not text:
        return []

    return [
        term.strip()
        for term in text.split(";")
        if term.strip()
    ]


def brainnetome_parent_label(label):
    """
    Convert a fine BrainNetome parcel label into its larger parent region.

    BrainNetome codes commonly follow:
        REGION_L_N_SUBPARCEL
        REGION_R_N_SUBPARCEL

    Examples:
        IPL_L_6_1     -> IPL_L_6_*
        MFG_R_7_4     -> MFG_R_7_*
        Amyg_L_2_2    -> Amyg_L_2_*
        Hipp_R_2_*    -> Hipp_R_2_*

    If KEEP_HEMISPHERE_SEPARATE=False:
        IPL_L_6_1     -> IPL_BILATERAL_6_*
        IPL_R_6_4     -> IPL_BILATERAL_6_*

    Labels that do not match this BrainNetome naming pattern are
    returned unchanged rather than guessed.
    """
    label = str(label).strip()

    # Remove accidental whitespace around the code.
    label = re.sub(r"\s+", "", label)

    # Match:
    #   <region>_<L/R>_<number>_<subparcel or *>
    #
    # REGION can itself contain underscores.
    match = re.match(
        r"^(?P<region>.+)_(?P<hemi>[LR])_(?P<n>\d+)_(?P<sub>\d+|\*)$",
        label,
        flags=re.IGNORECASE,
    )

    if not match:
        return label

    region = match.group("region")
    hemi = match.group("hemi").upper()
    n_subdivisions = match.group("n")

    if KEEP_HEMISPHERE_SEPARATE:
        return f"{region}_{hemi}_{n_subdivisions}_*"

    return f"{region}_BILATERAL_{n_subdivisions}_*"


# ============================================================
# LOAD DATA
# ============================================================

def load_brainnetome_rows():
    frames = []

    for file in mapping_files:
        path = Path(file)

        if not path.exists():
            raise FileNotFoundError(
                f"Mapping file not found: {file}"
            )

        df = pd.read_excel(path)
        df["source_mapping_file"] = path.name

        required = [
            STUDY_COL,
            REGION_COL,
            ATLAS_COL,
            ATLAS_SOURCE_COL,
            ATLAS_INDEX_COL,
        ]

        if MECHANISTIC_FILTER is not None:
            required.append(MECHANISTIC_COL)

        missing = [
            col for col in required
            if col not in df.columns
        ]

        if missing:
            raise ValueError(
                f"{file} is missing required columns: {missing}"
            )

        frames.append(df)

    df = pd.concat(
        frames,
        ignore_index=True,
    )

    print("\n=== INPUT ===")
    print(f"Rows loaded: {len(df)}")
    print(f"Files loaded: {len(frames)}")

    # Valid study IDs only.
    df = df[
        df[STUDY_COL].notna()
    ].copy()

    df[STUDY_COL] = (
        df[STUDY_COL]
        .astype(str)
        .str.strip()
    )

    df = df[
        df[STUDY_COL] != ""
    ].copy()

    # Mechanistic filter.
    if MECHANISTIC_FILTER is not None:
        before = len(df)

        df = df[
            df[MECHANISTIC_COL]
            .astype(str)
            .str.strip()
            .str.lower()
            == str(MECHANISTIC_FILTER).strip().lower()
        ].copy()

        print("\n=== MECHANISTIC FILTER ===")
        print(
            f"{MECHANISTIC_COL} == {MECHANISTIC_FILTER}"
        )
        print(f"Rows before: {before}")
        print(f"Rows after:  {len(df)}")

    # BrainNetome only.
    before = len(df)

    df = df[
        df.apply(
            is_brainnetome_row,
            axis=1,
        )
    ].copy()

    print("\n=== BRAINNETOME FILTER ===")
    print(f"Rows before: {before}")
    print(f"Rows after:  {len(df)}")

    if df.empty:
        raise RuntimeError(
            "No BrainNetome rows remain after filtering."
        )

    return df


# ============================================================
# FINE PARCEL COUNTS
# ============================================================

def count_fine_parcels(df):
    """
    Count DISTINCT studies for actual BrainNetome atlas indices.

    One Study ID can contribute only once to each atlas index.
    """
    rows = []

    for _, row in df.iterrows():
        indices = parse_index_values(
            row[ATLAS_INDEX_COL]
        )

        for idx in indices:
            rows.append(
                {
                    STUDY_COL: row[STUDY_COL],
                    "atlas_index": int(idx),
                    REGION_COL: str(row[REGION_COL]),
                }
            )

    if not rows:
        return pd.DataFrame()

    exploded = pd.DataFrame(rows)

    dedup = exploded.drop_duplicates(
        subset=[
            STUDY_COL,
            "atlas_index",
        ]
    )

    labels = (
        exploded
        .groupby("atlas_index")[REGION_COL]
        .apply(
            lambda x: "; ".join(
                sorted(set(map(str, x)))
            )
        )
        .reset_index(
            name="mapped_labels"
        )
    )

    counts = (
        dedup
        .groupby("atlas_index")
        .agg(
            distinct_study_count=(
                STUDY_COL,
                "nunique",
            ),
            study_ids=(
                STUDY_COL,
                lambda x: "; ".join(
                    sorted(set(map(str, x)))
                ),
            ),
        )
        .reset_index()
        .merge(
            labels,
            on="atlas_index",
            how="left",
        )
    )

    counts = counts.sort_values(
        [
            "distinct_study_count",
            "atlas_index",
        ],
        ascending=[
            False,
            True,
        ],
    ).reset_index(drop=True)

    counts["rank"] = (
        counts["distinct_study_count"]
        .rank(
            method="min",
            ascending=False,
        )
        .astype(int)
    )

    return counts


# ============================================================
# LARGER BRAINNETOME PARENT-REGION COUNTS
# ============================================================

def count_parent_regions(df):
    """
    Pool BrainNetome subparcels into larger anatomical parent regions
    and count DISTINCT studies.

    Example:

        Study A -> IPL_L_6_1
        Study B -> IPL_L_6_3
        Study C -> IPL_L_6_6

    becomes:

        IPL_L_6_* -> 3 distinct studies

    If Study A maps to IPL_L_6_1 AND IPL_L_6_2, Study A is still
    counted only once for IPL_L_6_*.
    """
    rows = []

    for _, row in df.iterrows():
        study_id = row[STUDY_COL]

        terms = split_region_terms(
            row[REGION_COL]
        )

        if not terms:
            continue

        for term in terms:
            parent = (
                brainnetome_parent_label(term)
                if GROUP_BRAINNETOME_SUBPARCELS
                else term
            )

            rows.append(
                {
                    STUDY_COL: study_id,
                    "original_mapped_label": term,
                    "parent_region": parent,
                }
            )

    if not rows:
        return pd.DataFrame()

    expanded = pd.DataFrame(rows)

    # THIS is the key step:
    # a study can count only once toward a larger parent region.
    study_parent = expanded.drop_duplicates(
        subset=[
            STUDY_COL,
            "parent_region",
        ]
    ).copy()

    # Which small parcels contributed to each parent?
    child_labels = (
        expanded
        .groupby("parent_region")[
            "original_mapped_label"
        ]
        .apply(
            lambda x: "; ".join(
                sorted(set(map(str, x)))
            )
        )
        .reset_index(
            name="contributing_subparcels"
        )
    )

    # How many different small labels were pooled?
    child_counts = (
        expanded
        .groupby("parent_region")[
            "original_mapped_label"
        ]
        .nunique()
        .reset_index(
            name="n_distinct_subparcels_observed"
        )
    )

    # Count DISTINCT studies per parent.
    counts = (
        study_parent
        .groupby("parent_region")
        .agg(
            distinct_study_count=(
                STUDY_COL,
                "nunique",
            ),
            study_ids=(
                STUDY_COL,
                lambda x: "; ".join(
                    sorted(set(map(str, x)))
                ),
            ),
        )
        .reset_index()
    )

    counts = (
        counts
        .merge(
            child_counts,
            on="parent_region",
            how="left",
        )
        .merge(
            child_labels,
            on="parent_region",
            how="left",
        )
    )

    counts = counts.sort_values(
        [
            "distinct_study_count",
            "parent_region",
        ],
        ascending=[
            False,
            True,
        ],
    ).reset_index(drop=True)

    counts["rank"] = (
        counts["distinct_study_count"]
        .rank(
            method="min",
            ascending=False,
        )
        .astype(int)
    )

    return counts


# ============================================================
# MAIN
# ============================================================

df = load_brainnetome_rows()

parent_counts = count_parent_regions(
    df
)

fine_counts = pd.DataFrame()

if SAVE_FINE_PARCEL_COUNTS:
    fine_counts = count_fine_parcels(
        df
    )

if parent_counts.empty:
    raise RuntimeError(
        "No BrainNetome parent-region counts were generated."
    )


# ============================================================
# SAVE OUTPUT
# ============================================================

output_path = Path(
    OUTPUT_FILE
)

with pd.ExcelWriter(
    output_path,
    engine="openpyxl",
) as writer:

    parent_counts.to_excel(
        writer,
        sheet_name="parent_region_study_counts",
        index=False,
    )

    if not fine_counts.empty:
        fine_counts.to_excel(
            writer,
            sheet_name="fine_parcel_study_counts",
            index=False,
        )

    settings = pd.DataFrame(
        {
            "setting": [
                "mechanistic_filter",
                "group_brainnetome_subparcels",
                "keep_hemisphere_separate",
                "distinct_studies_in_input",
                "parent_regions_counted",
                "fine_parcels_counted",
            ],
            "value": [
                (
                    MECHANISTIC_FILTER
                    if MECHANISTIC_FILTER is not None
                    else "None"
                ),
                GROUP_BRAINNETOME_SUBPARCELS,
                KEEP_HEMISPHERE_SEPARATE,
                df[STUDY_COL].nunique(),
                len(parent_counts),
                (
                    len(fine_counts)
                    if not fine_counts.empty
                    else 0
                ),
            ],
        }
    )

    settings.to_excel(
        writer,
        sheet_name="settings",
        index=False,
    )


# ============================================================
# PRINT RESULTS
# ============================================================

print("\n=== COMPLETE ===")
print(
    f"Distinct studies: {df[STUDY_COL].nunique()}"
)

print(
    f"Larger BrainNetome regions counted: "
    f"{len(parent_counts)}"
)

print("\nTop 30 regions by DISTINCT study count:")
print(
    parent_counts[
        [
            "parent_region",
            "distinct_study_count",
            "n_distinct_subparcels_observed",
            "contributing_subparcels",
        ]
    ]
    .head(30)
    .to_string(index=False)
)

print(
    f"\nSaved: {output_path}"
)