# pip install pandas numpy nibabel openpyxl

import math
import re
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd


# ============================================================
# USER SETTINGS
# ============================================================

mapping_files = [
    "directional_structural_brain_mapping_results_brainnetome_ho_sub_suit_jhu.xlsx",
    "directional_functional_brain_mapping_results_brainnetome_ho_sub_suit_jhu.xlsx",
]

# BrainNetome atlas files.
brainnetome_img_path = "BNA_MPM_thr25_1.25mm.nii.gz"
brainnetome_labels_path = "BNA_subregions.xlsx"

# Column names in mapping files.
STUDY_COL = "Study ID"
PATIENT_COL = "patient_n"
REGION_COL = "mapped_label"
ATLAS_COL = "atlas"
ATLAS_SOURCE_COL = "atlas_source"
ATLAS_INDEX_COL = "atlas_index"

# Output directory.
output_dir = Path(
    "brainnetome_top_quartile_subparcel_masks_by_patient_count"
)

# ============================================================
# FILTERS / TOP-QUARTILE SETTINGS
# ============================================================

# "Yes" = mechanistic only
# "No"  = non-mechanistic only
# None  = no mechanistic filter
MECHANISTIC_COL = "Mechanistic?"
MECHANISTIC_FILTER = "No"

# Keep only the top 25% of BrainNetome subparcels ranked by
# accumulated patient count.
TOP_PERCENT = 25

# If patient_n is missing / non-numeric, use this fallback.
MISSING_PATIENT_N = 1.0

# Include all ties at the top-quartile cutoff.
INCLUDE_TIES_AT_CUTOFF = True

# Save one union mask of all top-quartile subparcels.
SAVE_TOP_QUARTILE_UNION_MASK = True


# ============================================================
# HELPERS
# ============================================================

def norm(value):
    if pd.isna(value):
        return ""
    return str(value).strip().lower()


def safe_name(value, max_len=120):
    value = str(value).strip()
    value = value.replace("*", "star")
    value = value.replace("L(R)", "LR")
    value = re.sub(r"[^\w\-.]+", "_", value)
    value = re.sub(r"_+", "_", value).strip("_")
    return (value or "unnamed")[:max_len]


def parse_index_values(value):
    """
    Parse atlas_index cells such as:
        211
        211.0
        "211; 213"
        "211, 213"
        "211 213"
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
    text = " ".join([
        norm(row.get(ATLAS_COL, "")),
        norm(row.get(ATLAS_SOURCE_COL, "")),
    ])

    return "brainnetome" in text or "bna" in text


def load_brainnetome_labels(path):
    """
    Build atlas_index -> BrainNetome label code mapping from the
    BrainNetome Excel sheet.

    Example:
        211 -> Amyg_L_2_1
        213 -> Amyg_L_2_2
    """
    path = Path(path)

    if not path.exists():
        print(
            f"WARNING: BrainNetome label file not found: {path}\n"
            "Mask generation will still work, but filenames will use "
            "generic index labels."
        )
        return {}

    df = pd.read_excel(path)

    required = [
        "Left and Right Hemisphere",
        "Label ID.L",
        "Label ID.R",
    ]

    missing = [c for c in required if c not in df.columns]

    if missing:
        print(
            f"WARNING: BrainNetome label file missing columns: {missing}\n"
            "Mask generation will still work, but filenames will use "
            "generic index labels."
        )
        return {}

    index_to_label = {}

    for _, row in df.iterrows():
        code = str(
            row.get("Left and Right Hemisphere", "")
        ).strip()

        if not code or code.lower() in {"nan", "none"}:
            continue

        left_id = pd.to_numeric(
            row.get("Label ID.L"),
            errors="coerce",
        )
        right_id = pd.to_numeric(
            row.get("Label ID.R"),
            errors="coerce",
        )

        if "_L(R)_" in code:
            left_code = code.replace("_L(R)_", "_L_")
            right_code = code.replace("_L(R)_", "_R_")
        else:
            left_code = f"{code}_L"
            right_code = f"{code}_R"

        if pd.notna(left_id):
            index_to_label[int(left_id)] = left_code

        if pd.notna(right_id):
            index_to_label[int(right_id)] = right_code

    return index_to_label


def make_binary_mask(atlas_img, atlas_data, indices):
    indices = sorted(set(int(x) for x in indices))

    mask_data = np.isin(
        atlas_data.astype(np.int64),
        indices,
    ).astype(np.uint8)

    mask_img = nib.Nifti1Image(
        mask_data,
        affine=atlas_img.affine,
        header=atlas_img.header.copy(),
    )

    mask_img.header.set_data_dtype(np.uint8)
    mask_img.header["scl_slope"] = 1
    mask_img.header["scl_inter"] = 0

    return mask_img, int(np.count_nonzero(mask_data))


# ============================================================
# LOAD AND FILTER MAPPING FILES
# ============================================================

def load_mapping_data():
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
            PATIENT_COL,
            REGION_COL,
            ATLAS_COL,
            ATLAS_SOURCE_COL,
            ATLAS_INDEX_COL,
        ]

        if MECHANISTIC_FILTER is not None:
            required.append(MECHANISTIC_COL)

        missing = [c for c in required if c not in df.columns]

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

    df = df[df[STUDY_COL].notna()].copy()
    df[STUDY_COL] = df[STUDY_COL].astype(str).str.strip()
    df = df[df[STUDY_COL] != ""].copy()

    df[PATIENT_COL] = pd.to_numeric(
        df[PATIENT_COL],
        errors="coerce",
    ).fillna(MISSING_PATIENT_N)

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
        print(f"{MECHANISTIC_COL} == {MECHANISTIC_FILTER}")
        print(f"Rows before: {before}")
        print(f"Rows after:  {len(df)}")

    before = len(df)

    df = df[
        df.apply(is_brainnetome_row, axis=1)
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
# BUILD SUBPARCEL-LEVEL EVIDENCE TABLE
# ============================================================

def build_subparcel_study_table(df):
    """
    Expand atlas_index so each actual BrainNetome subparcel gets its own row.

    Crucially, one Study ID can contribute to a given atlas_index only once.
    If duplicate rows map the same study to the same subparcel, the study's
    patient_n is taken once (using max(patient_n) for protection).
    """
    rows = []

    for _, row in df.iterrows():
        study_id = str(row[STUDY_COL]).strip()
        patient_n = float(row[PATIENT_COL])
        mapped_label = str(row[REGION_COL]).strip()
        source_file = str(row["source_mapping_file"])

        indices = parse_index_values(row[ATLAS_INDEX_COL])

        for idx in indices:
            rows.append({
                STUDY_COL: study_id,
                "atlas_index": int(idx),
                PATIENT_COL: patient_n,
                "mapped_label": mapped_label,
                "source_mapping_file": source_file,
            })

    if not rows:
        raise RuntimeError(
            "No BrainNetome atlas-index rows were generated."
        )

    expanded = pd.DataFrame(rows)

    # One contribution per Study × subparcel.
    study_subparcel = (
        expanded
        .groupby(
            [STUDY_COL, "atlas_index"],
            as_index=False,
        )
        .agg(
            patient_n=(PATIENT_COL, "max"),
        )
    )

    return expanded, study_subparcel


# ============================================================
# RANK SUBPARCELS BY PATIENT COUNT
# ============================================================

def rank_subparcels(expanded, study_subparcel, index_to_label):
    subparcel_counts = (
        study_subparcel
        .groupby("atlas_index", as_index=False)
        .agg(
            patient_count=("patient_n", "sum"),
            distinct_study_count=(STUDY_COL, "nunique"),
            study_ids=(
                STUDY_COL,
                lambda x: "; ".join(sorted(set(map(str, x)))),
            ),
        )
    )

    mapped_label_info = (
        expanded
        .groupby("atlas_index", as_index=False)
        .agg(
            n_distinct_mapped_labels=(
                "mapped_label",
                "nunique",
            ),
            mapped_labels=(
                "mapped_label",
                lambda x: "; ".join(
                    sorted(set(map(str, x)))
                ),
            ),
            source_mapping_files=(
                "source_mapping_file",
                lambda x: "; ".join(
                    sorted(set(map(str, x)))
                ),
            ),
        )
    )

    subparcel_counts = subparcel_counts.merge(
        mapped_label_info,
        on="atlas_index",
        how="left",
    )

    subparcel_counts["brainnetome_label"] = subparcel_counts[
        "atlas_index"
    ].map(
        lambda idx: index_to_label.get(
            int(idx),
            f"index_{int(idx)}",
        )
    )

    subparcel_counts = subparcel_counts.sort_values(
        ["patient_count", "distinct_study_count", "atlas_index"],
        ascending=[False, False, True],
    ).reset_index(drop=True)

    subparcel_counts["rank_by_patient_count"] = (
        subparcel_counts["patient_count"]
        .rank(method="min", ascending=False)
        .astype(int)
    )

    subparcel_counts["rank_by_study_count"] = (
        subparcel_counts["distinct_study_count"]
        .rank(method="min", ascending=False)
        .astype(int)
    )

    return subparcel_counts


# ============================================================
# KEEP TOP QUARTILE
# ============================================================

def keep_top_quartile(subparcel_counts):
    if not (0 < TOP_PERCENT <= 100):
        raise ValueError(
            "TOP_PERCENT must be > 0 and <= 100."
        )

    n_total = len(subparcel_counts)
    n_keep = max(
        1,
        math.ceil(n_total * TOP_PERCENT / 100.0),
    )

    cutoff = subparcel_counts.iloc[n_keep - 1]["patient_count"]

    if INCLUDE_TIES_AT_CUTOFF:
        top = subparcel_counts[
            subparcel_counts["patient_count"] >= cutoff
        ].copy()
    else:
        top = subparcel_counts.iloc[:n_keep].copy()

    top["top_percent_requested"] = TOP_PERCENT
    top["patient_count_cutoff"] = cutoff

    print("\n=== TOP QUARTILE BY PATIENT COUNT ===")
    print(f"Total BrainNetome subparcels ranked: {n_total}")
    print(f"Nominal top {TOP_PERCENT}% count: {n_keep}")
    print(f"Patient-count cutoff: {cutoff:g}")
    print(f"Subparcels retained: {len(top)}")

    return top


# ============================================================
# GENERATE MASKS
# ============================================================

def save_masks(top_subparcels, atlas_img, atlas_data):
    masks_dir = output_dir / "individual_masks"
    masks_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows = []

    union_indices = []

    for _, row in top_subparcels.iterrows():
        idx = int(row["atlas_index"])
        label = str(row["brainnetome_label"])
        patient_count = float(row["patient_count"])
        distinct_study_count = int(row["distinct_study_count"])
        rank = int(row["rank_by_patient_count"])

        mask_img, voxel_count = make_binary_mask(
            atlas_img,
            atlas_data,
            [idx],
        )

        if voxel_count == 0:
            print(
                f"WARNING: atlas index {idx} produced a zero-voxel mask."
            )
            continue

        # Individual mask filename contains ONLY the BrainNetome region name.
        filename = f"{safe_name(label)}.nii.gz"

        out_path = masks_dir / filename
        nib.save(mask_img, str(out_path))

        union_indices.append(idx)

        manifest_rows.append({
            "rank_by_patient_count": rank,
            "atlas_index": idx,
            "brainnetome_label": label,
            "patient_count": patient_count,
            "distinct_study_count": distinct_study_count,
            "voxel_count": voxel_count,
            "mapped_labels": row.get("mapped_labels"),
            "study_ids": row.get("study_ids"),
            "mask_path": str(out_path),
        })

    manifest_df = pd.DataFrame(manifest_rows)

    union_path = None

    if SAVE_TOP_QUARTILE_UNION_MASK and union_indices:
        union_mask_img, union_voxel_count = make_binary_mask(
            atlas_img,
            atlas_data,
            union_indices,
        )

        union_path = (
            output_dir
            / "brainnetome_top_quartile_by_patient_count_union_mask.nii.gz"
        )

        nib.save(union_mask_img, str(union_path))

        print("\n=== UNION MASK ===")
        print(f"Top-quartile subparcels in union: {len(set(union_indices))}")
        print(f"Union nonzero voxels: {union_voxel_count}")
        print(f"Saved: {union_path}")

    return manifest_df, union_path


# ============================================================
# MAIN
# ============================================================

output_dir.mkdir(parents=True, exist_ok=True)

mapping_df = load_mapping_data()

index_to_label = load_brainnetome_labels(
    brainnetome_labels_path
)

atlas_path = Path(brainnetome_img_path)

if not atlas_path.exists():
    raise FileNotFoundError(
        f"BrainNetome atlas image not found: {brainnetome_img_path}"
    )

atlas_img = nib.load(str(atlas_path))
atlas_data = atlas_img.get_fdata()

expanded, study_subparcel = build_subparcel_study_table(
    mapping_df
)

all_subparcel_counts = rank_subparcels(
    expanded,
    study_subparcel,
    index_to_label,
)

top_quartile = keep_top_quartile(
    all_subparcel_counts
)

manifest_df, union_path = save_masks(
    top_quartile,
    atlas_img,
    atlas_data,
)

# Save audit/ranking tables.
ranking_path = output_dir / "brainnetome_subparcel_patient_count_ranking.xlsx"
manifest_path = output_dir / "top_quartile_mask_manifest.xlsx"
study_subparcel_path = output_dir / "study_subparcel_contributions.xlsx"

all_subparcel_counts.to_excel(
    ranking_path,
    index=False,
)

top_quartile.to_excel(
    output_dir / "top_quartile_subparcels.xlsx",
    index=False,
)

study_subparcel.to_excel(
    study_subparcel_path,
    index=False,
)

manifest_df.to_excel(
    manifest_path,
    index=False,
)

print("\n=== COMPLETE ===")
print(f"Total subparcels ranked: {len(all_subparcel_counts)}")
print(f"Top-quartile masks saved: {len(manifest_df)}")
print(f"Ranking workbook: {ranking_path}")
print(f"Top-quartile table: {output_dir / 'top_quartile_subparcels.xlsx'}")
print(f"Mask manifest: {manifest_path}")
print(f"Study × subparcel contributions: {study_subparcel_path}")

if not top_quartile.empty:
    print("\nTop quartile subparcels:")
    print(
        top_quartile[
            [
                "atlas_index",
                "brainnetome_label",
                "patient_count",
                "distinct_study_count",
                "rank_by_patient_count",
            ]
        ].to_string(index=False)
    )