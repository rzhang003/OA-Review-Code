# pip install pandas numpy nibabel nilearn openpyxl

import os
import re

import pandas as pd
import numpy as np
import nibabel as nib
from nilearn import datasets


# ============================================================
# SETTINGS
# ============================================================

# Use the output from your coordinate-processing / manual mapping file.
mapping_file = "brain_mapping_results_brainnetome_ho_sub_suit.xlsx"

study_col = "Study ID"
weight_col = "patient_n"
region_col = "mapped_label"
atlas_col = "atlas"
atlas_source_col = "atlas_source"
atlas_index_col = "atlas_index"

mechanistic_col = "Mechanistic?"

# Options:
# - "Yes" = mechanistic rows only
# - "No" = non-mechanistic rows only
# - None = all rows
mechanistic_filter = "Yes"

if mechanistic_filter is None:
    mechanistic_suffix = "all"
else:
    mechanistic_suffix = mechanistic_filter.strip().lower()

output_dir = f"weighted_maps_brainnetome_ho_sub_suit_mechanistic_{mechanistic_suffix}"

# BrainNetome
brainnetome_img_path = "BNA_MPM_thr25_1.25mm.nii.gz"
brainnetome_labels_path = "BNA_subregions.xlsx"

# SUIT
suit_img_path = "atl-Anatom_space-MNI_dseg.nii"
suit_labels_path = "atl-Anatom.tsv"

# Region/index retention:
# 1.0 = keep all indices.
# 0.30 = keep top 30% by total weight within each atlas.
top_percent_within_each_atlas = 1.0

# Print every row’s BrainNetome interpretation.
# Keep True while debugging, set False once script is stable.
verbose_resolution = True


# ============================================================
# BASIC HELPERS
# ============================================================

def load_img(img_or_path):
    if isinstance(img_or_path, nib.Nifti1Image):
        return img_or_path
    return nib.load(img_or_path)


def norm_text(x):
    if pd.isna(x):
        return ""
    return str(x).strip().lower()


def safe_name(x):
    x = str(x).strip().lower()
    x = re.sub(r"[^a-z0-9]+", "_", x)
    x = re.sub(r"_+", "_", x).strip("_")
    return x


def normalize_label(x):
    if pd.isna(x):
        return ""

    s = str(x).strip().lower()
    s = s.replace("_", " ")
    s = s.replace("-", " ")
    s = s.replace("–", " ")
    s = s.replace("/", " ")
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()

    return s


def normalize_code(x):
    if pd.isna(x):
        return ""

    s = str(x).strip().upper()
    s = s.replace(" ", "")
    s = s.replace("-", "_")
    s = s.replace("–", "_")
    s = re.sub(r"_+", "_", s)

    return s


def get_weight(row):
    val = row.get(weight_col, None)

    if pd.isna(val):
        return 1.0

    try:
        return float(val)
    except Exception:
        return 1.0


def parse_index_values(x):
    """
    Parse atlas_index values such as:
    13
    13.0
    "13"
    "13,14"
    "13; 14"
    "13 14"
    """

    if pd.isna(x):
        return []

    if isinstance(x, (int, np.integer)):
        return [int(x)]

    if isinstance(x, (float, np.floating)):
        if np.isnan(x):
            return []
        return [int(x)]

    s = str(x).strip()

    if not s or s.lower() in ["nan", "none"]:
        return []

    nums = re.findall(r"\d+(?:\.0)?", s)

    out = []
    for n in nums:
        try:
            out.append(int(float(n)))
        except Exception:
            pass

    return sorted(set(out))


# ============================================================
# MECHANISTIC FILTER
# ============================================================

def apply_mechanistic_filter(df):
    if mechanistic_filter is None:
        print("\n=== MECHANISTIC FILTER ===")
        print("Mechanistic filter disabled.")
        return df

    if mechanistic_col not in df.columns:
        raise ValueError(
            f"mechanistic_filter is set to {mechanistic_filter}, "
            f"but column {mechanistic_col!r} was not found."
        )

    before_n = len(df)

    df = df.copy()
    df[mechanistic_col] = df[mechanistic_col].astype(str).str.strip()

    df = df[
        df[mechanistic_col].str.lower() == mechanistic_filter.strip().lower()
    ].copy()

    after_n = len(df)

    print("\n=== MECHANISTIC FILTER ===")
    print(f"Keeping rows where {mechanistic_col} == {mechanistic_filter}")
    print(f"Rows before filter: {before_n}")
    print(f"Rows after filter:  {after_n}")
    print(f"Rows removed:       {before_n - after_n}")

    if df.empty:
        raise RuntimeError(
            f"No rows remain after filtering {mechanistic_col} == {mechanistic_filter}."
        )

    return df


# ============================================================
# ATLAS GROUPING
# ============================================================

def assign_atlas_group(row):
    text = " ".join([
        norm_text(row.get(atlas_col, "")),
        norm_text(row.get(atlas_source_col, "")),
    ])

    if "brainnetome" in text or "bna" in text:
        return "brainnetome"

    if (
        ("harvard" in text and "oxford" in text and "sub" in text)
        or "ho subcortical" in text
        or "subcortical" in text
    ):
        return "ho_subcortical"

    if "suit" in text or "cerebell" in text:
        return "suit"

    return "unassigned"


# ============================================================
# BRAINNETOME LABEL TABLE
# ============================================================

def read_label_table(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Label file not found: {path}")

    lower = path.lower()

    if lower.endswith(".xlsx") or lower.endswith(".xls"):
        return pd.read_excel(path)

    if lower.endswith(".tsv") or lower.endswith(".txt"):
        return pd.read_csv(path, sep="\t")

    if lower.endswith(".csv"):
        return pd.read_csv(path)

    raise ValueError(
        f"Unsupported label file format: {path}. "
        "Use .xlsx, .xls, .csv, .tsv, or .txt."
    )


def load_brainnetome_label_table(path):
    """
    Load official BNA_subregions.xlsx.

    Expected columns:
    - Lobe
    - Gyrus
    - Left and Right Hemisphere
    - Label ID.L
    - Label ID.R

    The description column is often "Unnamed: 5", e.g.:
    A10m, medial area 10
    A41/42, area 41/42
    vIa, ventral agranular insula
    """

    labels_df = read_label_table(path)

    labels_df = labels_df.copy()
    labels_df["Lobe"] = labels_df["Lobe"].ffill()
    labels_df["Gyrus"] = labels_df["Gyrus"].ffill()

    required = [
        "Lobe",
        "Gyrus",
        "Left and Right Hemisphere",
        "Label ID.L",
        "Label ID.R",
    ]

    missing = [c for c in required if c not in labels_df.columns]

    if missing:
        raise ValueError(
            f"BrainNetome label file is missing required columns: {missing}. "
            f"Available columns: {labels_df.columns.tolist()}"
        )

    desc_col = "Unnamed: 5"
    if desc_col not in labels_df.columns:
        desc_col = None

    rows = []

    for _, row in labels_df.iterrows():
        code = str(row["Left and Right Hemisphere"]).strip()

        if not code or code.lower() in ["nan", "none"]:
            continue

        left_id = pd.to_numeric(row["Label ID.L"], errors="coerce")
        right_id = pd.to_numeric(row["Label ID.R"], errors="coerce")

        if pd.isna(left_id) and pd.isna(right_id):
            continue

        gyrus = str(row["Gyrus"]).strip()
        lobe = str(row["Lobe"]).strip()
        desc = str(row[desc_col]).strip() if desc_col is not None and pd.notna(row[desc_col]) else ""

        gyrus_acronym = gyrus.split(",")[0].strip()
        gyrus_full = gyrus.split(",", 1)[1].strip() if "," in gyrus else gyrus

        rows.append({
            "code": code,
            "code_norm": normalize_code(code),
            "lobe": lobe,
            "lobe_norm": normalize_label(lobe),
            "gyrus": gyrus,
            "gyrus_acronym": gyrus_acronym,
            "gyrus_acronym_norm": normalize_label(gyrus_acronym),
            "gyrus_full": gyrus_full,
            "gyrus_full_norm": normalize_label(gyrus_full),
            "description": desc,
            "description_norm": normalize_label(desc),
            "left_id": int(left_id) if pd.notna(left_id) else None,
            "right_id": int(right_id) if pd.notna(right_id) else None,
        })

    out = pd.DataFrame(rows)

    print("\n=== BRAINNETOME LABEL TABLE ===")
    print(f"Loaded BrainNetome label rows: {len(out)}")
    print("First 15 BrainNetome rows:")
    print(
        out[
            ["code", "left_id", "right_id", "gyrus", "description"]
        ].head(15).to_string(index=False)
    )

    print("\nBrainNetome families found:")
    print(out["gyrus_acronym"].value_counts().sort_index().to_string())

    return out


# ============================================================
# BRAINNETOME LABEL INTERPRETATION
# ============================================================

def extract_brainnetome_code_query(label):
    """
    Extract BrainNetome code from mapped_label.

    This applies to ALL BrainNetome families, not just IPL.

    Examples accepted:
    SFG_L_7_7
    SFG_R_7_7
    SFG_L(R)_7_7

    MTG_L_4_*
    MTG_R_4_*
    MTG_L(R)_4_*

    INS_L_6_2
    INS_R_6_2
    INS_L(R)_6_2

    Returns:
    - canonical_code_query using L(R), because BNA_subregions.xlsx stores paired rows as L(R)
    - sides requested by the code
    - side_token found in the code
    """

    s = str(label).strip()

    pattern = r"([A-Za-z]+)_(L\(R\)|L|R)_(\d+)_(\d+|\*)"

    m = re.search(pattern, s, flags=re.IGNORECASE)

    if not m:
        return None, None, None

    prefix = m.group(1).upper()
    side_token = m.group(2).upper()
    major = m.group(3)
    minor = m.group(4)

    canonical_code = f"{prefix}_L(R)_{major}_{minor}"

    if side_token == "L":
        sides = ["left"]
    elif side_token == "R":
        sides = ["right"]
    else:
        sides = ["left", "right"]

    return canonical_code, sides, side_token


def detect_requested_sides_from_text(label):
    """
    Detect requested hemisphere from non-code text.

    Rules:
    - Left means left only
    - Right means right only
    - Bilateral, both, or bi means both
    - No side means None
    """

    s = str(label).strip().lower()

    if re.search(r"\bbilateral\b|\bboth\b|\bbi\b", s):
        return ["left", "right"]

    if re.search(r"\bleft\b", s):
        return ["left"]

    if re.search(r"\bright\b", s):
        return ["right"]

    return None


def strip_side_words(label):
    """
    Remove natural-language side words but preserve BrainNetome code structure.
    """

    s = str(label)

    # Do not remove L/R inside code tokens like SFG_L_7_7.
    s = re.sub(r"\bbilateral\b|\bboth\b|\bbi\b", " ", s, flags=re.IGNORECASE)
    s = re.sub(r"\bleft\b|\bright\b", " ", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+", " ", s).strip()

    return s


def get_ids_from_matches(matches, sides):
    """
    Convert matched BrainNetome rows to atlas indices using side rules.
    """

    indices = []

    for _, m in matches.iterrows():
        if "left" in sides and pd.notna(m["left_id"]):
            indices.append(int(m["left_id"]))

        if "right" in sides and pd.notna(m["right_id"]):
            indices.append(int(m["right_id"]))

    return sorted(set(indices))


def describe_matches(matches, max_rows=12):
    """
    Short readable match summary for print statements.
    """

    if matches.empty:
        return "None"

    show = matches[
        ["code", "left_id", "right_id", "gyrus_acronym", "gyrus_full", "description"]
    ].head(max_rows)

    return show.to_string(index=False)


def resolve_brainnetome_indices(mapped_label, row, bna_table):
    """
    Resolve a mapped BrainNetome label into one or more integer atlas IDs.

    Global BrainNetome rules:
    - REGION_L_x_y      -> left ID only
    - REGION_R_x_y      -> right ID only
    - REGION_L(R)_x_y   -> both IDs
    - REGION_L_x_*      -> all left matching rows
    - REGION_R_x_*      -> all right matching rows
    - REGION_L(R)_x_*   -> all left and right matching rows

    Broad labels:
    - Left MTG          -> all left MTG rows
    - Right MTG         -> all right MTG rows
    - MTG               -> all left and right MTG rows
    - Left Inferior Parietal Lobule -> all left IPL rows if it matches gyrus_full
    """

    label = str(mapped_label).strip()
    study_id = row.get(study_col, "")

    code_query, code_sides, side_token = extract_brainnetome_code_query(label)

    # If there is no BrainNetome code and atlas_index is present, trust atlas_index.
    # This preserves coordinate-derived mappings.
    if code_query is None and atlas_index_col in row.index:
        idxs = parse_index_values(row.get(atlas_index_col))

        if idxs:
            if verbose_resolution:
                print("\n--- BRAINNETOME RESOLUTION ---")
                print(f"Study ID: {study_id}")
                print(f"Input label: {label}")
                print("Detected code: None")
                print(f"atlas_index column used directly: {idxs}")
                print("Interpretation: coordinate/manual index already provided")
            return idxs, "atlas_index", "atlas_index column used directly"

    # Side from code takes priority over side from text.
    if code_sides is not None:
        sides = code_sides
        side_source = f"code side token {side_token}"
    else:
        sides = detect_requested_sides_from_text(label)
        side_source = "text side words"

    if sides is None:
        sides = ["left", "right"]
        side_source = "no side specified -> both"

    stripped = strip_side_words(label)

    matches = pd.DataFrame()
    match_method = None

    # 1. Exact or wildcard BrainNetome code matching.
    if code_query is not None:
        code_norm = normalize_code(code_query)

        if "*" in code_query:
            prefix = code_norm.replace("*", "")
            matches = bna_table[
                bna_table["code_norm"].str.startswith(prefix)
            ].copy()
            match_method = f"wildcard code prefix {prefix}"
        else:
            matches = bna_table[
                bna_table["code_norm"] == code_norm
            ].copy()
            match_method = f"exact code {code_norm}"

    # 2. Broad parent/gyrus/description matching.
    if matches.empty:
        q_norm = normalize_label(stripped)
        q_code = normalize_code(stripped)

        # Acronym match: SFG, MFG, IPL, MTG, INS, BG, PhG, etc.
        matches = bna_table[
            bna_table["gyrus_acronym_norm"] == q_norm
        ].copy()

        if not matches.empty:
            match_method = f"gyrus acronym match: {q_norm}"

        # Full gyrus match: Inferior Parietal Lobule, Middle Temporal Gyrus, etc.
        if matches.empty:
            matches = bna_table[
                (bna_table["gyrus_full_norm"] == q_norm) |
                (bna_table["gyrus"].apply(lambda x: q_norm in normalize_label(x)))
            ].copy()

            if not matches.empty:
                match_method = f"gyrus full-name match: {q_norm}"

        # Code prefix match: user writes SFG, MTG, INS-like text.
        if matches.empty and q_code:
            matches = bna_table[
                bna_table["code_norm"].str.startswith(q_code)
            ].copy()

            if not matches.empty:
                match_method = f"code prefix match: {q_code}"

        # Description match: A10m, A24cd, A46, A41/42, etc.
        if matches.empty:
            matches = bna_table[
                bna_table["description_norm"].str.contains(
                    q_norm,
                    regex=False,
                    na=False
                )
            ].copy()

            if not matches.empty:
                match_method = f"description contains: {q_norm}"

    if matches.empty:
        if verbose_resolution:
            print("\n--- BRAINNETOME RESOLUTION FAILED ---")
            print(f"Study ID: {study_id}")
            print(f"Input label: {label}")
            print(f"Detected code query: {code_query}")
            print(f"Requested sides: {sides} ({side_source})")
            print("No matching BrainNetome rows found.")
        return [], "brainnetome_unmatched", "no matching BrainNetome rows"

    indices = get_ids_from_matches(matches, sides)

    if verbose_resolution:
        print("\n--- BRAINNETOME RESOLUTION ---")
        print(f"Study ID: {study_id}")
        print(f"Input label: {label}")
        print(f"Detected code query: {code_query}")
        print(f"Requested sides: {sides} ({side_source})")
        print(f"Match method: {match_method}")
        print("Matched BrainNetome rows:")
        print(describe_matches(matches))
        print(f"Resolved atlas indices: {indices}")

    return indices, "brainnetome_label", match_method


# ============================================================
# GENERIC LABEL MATCHING FOR HO SUBCORTICAL / SUIT
# ============================================================

def make_label_to_indices_from_index_to_label(index_to_label):
    out = {}

    for idx, lab in index_to_label.items():
        lab_norm = normalize_label(lab)

        if lab_norm:
            out.setdefault(lab_norm, []).append(int(idx))

    return out


def make_label_to_indices_from_list(labels):
    out = {}

    for idx, lab in enumerate(labels):
        lab_norm = normalize_label(lab)

        if lab_norm and lab_norm not in ["background", "none"]:
            out.setdefault(lab_norm, []).append(int(idx))

    return out


def resolve_generic_indices(mapped_label, row, label_to_indices, atlas_name):
    """
    Resolve HO subcortical or SUIT labels.
    Uses atlas_index if available; otherwise exact normalized label matching.
    """

    label = str(mapped_label).strip()
    study_id = row.get(study_col, "")

    if atlas_index_col in row.index:
        idxs = parse_index_values(row.get(atlas_index_col))

        if idxs:
            if verbose_resolution:
                print(f"\n--- {atlas_name.upper()} RESOLUTION ---")
                print(f"Study ID: {study_id}")
                print(f"Input label: {label}")
                print(f"atlas_index column used directly: {idxs}")
            return idxs, "atlas_index", "atlas_index column used directly"

    label_norm = normalize_label(mapped_label)
    idxs = label_to_indices.get(label_norm, [])

    if verbose_resolution:
        print(f"\n--- {atlas_name.upper()} RESOLUTION ---")
        print(f"Study ID: {study_id}")
        print(f"Input label: {label}")
        print(f"Normalized label: {label_norm}")
        print(f"Resolved atlas indices: {idxs}")

    if idxs:
        return sorted(set(idxs)), "label_match", "exact normalized label match"

    return [], "unmatched", "no exact normalized label match"


# ============================================================
# LOAD SUIT
# ============================================================

def load_suit():
    if not os.path.exists(suit_img_path) or not os.path.exists(suit_labels_path):
        print("WARNING: SUIT files not found.")
        print(f"Expected SUIT image:  {suit_img_path}")
        print(f"Expected SUIT labels: {suit_labels_path}")
        return None, None, None

    img = load_img(suit_img_path)
    data = img.get_fdata()

    labels_df = pd.read_csv(suit_labels_path, sep="\t")

    if "index" in labels_df.columns:
        index_col = "index"
    elif "id" in labels_df.columns:
        index_col = "id"
    elif "label" in labels_df.columns:
        index_col = "label"
    else:
        raise ValueError(
            f"Could not find index column in SUIT TSV: {labels_df.columns.tolist()}"
        )

    if "name" in labels_df.columns:
        name_col = "name"
    elif "label" in labels_df.columns and index_col != "label":
        name_col = "label"
    else:
        raise ValueError(
            f"Could not find name column in SUIT TSV: {labels_df.columns.tolist()}"
        )

    index_to_label = dict(
        zip(
            labels_df[index_col].astype(int),
            labels_df[name_col].astype(str)
        )
    )

    print(f"Loaded SUIT labels: {len(index_to_label)}")

    return img, data, index_to_label


# ============================================================
# EXPAND ROWS TO ATLAS INDICES
# ============================================================

def expand_rows_to_indices(
    df,
    bna_table,
    ho_sub_label_to_indices,
    suit_label_to_indices
):
    expanded = []
    unmatched = []

    print("\n=== ROW-BY-ROW ATLAS INDEX RESOLUTION ===")

    for row_number, (_, row) in enumerate(df.iterrows(), start=1):
        atlas_group = row.get("atlas_group")
        mapped_label = row.get(region_col)

        if pd.isna(mapped_label):
            continue

        print("\n============================================================")
        print(f"Resolving row {row_number}/{len(df)}")
        print(f"Study ID: {row.get(study_col)}")
        print(f"Mapped label: {mapped_label}")
        print(f"Atlas: {row.get(atlas_col)}")
        print(f"Atlas source: {row.get(atlas_source_col)}")
        print(f"Atlas group: {atlas_group}")

        if atlas_group == "brainnetome":
            indices, resolve_method, interpretation = resolve_brainnetome_indices(
                mapped_label=mapped_label,
                row=row,
                bna_table=bna_table
            )

        elif atlas_group == "ho_subcortical":
            indices, resolve_method, interpretation = resolve_generic_indices(
                mapped_label=mapped_label,
                row=row,
                label_to_indices=ho_sub_label_to_indices,
                atlas_name="Harvard-Oxford subcortical"
            )

        elif atlas_group == "suit":
            indices, resolve_method, interpretation = resolve_generic_indices(
                mapped_label=mapped_label,
                row=row,
                label_to_indices=suit_label_to_indices,
                atlas_name="SUIT"
            )

        else:
            indices = []
            resolve_method = "unassigned_atlas"
            interpretation = "atlas group was unassigned"

        print(f"Final interpretation: {interpretation}")
        print(f"Final resolved indices: {indices}")

        if not indices:
            unmatched.append({
                "row_number": row_number,
                "Study ID": row.get(study_col),
                "mapped_label": mapped_label,
                "atlas": row.get(atlas_col),
                "atlas_source": row.get(atlas_source_col),
                "atlas_group": atlas_group,
                "resolve_method": resolve_method,
                "interpretation": interpretation,
            })
            continue

        for idx in indices:
            new_row = row.copy()
            new_row["resolved_atlas_index"] = int(idx)
            new_row["resolved_index_source"] = resolve_method
            new_row["resolved_interpretation"] = interpretation
            expanded.append(new_row)

    expanded_df = pd.DataFrame(expanded)
    unmatched_df = pd.DataFrame(unmatched)

    return expanded_df, unmatched_df


# ============================================================
# INDEX FILTER
# ============================================================

def apply_index_filter(atlas_df, atlas_name):
    """
    Filter by total weight per atlas index.

    top_percent_within_each_atlas = 1.0 keeps all indices.
    """

    if atlas_df.empty:
        return atlas_df

    index_weights = (
        atlas_df
        .groupby("resolved_atlas_index", as_index=False)[weight_col]
        .sum()
        .rename(columns={weight_col: "total_weight"})
        .sort_values("total_weight", ascending=False)
        .reset_index(drop=True)
    )

    if index_weights.empty:
        return atlas_df.iloc[0:0].copy()

    n_keep = int(np.ceil(len(index_weights) * top_percent_within_each_atlas))
    n_keep = max(n_keep, 1)

    cutoff_weight = index_weights.loc[n_keep - 1, "total_weight"]

    included_indices = index_weights.loc[
        index_weights["total_weight"] >= cutoff_weight,
        "resolved_atlas_index"
    ].tolist()

    print(f"\n=== INDEX FILTER: {atlas_name} ===")
    print(f"Total indices: {len(index_weights)}")
    print(f"Top percent: {top_percent_within_each_atlas * 100:.0f}%")
    print(f"Nominal indices included: {n_keep}")
    print(f"Cutoff weight: {cutoff_weight}")
    print(f"Indices included after ties: {len(included_indices)}")

    print("\nIndex weights:")
    for _, r in index_weights.iterrows():
        marker = "INCLUDED" if r["resolved_atlas_index"] in included_indices else "excluded"
        print(f"  - {int(r['resolved_atlas_index'])}: {r['total_weight']} [{marker}]")

    return atlas_df[
        atlas_df["resolved_atlas_index"].isin(included_indices)
    ].copy()


# ============================================================
# BUILD WEIGHTED IMAGE
# ============================================================

def build_weighted_img_from_indices(
    atlas_df,
    atlas_img,
    atlas_data,
    atlas_name
):
    weighted_data = np.zeros(atlas_data.shape, dtype=float)

    used_indices = set()
    missing_indices = set()

    print(f"\n=== MAP BUILDING DETAILS: {atlas_name} ===")

    for _, row in atlas_df.iterrows():
        idx = int(row["resolved_atlas_index"])
        weight = get_weight(row)
        mapped_label = row.get(region_col)
        study_id = row.get(study_col)

        mask = atlas_data == idx

        if not np.any(mask):
            missing_indices.add(idx)
            print(
                f"  WARNING: index {idx} not found in atlas data | "
                f"Study ID={study_id} | label={mapped_label}"
            )
            continue

        voxel_count = int(np.count_nonzero(mask))
        weighted_data[mask] += weight
        used_indices.add(idx)

        print(
            f"  Added weight {weight} to index {idx} "
            f"({voxel_count} voxels) | Study ID={study_id} | label={mapped_label}"
        )

    nonzero_voxels = int(np.count_nonzero(weighted_data))

    print(f"\n=== MAP BUILDING SUMMARY: {atlas_name} ===")
    print(f"Rows passed to builder: {len(atlas_df)}")
    print(f"Unique indices used:    {len(used_indices)}")
    print(f"Missing indices:        {len(missing_indices)}")
    print(f"Nonzero voxels:         {nonzero_voxels}")

    if missing_indices:
        print("Missing atlas indices:")
        for idx in sorted(missing_indices):
            print(f"  - {idx}")

    weighted_img = nib.Nifti1Image(
        weighted_data.astype(np.float32),
        affine=atlas_img.affine
    )

    weighted_img.header.set_data_dtype(np.float32)
    weighted_img.header["scl_slope"] = 1
    weighted_img.header["scl_inter"] = 0

    return weighted_img, nonzero_voxels


def save_atlas_map(
    atlas_df,
    atlas_name,
    out_filename,
    atlas_img,
    atlas_data
):
    if atlas_df.empty:
        print(f"No rows available for {atlas_name}; no map saved.")
        return None

    atlas_df = apply_index_filter(atlas_df, atlas_name)

    if atlas_df.empty:
        print(f"No rows remain after filtering for {atlas_name}; no map saved.")
        return None

    print(f"\n=== ATLAS SUMMARY BEFORE SAVING: {atlas_name} ===")
    print(f"Rows included: {len(atlas_df)}")
    print(f"Unique resolved indices: {atlas_df['resolved_atlas_index'].nunique()}")

    summary = (
        atlas_df
        .groupby("resolved_atlas_index", as_index=False)[weight_col]
        .sum()
        .rename(columns={weight_col: "total_weight"})
        .sort_values("total_weight", ascending=False)
    )

    print("\nResolved index summary:")
    print(summary.to_string(index=False))

    weighted_img, nonzero_voxels = build_weighted_img_from_indices(
        atlas_df=atlas_df,
        atlas_img=atlas_img,
        atlas_data=atlas_data,
        atlas_name=atlas_name
    )

    if nonzero_voxels == 0:
        print(f"WARNING: {atlas_name} produced 0 nonzero voxels. Not saving empty map.")
        return None

    out_path = os.path.join(output_dir, out_filename)

    nib.save(weighted_img, out_path)

    print(f"Saved {atlas_name} map: {out_path}")

    return out_path


# ============================================================
# MAIN
# ============================================================

os.makedirs(output_dir, exist_ok=True)

print("\n=== LOAD MAPPING OUTPUT ===")
df = pd.read_excel(mapping_file)

required_cols = [
    study_col,
    weight_col,
    region_col,
    atlas_col,
    atlas_source_col,
]

missing = [c for c in required_cols if c not in df.columns]

if missing:
    raise ValueError(f"Missing required columns in mapping file: {missing}")

print(f"Loaded rows: {len(df)}")
print("Columns found:")
print(df.columns.tolist())

df = apply_mechanistic_filter(df)

df[weight_col] = pd.to_numeric(
    df[weight_col],
    errors="coerce"
).fillna(1)

df = df.dropna(subset=[region_col]).copy()

df["atlas_group"] = df.apply(assign_atlas_group, axis=1)

print("\n=== ATLAS GROUP COUNTS BEFORE EXPANSION ===")
print(df["atlas_group"].value_counts(dropna=False).to_string())

unassigned = df[df["atlas_group"] == "unassigned"].copy()

if not unassigned.empty:
    print("\nWARNING: Unassigned rows found:")
    print(
        unassigned[
            [study_col, region_col, atlas_col, atlas_source_col]
        ].drop_duplicates().to_string(index=False)
    )


# ============================================================
# LOAD ATLASES
# ============================================================

print("\n=== LOAD BRAINNETOME ===")

if not os.path.exists(brainnetome_img_path):
    raise FileNotFoundError(f"BrainNetome image not found: {brainnetome_img_path}")

if not os.path.exists(brainnetome_labels_path):
    raise FileNotFoundError(f"BrainNetome label file not found: {brainnetome_labels_path}")

brainnetome_img = load_img(brainnetome_img_path)
brainnetome_data = brainnetome_img.get_fdata()

bna_table = load_brainnetome_label_table(brainnetome_labels_path)

print("BrainNetome image shape:", brainnetome_data.shape)
print("BrainNetome voxel value range:", np.nanmin(brainnetome_data), "to", np.nanmax(brainnetome_data))
print("BrainNetome nonzero voxels:", int(np.count_nonzero(brainnetome_data)))


print("\n=== LOAD HARVARD-OXFORD SUBCORTICAL ===")

ho_sub = datasets.fetch_atlas_harvard_oxford(
    "sub-maxprob-thr25-2mm"
)

ho_sub_img = load_img(ho_sub.maps)
ho_sub_data = ho_sub_img.get_fdata()
ho_sub_labels = list(ho_sub.labels)

ho_sub_label_to_indices = make_label_to_indices_from_list(ho_sub_labels)

print(f"Loaded HO subcortical labels: {len(ho_sub_labels)}")
print("HO subcortical voxel value range:", np.nanmin(ho_sub_data), "to", np.nanmax(ho_sub_data))
print("First 30 HO subcortical labels:")
for i, lab in list(enumerate(ho_sub_labels))[:30]:
    print(f"  {i}: {lab}")


print("\n=== LOAD SUIT ===")

suit_img, suit_data, suit_index_to_label = load_suit()

if suit_img is not None:
    suit_label_to_indices = make_label_to_indices_from_index_to_label(
        suit_index_to_label
    )
    print("SUIT voxel value range:", np.nanmin(suit_data), "to", np.nanmax(suit_data))
else:
    suit_label_to_indices = {}


# ============================================================
# EXPAND TO ATLAS INDICES
# ============================================================

expanded_df, unmatched_df = expand_rows_to_indices(
    df=df,
    bna_table=bna_table,
    ho_sub_label_to_indices=ho_sub_label_to_indices,
    suit_label_to_indices=suit_label_to_indices
)

if expanded_df.empty:
    raise RuntimeError(
        "No rows could be resolved to atlas indices. "
        "Check mapped_label, atlas, atlas_source, and atlas_index columns."
    )

print("\n=== EXPANSION SUMMARY ===")
print(f"Rows before expansion: {len(df)}")
print(f"Rows after expansion:  {len(expanded_df)}")
print(f"Unmatched rows:        {len(unmatched_df)}")

print("\n=== EXPANDED ATLAS GROUP COUNTS ===")
print(expanded_df["atlas_group"].value_counts(dropna=False).to_string())

print("\n=== RESOLVED INDEX SOURCE COUNTS ===")
print(expanded_df["resolved_index_source"].value_counts(dropna=False).to_string())


# ============================================================
# DUPLICATE MANAGEMENT
# Same study contributes once per atlas index per atlas group.
# ============================================================

before_n = len(expanded_df)

expanded_df = expanded_df.drop_duplicates(
    subset=[
        study_col,
        "atlas_group",
        "resolved_atlas_index"
    ]
).copy()

after_n = len(expanded_df)

print("\n=== DUPLICATE MANAGEMENT ===")
print(f"Rows before duplicate removal: {before_n}")
print(f"Rows after duplicate removal:  {after_n}")
print(f"Duplicates removed:            {before_n - after_n}")


# ============================================================
# SAVE AUDIT TABLES
# ============================================================

expanded_audit_path = os.path.join(
    output_dir,
    f"expanded_resolved_indices_mechanistic_{mechanistic_suffix}.xlsx"
)

expanded_df.to_excel(expanded_audit_path, index=False)

print(f"\nSaved expanded index audit table: {expanded_audit_path}")

if not unmatched_df.empty:
    unmatched_path = os.path.join(
        output_dir,
        f"unmatched_rows_mechanistic_{mechanistic_suffix}.xlsx"
    )

    unmatched_df.to_excel(unmatched_path, index=False)

    print(f"Saved unmatched rows table: {unmatched_path}")


# ============================================================
# SPLIT BY ATLAS GROUP
# ============================================================

brainnetome_df = expanded_df[
    expanded_df["atlas_group"] == "brainnetome"
].copy()

ho_sub_df = expanded_df[
    expanded_df["atlas_group"] == "ho_subcortical"
].copy()

suit_df = expanded_df[
    expanded_df["atlas_group"] == "suit"
].copy()


# ============================================================
# BUILD AND SAVE MAPS
# ============================================================

saved_files = []

out = save_atlas_map(
    atlas_df=brainnetome_df,
    atlas_name="BrainNetome",
    out_filename=f"brainnetome_weighted_mechanistic_{mechanistic_suffix}.nii.gz",
    atlas_img=brainnetome_img,
    atlas_data=brainnetome_data
)

if out:
    saved_files.append(out)


out = save_atlas_map(
    atlas_df=ho_sub_df,
    atlas_name="Harvard-Oxford subcortical",
    out_filename=f"harvard_oxford_subcortical_weighted_mechanistic_{mechanistic_suffix}.nii.gz",
    atlas_img=ho_sub_img,
    atlas_data=ho_sub_data
)

if out:
    saved_files.append(out)


if suit_img is not None:
    out = save_atlas_map(
        atlas_df=suit_df,
        atlas_name="SUIT cerebellum",
        out_filename=f"suit_cerebellum_weighted_mechanistic_{mechanistic_suffix}.nii.gz",
        atlas_img=suit_img,
        atlas_data=suit_data
    )

    if out:
        saved_files.append(out)
else:
    print("SUIT atlas unavailable; no SUIT map saved.")


# ============================================================
# FINAL SUMMARY
# ============================================================

if not saved_files:
    raise RuntimeError(
        "No atlas-specific maps were created. "
        "Check atlas labels, atlas_index values, mapped_label values, "
        "and the Mechanistic? filter."
    )

print("\n=== SAVED ATLAS-SPECIFIC MAPS ===")

for path in saved_files:
    print(path)

print("\n=== COMPLETE ===")
print(f"Output directory: {output_dir}")