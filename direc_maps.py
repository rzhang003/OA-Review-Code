# pip install pandas numpy nibabel nilearn openpyxl

import os
import re
import glob
import xml.etree.ElementTree as ET

import pandas as pd
import numpy as np
import nibabel as nib
from nilearn import datasets
from nilearn.image import resample_to_img


# ============================================================
# SETTINGS
# ============================================================

# Add as many mapping files as you want here.
# They should all have the same core columns:
# Study ID, patient_n, mapped_label, atlas, atlas_source, Mechanistic?, mood
mapping_files = [
     "directional_structural_brain_mapping_results_brainnetome_ho_sub_suit_jhu.xlsx",
    "directional_functional_brain_mapping_results_brainnetome_ho_sub_suit_jhu.xlsx",
]

study_col = "Study ID"
weight_col = "patient_n"
region_col = "mapped_label"
atlas_col = "atlas"
atlas_source_col = "atlas_source"
atlas_index_col = "atlas_index"

mechanistic_col = "Mechanistic?"

# ============================================================
# MAP MODE TOGGLE
# ============================================================
#
# True:
#   Directional map. Increase contributes +patient_n and
#   Decrease contributes -patient_n.
#
# False:
#   Non-directional map. Every included row contributes +patient_n.
#   Increase and Decrease columns are completely ignored and are not required.
DIRECTIONAL_MODE = False

increase_col = "increase"
negative_col = "decrease"

# Internal columns created by this script.
analysis_weight_col = "analysis_weight"
direction_sign_col = "direction_sign"

map_mode_suffix = "directional" if DIRECTIONAL_MODE else "nondirectional"

# Options:
# - "Yes" = mechanistic rows only
# - "No" = non-mechanistic rows only
# - None = all rows
mechanistic_filter = "Yes"

if mechanistic_filter is None:
    mechanistic_suffix = "all"
else:
    mechanistic_suffix = mechanistic_filter.strip().lower()


# ============================================================
# MOOD / FUNCTION FILTER TOGGLE
# ============================================================
#
# False:
#   Do not filter on either Mood or Function.
#
# True:
#   Filter using MOOD_FUNCTION_COLUMN and MOOD_FUNCTION_VALUE.
#
# MOOD_FUNCTION_COLUMN must be either "mood" or "function".
APPLY_MOOD_FUNCTION_FILTER = False
MOOD_FUNCTION_COLUMN = "mood"
MOOD_FUNCTION_VALUE = 1

if MOOD_FUNCTION_COLUMN not in ["mood", "function"]:
    raise ValueError(
        'MOOD_FUNCTION_COLUMN must be either "mood" or "function".'
    )

mood_col = MOOD_FUNCTION_COLUMN
mood_filter = (
    MOOD_FUNCTION_VALUE
    if APPLY_MOOD_FUNCTION_FILTER
    else None
)

mood_suffix = (
    str(mood_filter)
    if mood_filter is not None
    else "all"
)

output_dir = (
    f"{map_mode_suffix}"
    f"_{mechanistic_suffix}"
    f"_{mood_col}_{mood_suffix}"
)

# BrainNetome
brainnetome_img_path = "BNA_MPM_thr25_1.25mm.nii.gz"
brainnetome_labels_path = "BNA_subregions.xlsx"

# SUIT
suit_img_path = "atl-Anatom_space-MNI_dseg.nii"
suit_labels_path = "atl-Anatom.tsv"

# Region/index retention:
# 1.0 = keep all indices.
# 0.30 = keep top 30% by total signed weight within each atlas.
top_percent_within_each_atlas = 1.0

# If True, same Study ID can contribute once per atlas index PER mapping file.
# If False, the same Study ID contributes once per atlas index across all files.
treat_mapping_files_as_separate_evidence_streams = True

# Print every row’s interpretation.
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


def resolve_existing_column(df, candidates, human_name):
    """
    Resolve a column name from a list of possible spellings.
    Matching is case-insensitive and ignores surrounding whitespace.
    """

    exact_cols = set(df.columns)

    for c in candidates:
        if c in exact_cols:
            return c

    normalized = {
        str(c).strip().lower(): c
        for c in df.columns
    }

    for c in candidates:
        key = str(c).strip().lower()
        if key in normalized:
            return normalized[key]

    raise ValueError(
        f"Could not find {human_name} column. Tried: {candidates}. "
        f"Available columns: {df.columns.tolist()}"
    )


def is_one(x):
    """
    Treat 1, 1.0, '1', 'yes', 'true', and 'y' as positive flags.
    Everything else is treated as 0.
    """

    if pd.isna(x):
        return 0

    if isinstance(x, (int, float, np.integer, np.floating)):
        return 1 if float(x) == 1.0 else 0

    s = str(x).strip().lower()

    if s in ["1", "1.0", "yes", "y", "true", "t"]:
        return 1

    return 0


def get_base_weight(row):
    """
    Base magnitude for each row, usually patient_n.
    """

    val = row.get(weight_col, None)

    if pd.isna(val):
        return 1.0

    try:
        return float(val)
    except Exception:
        return 1.0


def get_direction_sign(row):
    """
    Directional sign from Increase and Decrease/negative columns.

    Increase == 1 gives +1.
    Negative/Decrease == 1 gives -1.
    If both are 0, sign = 0.
    If both are 1, sign = 0 because +1 and -1 cancel.
    """

    inc = is_one(row.get(increase_col, 0))
    neg = is_one(row.get(negative_col, 0))

    return int(inc - neg)


def get_weight(row):
    """
    Return the final map weight for one row.

    Directional mode:
      +patient_n for Increase
      -patient_n for Decrease

    Non-directional mode:
      +patient_n for every included row, with Increase/Decrease ignored.
    """

    if analysis_weight_col in row.index:
        val = row.get(analysis_weight_col, None)

        if pd.notna(val):
            try:
                return float(val)
            except Exception:
                pass

    base_weight = get_base_weight(row)

    if DIRECTIONAL_MODE:
        return base_weight * get_direction_sign(row)

    return base_weight


def parse_index_values(x):
    """
    Parse atlas_index values such as:
    13
    13.0
    "13"
    "13,14"
    "13; 14"
    "13 14"

    This also works if atlas_index contains a semicolon-separated list
    produced by the multi-wildcard mapping script.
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


def split_mapped_labels(label):
    """
    Split mapped_label strings that contain multiple atlas labels.

    Example:
      IPL_L_6_1; IPL_R_6_1; IPL_L_6_2; IPL_R_6_2

    Split on semicolons, pipes, and newlines.
    Do NOT split on commas because anatomical labels often contain commas.
    """

    if pd.isna(label):
        return []

    s = str(label).strip()

    if not s or s.lower() in ["nan", "none"]:
        return []

    parts = re.split(r"\s*(?:;|\||\n|\r)\s*", s)
    return [p.strip() for p in parts if p and p.strip()]


def combine_resolved_index_results(resolution_results):
    """
    Combine outputs from multiple label-resolution calls.

    Each item should be:
      indices, resolve_method, interpretation
    """

    all_indices = []
    methods = []
    interpretations = []

    for indices, method, interpretation in resolution_results:
        all_indices.extend(indices or [])

        if method:
            methods.append(str(method))

        if interpretation:
            interpretations.append(str(interpretation))

    all_indices = sorted(set(int(x) for x in all_indices))

    method_out = "; ".join(dict.fromkeys(methods)) if methods else "unmatched"
    interpretation_out = (
        "; ".join(dict.fromkeys(interpretations))
        if interpretations
        else "no interpretation"
    )

    return all_indices, method_out, interpretation_out


# ============================================================
# LOAD MULTIPLE MAPPING FILES
# ============================================================

def load_mapping_files(mapping_files):
    print("\n=== LOAD MAPPING OUTPUTS ===")

    dfs = []

    for mapping_file in mapping_files:
        print(f"Loading mapping file: {mapping_file}")

        if not os.path.exists(mapping_file):
            raise FileNotFoundError(f"Mapping file not found: {mapping_file}")

        temp_df = pd.read_excel(mapping_file)
        temp_df["mapping_file_source"] = os.path.basename(mapping_file)

        dfs.append(temp_df)

    if not dfs:
        raise RuntimeError("No mapping files were loaded.")

    df = pd.concat(dfs, ignore_index=True)

    print(f"\nLoaded mapping files: {len(mapping_files)}")
    print(f"Total rows loaded: {len(df)}")
    print("\nRows by source file:")
    print(df["mapping_file_source"].value_counts().to_string())

    return df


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

    print("\nRows after mechanistic filter by source file:")
    print(df["mapping_file_source"].value_counts().to_string())

    return df


# ============================================================
# MOOD / FUNCTION FILTER
# ============================================================

def apply_mood_function_filter(df):
    """
    Optionally filter rows using either the mood or function column.

    Controlled by:
      APPLY_MOOD_FUNCTION_FILTER
      MOOD_FUNCTION_COLUMN
      MOOD_FUNCTION_VALUE
    """

    if mood_filter is None:
        print("\n=== MOOD/FUNCTION FILTER ===")
        print("Mood/function filter disabled: keeping all rows.")
        return df

    if mood_col not in df.columns:
        raise ValueError(
            f"mood_filter is set to {mood_filter}, "
            f"but column {mood_col!r} was not found."
        )

    before_n = len(df)

    df = df.copy()

    df[mood_col] = pd.to_numeric(
        df[mood_col],
        errors="coerce"
    )

    df = df[
        df[mood_col] == mood_filter
    ].copy()

    after_n = len(df)

    print("\n=== MOOD/FUNCTION FILTER ===")
    print(f"Keeping rows where {mood_col} == {mood_filter}")
    print(f"Rows before filter: {before_n}")
    print(f"Rows after filter:  {after_n}")
    print(f"Rows removed:       {before_n - after_n}")

    if df.empty:
        raise RuntimeError(
            f"No rows remain after filtering {mood_col} == {mood_filter}."
        )

    print("\nRows after mood/function filter by source file:")
    print(df["mapping_file_source"].value_counts().to_string())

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

    if (
        "jhu" in text
        or "white matter" in text
        or "white-matter" in text
        or "icbm" in text
        or "dti" in text
    ):
        return "jhu"

    if "suit" in text or "cerebell" in text:
        return "suit"

    return "unassigned"


# ============================================================
# LABEL TABLE READING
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


# ============================================================
# BRAINNETOME LABEL TABLE
# ============================================================

def load_brainnetome_label_table(path):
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

        if desc_col is not None and pd.notna(row[desc_col]):
            desc = str(row[desc_col]).strip()
        else:
            desc = ""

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

    return out


# ============================================================
# BRAINNETOME LABEL INTERPRETATION
# ============================================================

def extract_brainnetome_code_query(label):
    """
    Accepts:
    SFG_L_7_7
    SFG_R_7_7
    SFG_L(R)_7_7
    MTG_L_4_*
    MTG_R_4_*
    MTG_L(R)_4_*
    Amyg_L_2_*
    Hipp_R_2_*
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
    s = str(label).strip().lower()

    if re.search(r"\bbilateral\b|\bboth\b|\bbi\b", s):
        return ["left", "right"]

    if re.search(r"\bleft\b", s):
        return ["left"]

    if re.search(r"\bright\b", s):
        return ["right"]

    return None


def strip_side_words(label):
    s = str(label)
    s = re.sub(r"\bbilateral\b|\bboth\b|\bbi\b", " ", s, flags=re.IGNORECASE)
    s = re.sub(r"\bleft\b|\bright\b", " ", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def get_ids_from_matches(matches, sides):
    indices = []

    for _, m in matches.iterrows():
        if "left" in sides and pd.notna(m["left_id"]):
            indices.append(int(m["left_id"]))

        if "right" in sides and pd.notna(m["right_id"]):
            indices.append(int(m["right_id"]))

    return sorted(set(indices))


def describe_matches(matches, max_rows=12):
    if matches.empty:
        return "None"

    show = matches[
        ["code", "left_id", "right_id", "gyrus_acronym", "gyrus_full", "description"]
    ].head(max_rows)

    return show.to_string(index=False)


def resolve_brainnetome_indices_single(mapped_label, row, bna_table):
    """
    Resolve exactly one BrainNetome label/code string.

    This function intentionally handles one label at a time.
    The wrapper resolve_brainnetome_indices() splits semicolon-separated
    mapped_label strings and calls this function once per label.
    """

    label = str(mapped_label).strip()
    study_id = row.get(study_col, "")
    source_file = row.get("mapping_file_source", "")

    code_query, code_sides, side_token = extract_brainnetome_code_query(label)

    # If this is not a BrainNetome code and atlas_index exists, use atlas_index directly.
    if code_query is None and atlas_index_col in row.index:
        idxs = parse_index_values(row.get(atlas_index_col))

        if idxs:
            if verbose_resolution:
                print("\n--- BRAINNETOME RESOLUTION ---")
                print(f"Source file: {source_file}")
                print(f"Study ID: {study_id}")
                print(f"Input label: {label}")
                print("Detected code: None")
                print(f"atlas_index column used directly: {idxs}")

            return idxs, "atlas_index", "atlas_index column used directly"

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

    # Code-based matching.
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

    # Text-based matching fallback.
    if matches.empty:
        q_norm = normalize_label(stripped)
        q_code = normalize_code(stripped)

        matches = bna_table[
            bna_table["gyrus_acronym_norm"] == q_norm
        ].copy()

        if not matches.empty:
            match_method = f"gyrus acronym match: {q_norm}"

        if matches.empty:
            matches = bna_table[
                (bna_table["gyrus_full_norm"] == q_norm) |
                (bna_table["gyrus"].apply(lambda x: q_norm in normalize_label(x)))
            ].copy()

            if not matches.empty:
                match_method = f"gyrus full-name match: {q_norm}"

        if matches.empty and q_code:
            matches = bna_table[
                bna_table["code_norm"].str.startswith(q_code)
            ].copy()

            if not matches.empty:
                match_method = f"code prefix match: {q_code}"

        if matches.empty and q_norm:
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
            print(f"Source file: {source_file}")
            print(f"Study ID: {study_id}")
            print(f"Input label: {label}")
            print("No matching BrainNetome rows found.")

        return [], "brainnetome_unmatched", "no matching BrainNetome rows"

    indices = get_ids_from_matches(matches, sides)

    if verbose_resolution:
        print("\n--- BRAINNETOME RESOLUTION ---")
        print(f"Source file: {source_file}")
        print(f"Study ID: {study_id}")
        print(f"Input label: {label}")
        print(f"Detected code query: {code_query}")
        print(f"Requested sides: {sides} ({side_source})")
        print(f"Match method: {match_method}")
        print("Matched BrainNetome rows:")
        print(describe_matches(matches))
        print(f"Resolved atlas indices: {indices}")

    return indices, "brainnetome_label", match_method


def resolve_brainnetome_indices(mapped_label, row, bna_table):
    """
    Resolve BrainNetome labels to atlas indices.

    Important:
    This wrapper handles mapped_label strings containing multiple
    semicolon-separated BrainNetome codes, e.g.:

      IPL_L_6_1; IPL_R_6_1; IPL_L_6_2; IPL_R_6_2

    Without this wrapper, the old regex-based resolver used re.search()
    and only resolved the first code in the string.
    """

    labels = split_mapped_labels(mapped_label)

    if len(labels) <= 1:
        return resolve_brainnetome_indices_single(
            mapped_label=mapped_label,
            row=row,
            bna_table=bna_table
        )

    if verbose_resolution:
        print("\n--- BRAINNETOME MULTI-LABEL RESOLUTION ---")
        print(f"Input mapped_label contained {len(labels)} labels:")
        for lab in labels:
            print(f"  - {lab}")

    resolution_results = []

    for lab in labels:
        indices, resolve_method, interpretation = resolve_brainnetome_indices_single(
            mapped_label=lab,
            row=row,
            bna_table=bna_table
        )

        resolution_results.append(
            (indices, resolve_method, f"{lab}: {interpretation}")
        )

    indices, resolve_method, interpretation = combine_resolved_index_results(
        resolution_results
    )

    if verbose_resolution:
        print("\n--- BRAINNETOME MULTI-LABEL FINAL RESULT ---")
        print(f"Resolved combined indices: {indices}")
        print(f"Resolve method: {resolve_method}")
        print(f"Interpretation: {interpretation}")

    return indices, resolve_method, interpretation


# ============================================================
# GENERIC LABEL MATCHING FOR HO / SUIT / JHU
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


def resolve_generic_indices_single(mapped_label, row, label_to_indices, atlas_name):
    """
    Resolve exactly one generic atlas label for HO / SUIT / JHU.
    """

    label = str(mapped_label).strip()
    study_id = row.get(study_col, "")
    source_file = row.get("mapping_file_source", "")

    if atlas_index_col in row.index:
        idxs = parse_index_values(row.get(atlas_index_col))

        if idxs:
            if verbose_resolution:
                print(f"\n--- {atlas_name.upper()} RESOLUTION ---")
                print(f"Source file: {source_file}")
                print(f"Study ID: {study_id}")
                print(f"Input label: {label}")
                print(f"atlas_index column used directly: {idxs}")

            return idxs, "atlas_index", "atlas_index column used directly"

    label_norm = normalize_label(mapped_label)
    idxs = label_to_indices.get(label_norm, [])

    if verbose_resolution:
        print(f"\n--- {atlas_name.upper()} RESOLUTION ---")
        print(f"Source file: {source_file}")
        print(f"Study ID: {study_id}")
        print(f"Input label: {label}")
        print(f"Normalized label: {label_norm}")
        print(f"Resolved atlas indices: {idxs}")

    if idxs:
        return sorted(set(idxs)), "label_match", "exact normalized label match"

    return [], "unmatched", "no exact normalized label match"


def resolve_generic_indices(mapped_label, row, label_to_indices, atlas_name):
    """
    Resolve generic atlas labels to indices.

    This wrapper handles mapped_label strings containing multiple
    semicolon-separated labels for HO / SUIT / JHU as well.
    """

    labels = split_mapped_labels(mapped_label)

    if len(labels) <= 1:
        return resolve_generic_indices_single(
            mapped_label=mapped_label,
            row=row,
            label_to_indices=label_to_indices,
            atlas_name=atlas_name
        )

    if verbose_resolution:
        print(f"\n--- {atlas_name.upper()} MULTI-LABEL RESOLUTION ---")
        print(f"Input mapped_label contained {len(labels)} labels:")
        for lab in labels:
            print(f"  - {lab}")

    resolution_results = []

    for lab in labels:
        indices, resolve_method, interpretation = resolve_generic_indices_single(
            mapped_label=lab,
            row=row,
            label_to_indices=label_to_indices,
            atlas_name=atlas_name
        )

        resolution_results.append(
            (indices, resolve_method, f"{lab}: {interpretation}")
        )

    indices, resolve_method, interpretation = combine_resolved_index_results(
        resolution_results
    )

    if verbose_resolution:
        print(f"\n--- {atlas_name.upper()} MULTI-LABEL FINAL RESULT ---")
        print(f"Resolved combined indices: {indices}")
        print(f"Resolve method: {resolve_method}")
        print(f"Interpretation: {interpretation}")

    return indices, resolve_method, interpretation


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
# LOAD JHU
# ============================================================

def load_jhu():
    search_roots = []

    if os.environ.get("FSLDIR"):
        search_roots.append(os.environ["FSLDIR"])

    search_roots.extend([
        os.path.expanduser("~/nilearn_data/fsl"),
        os.path.expanduser("~/nilearn_data"),
        os.path.expanduser("~/fsl"),
        "/usr/local/fsl",
        "/usr/share/fsl",
        "/usr/share/fsl/6.0",
        "/opt/fsl",
    ])

    xml_candidates = []
    nii_candidates = []

    for root in search_roots:
        if not root or not os.path.exists(root):
            continue

        xml_candidates.extend(
            glob.glob(os.path.join(root, "**", "JHU-labels.xml"), recursive=True)
        )
        xml_candidates.extend(
            glob.glob(os.path.join(root, "**", "*JHU*labels*.xml"), recursive=True)
        )
        xml_candidates.extend(
            glob.glob(os.path.join(root, "**", "*JHU*ICBM*label*.xml"), recursive=True)
        )

        nii_candidates.extend(
            glob.glob(os.path.join(root, "**", "JHU-labels*.nii*"), recursive=True)
        )
        nii_candidates.extend(
            glob.glob(os.path.join(root, "**", "*JHU*labels*.nii*"), recursive=True)
        )
        nii_candidates.extend(
            glob.glob(os.path.join(root, "**", "*JHU*ICBM*label*.nii*"), recursive=True)
        )

    xml_candidates = sorted(set(xml_candidates))

    nii_candidates = sorted(
        set(nii_candidates),
        key=lambda p: (
            "2mm" not in os.path.basename(p).lower(),
            os.path.basename(p).lower()
        )
    )

    if not xml_candidates or not nii_candidates:
        print("\nWARNING: JHU atlas files not found.")
        print("Searched roots:")
        for root in search_roots:
            print(f"  - {root}")
        return None, None, None

    jhu_xml = xml_candidates[0]
    jhu_nii = nii_candidates[0]

    print("\n=== LOAD JHU ===")
    print("Using JHU XML:", jhu_xml)
    print("Using JHU NIfTI:", jhu_nii)

    tree = ET.parse(jhu_xml)
    root = tree.getroot()

    index_to_label = {}
    fallback_index = 1

    for label in root.iter("label"):
        if label.text is None:
            continue

        lab = label.text.strip()

        if lab.lower() in ["background", "none", ""]:
            continue

        index_attr = (
            label.attrib.get("index")
            or label.attrib.get("value")
            or label.attrib.get("id")
        )

        if index_attr is not None:
            idx = int(index_attr)
        else:
            idx = fallback_index
            fallback_index += 1

        index_to_label[idx] = lab

    img = load_img(jhu_nii)
    data = img.get_fdata()

    print(f"Loaded JHU labels: {len(index_to_label)}")
    print(f"JHU voxel value range: {np.nanmin(data)} to {np.nanmax(data)}")

    return img, data, index_to_label


# ============================================================
# EXPAND ROWS TO ATLAS INDICES
# ============================================================

def expand_rows_to_indices(
    df,
    bna_table,
    ho_sub_label_to_indices,
    suit_label_to_indices,
    jhu_label_to_indices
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
        print(f"Source file: {row.get('mapping_file_source')}")
        print(f"Study ID: {row.get(study_col)}")
        print(f"Mapped label: {mapped_label}")
        print(f"Atlas: {row.get(atlas_col)}")
        print(f"Atlas source: {row.get(atlas_source_col)}")
        print(f"Atlas group: {atlas_group}")
        print(f"{mechanistic_col}: {row.get(mechanistic_col)}")
        print(f"{mood_col}: {row.get(mood_col)}")
        print(
            f"Map mode: "
            f"{'directional' if DIRECTIONAL_MODE else 'non-directional'}"
        )

        if DIRECTIONAL_MODE:
            print(f"{increase_col}: {row.get(increase_col)}")
            print(f"{negative_col}: {row.get(negative_col)}")
            print(f"{direction_sign_col}: {row.get(direction_sign_col)}")
        else:
            print("Increase/Decrease columns: ignored")

        print(f"{analysis_weight_col}: {row.get(analysis_weight_col)}")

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

        elif atlas_group == "jhu":
            indices, resolve_method, interpretation = resolve_generic_indices(
                mapped_label=mapped_label,
                row=row,
                label_to_indices=jhu_label_to_indices,
                atlas_name="JHU"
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
                "mapping_file_source": row.get("mapping_file_source"),
                "Study ID": row.get(study_col),
                "mapped_label": mapped_label,
                "atlas": row.get(atlas_col),
                "atlas_source": row.get(atlas_source_col),
                "atlas_group": atlas_group,
                mechanistic_col: row.get(mechanistic_col),
                mood_col: row.get(mood_col),
                increase_col: row.get(increase_col),
                negative_col: row.get(negative_col),
                direction_sign_col: row.get(direction_sign_col),
                analysis_weight_col: row.get(analysis_weight_col),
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
    if atlas_df.empty:
        return atlas_df

    index_weights = (
        atlas_df
        .groupby("resolved_atlas_index", as_index=False)[analysis_weight_col]
        .sum()
        .rename(columns={analysis_weight_col: "total_weight"})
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
        source_file = row.get("mapping_file_source")

        mask = atlas_data == idx

        if not np.any(mask):
            missing_indices.add(idx)
            print(
                f"  WARNING: index {idx} not found in atlas data | "
                f"Source={source_file} | Study ID={study_id} | label={mapped_label}"
            )
            continue

        voxel_count = int(np.count_nonzero(mask))
        weighted_data[mask] += weight
        used_indices.add(idx)

        print(
            f"  Added map weight {weight} to index {idx} "
            f"({voxel_count} voxels) | Source={source_file} | "
            f"Study ID={study_id} | label={mapped_label}"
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
        return None, None

    atlas_df = apply_index_filter(atlas_df, atlas_name)

    if atlas_df.empty:
        print(f"No rows remain after filtering for {atlas_name}; no map saved.")
        return None, None

    print(f"\n=== ATLAS SUMMARY BEFORE SAVING: {atlas_name} ===")
    print(f"Rows included: {len(atlas_df)}")
    print(f"Unique resolved indices: {atlas_df['resolved_atlas_index'].nunique()}")

    summary = (
        atlas_df
        .groupby("resolved_atlas_index", as_index=False)[analysis_weight_col]
        .sum()
        .rename(columns={analysis_weight_col: "total_weight"})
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
        return None, None

    out_path = os.path.join(output_dir, out_filename)

    nib.save(weighted_img, out_path)

    print(f"Saved {atlas_name} map: {out_path}")

    return out_path, weighted_img


# ============================================================
# COMBINE MAPS
# ============================================================

def combine_weighted_maps(weighted_imgs, reference_img, out_filename):
    """
    Resample all individual weighted maps to one reference grid and sum them.

    BrainNetome is used as the reference grid by default.
    Nearest-neighbor interpolation is used to avoid smoothing region weights.
    """

    if not weighted_imgs:
        print("No weighted images available to combine.")
        return None

    reference_img = load_img(reference_img)
    combined_data = np.zeros(reference_img.shape, dtype=np.float32)

    print("\n=== COMBINING ALL ATLASES ===")
    print("Reference grid: BrainNetome")
    print("Reference shape:", reference_img.shape)

    for name, img in weighted_imgs:
        print(f"Adding map to combined image: {name}")

        if img.shape != reference_img.shape or not np.allclose(img.affine, reference_img.affine):
            print(f"  Resampling {name} to BrainNetome grid...")

            img_resampled = resample_to_img(
                source_img=img,
                target_img=reference_img,
                interpolation="nearest",
                force_resample=True,
                copy_header=True
            )
        else:
            img_resampled = img

        data = img_resampled.get_fdata()
        combined_data += data.astype(np.float32)

        print(f"  Nonzero voxels after adding {name}: {np.count_nonzero(combined_data)}")

    combined_img = nib.Nifti1Image(
        combined_data.astype(np.float32),
        affine=reference_img.affine
    )

    combined_img.header.set_data_dtype(np.float32)
    combined_img.header["scl_slope"] = 1
    combined_img.header["scl_inter"] = 0

    out_path = os.path.join(output_dir, out_filename)
    nib.save(combined_img, out_path)

    print(f"Saved combined all-atlas map: {out_path}")

    return out_path


# ============================================================
# MAIN
# ============================================================

os.makedirs(output_dir, exist_ok=True)

df = load_mapping_files(mapping_files)

print("\n=== MAP MODE ===")
print(f"DIRECTIONAL_MODE: {DIRECTIONAL_MODE}")
print(
    "Mode: directional (+Increase / -Decrease)"
    if DIRECTIONAL_MODE
    else "Mode: non-directional (all included rows contribute +patient_n)"
)

# Increase/decrease columns are resolved and required only in directional mode.
if DIRECTIONAL_MODE:
    increase_col = resolve_existing_column(
        df,
        [increase_col, "Increase", "increase", "Increased", "increased"],
        "Increase"
    )

    negative_col = resolve_existing_column(
        df,
        [
            negative_col,
            "Decrease",
            "decrease",
            "Negative",
            "negative",
            "Reduced",
            "reduced",
        ],
        "Decrease/negative"
    )

    print("\n=== DIRECTIONAL WEIGHTING COLUMNS ===")
    print(f"Increase column: {increase_col}")
    print(f"Negative/decrease column: {negative_col}")
else:
    print("\nIncrease and Decrease columns will not be read or required.")

required_cols = [
    study_col,
    weight_col,
    region_col,
    atlas_col,
    atlas_source_col,
]

if DIRECTIONAL_MODE:
    required_cols.extend([
        increase_col,
        negative_col,
    ])

if mechanistic_filter is not None:
    required_cols.append(mechanistic_col)

if mood_filter is not None:
    required_cols.append(mood_col)

missing = [c for c in required_cols if c not in df.columns]

if missing:
    raise ValueError(f"Missing required columns in mapping files: {missing}")

print("\nColumns found:")
print(df.columns.tolist())

print("\n=== ACTIVE MOOD/FUNCTION SETTINGS ===")
print(f"APPLY_MOOD_FUNCTION_FILTER: {APPLY_MOOD_FUNCTION_FILTER}")
print(f"MOOD_FUNCTION_COLUMN: {MOOD_FUNCTION_COLUMN}")
print(f"MOOD_FUNCTION_VALUE: {MOOD_FUNCTION_VALUE}")

df = apply_mechanistic_filter(df)
df = apply_mood_function_filter(df)

df[weight_col] = pd.to_numeric(
    df[weight_col],
    errors="coerce"
).fillna(1)

if DIRECTIONAL_MODE:
    df[direction_sign_col] = df.apply(
        get_direction_sign,
        axis=1,
    )

    df[analysis_weight_col] = (
        df[weight_col] * df[direction_sign_col]
    )

    print("\n=== DIRECTIONAL WEIGHTING SUMMARY ===")
    print(f"Base weight column: {weight_col}")
    print(f"Map weight column: {analysis_weight_col}")
    print(
        df[direction_sign_col]
        .value_counts(dropna=False)
        .sort_index()
        .to_string()
    )

    print("\nWeight totals by direction sign:")
    print(
        df.groupby(
            direction_sign_col,
            as_index=False,
        )[analysis_weight_col]
        .sum()
        .to_string(index=False)
    )

else:
    # Every included row contributes its positive patient count.
    # Increase/decrease values, even if present, are ignored.
    df[direction_sign_col] = 1
    df[analysis_weight_col] = df[weight_col]

    print("\n=== NON-DIRECTIONAL WEIGHTING SUMMARY ===")
    print("Increase/Decrease columns were ignored.")
    print(f"Base weight column: {weight_col}")
    print(f"Map weight column: {analysis_weight_col}")
    print(f"Rows included: {len(df)}")
    print(
        "Total non-directional weight:",
        float(df[analysis_weight_col].sum()),
    )

df = df.dropna(subset=[region_col]).copy()

df["atlas_group"] = df.apply(assign_atlas_group, axis=1)

print("\n=== ATLAS GROUP COUNTS BEFORE EXPANSION ===")
print(df["atlas_group"].value_counts(dropna=False).to_string())

print("\n=== ATLAS GROUP COUNTS BY SOURCE FILE ===")
print(
    df.groupby(["mapping_file_source", "atlas_group"])
    .size()
    .reset_index(name="n")
    .to_string(index=False)
)

unassigned = df[df["atlas_group"] == "unassigned"].copy()

if not unassigned.empty:
    print("\nWARNING: Unassigned rows found:")
    print(
        unassigned[
            ["mapping_file_source", study_col, region_col, atlas_col, atlas_source_col]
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


print("\n=== LOAD JHU ===")

jhu_img, jhu_data, jhu_index_to_label = load_jhu()

if jhu_img is not None:
    jhu_label_to_indices = make_label_to_indices_from_index_to_label(
        jhu_index_to_label
    )
else:
    jhu_label_to_indices = {}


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
    suit_label_to_indices=suit_label_to_indices,
    jhu_label_to_indices=jhu_label_to_indices
)

if expanded_df.empty:
    raise RuntimeError(
        "No rows could be resolved to atlas indices. "
        "Check mapped_label, atlas, atlas_source, atlas_index, and filters."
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
# ============================================================

before_n = len(expanded_df)

if treat_mapping_files_as_separate_evidence_streams:
    duplicate_subset = [
        "mapping_file_source",
        study_col,
        "atlas_group",
        "resolved_atlas_index",
    ]
else:
    duplicate_subset = [
        study_col,
        "atlas_group",
        "resolved_atlas_index",
    ]

expanded_df = expanded_df.drop_duplicates(
    subset=duplicate_subset
).copy()

after_n = len(expanded_df)

print("\n=== DUPLICATE MANAGEMENT ===")
print(f"Treat mapping files as separate evidence streams: {treat_mapping_files_as_separate_evidence_streams}")
print(f"Duplicate subset: {duplicate_subset}")
print(f"Rows before duplicate removal: {before_n}")
print(f"Rows after duplicate removal:  {after_n}")
print(f"Duplicates removed:            {before_n - after_n}")


# ============================================================
# SAVE AUDIT TABLES
# ============================================================

expanded_audit_path = os.path.join(
    output_dir,
    f"expanded_resolved_indices_{map_mode_suffix}_mechanistic_{mechanistic_suffix}_{mood_col}_{mood_suffix}.xlsx"
)

expanded_df.to_excel(expanded_audit_path, index=False)

print(f"\nSaved expanded index audit table: {expanded_audit_path}")

if not unmatched_df.empty:
    unmatched_path = os.path.join(
        output_dir,
        f"unmatched_rows_{map_mode_suffix}_mechanistic_{mechanistic_suffix}_{mood_col}_{mood_suffix}.xlsx"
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

jhu_df = expanded_df[
    expanded_df["atlas_group"] == "jhu"
].copy()

suit_df = expanded_df[
    expanded_df["atlas_group"] == "suit"
].copy()


# ============================================================
# BUILD, SAVE, AND COLLECT MAPS
# ============================================================

saved_files = []
weighted_imgs_for_combination = []


out_path, out_img = save_atlas_map(
    atlas_df=brainnetome_df,
    atlas_name="BrainNetome",
    out_filename=f"brainnetome_{map_mode_suffix}_weighted_mechanistic_{mechanistic_suffix}_{mood_col}_{mood_suffix}.nii.gz",
    atlas_img=brainnetome_img,
    atlas_data=brainnetome_data
)

if out_path:
    saved_files.append(out_path)
    weighted_imgs_for_combination.append(("BrainNetome", out_img))


out_path, out_img = save_atlas_map(
    atlas_df=ho_sub_df,
    atlas_name="Harvard-Oxford subcortical",
    out_filename=f"harvard_oxford_subcortical_{map_mode_suffix}_weighted_mechanistic_{mechanistic_suffix}_{mood_col}_{mood_suffix}.nii.gz",
    atlas_img=ho_sub_img,
    atlas_data=ho_sub_data
)

if out_path:
    saved_files.append(out_path)
    weighted_imgs_for_combination.append(("Harvard-Oxford subcortical", out_img))


if jhu_img is not None:
    out_path, out_img = save_atlas_map(
        atlas_df=jhu_df,
        atlas_name="JHU white matter",
        out_filename=f"jhu_white_matter_{map_mode_suffix}_weighted_mechanistic_{mechanistic_suffix}_{mood_col}_{mood_suffix}.nii.gz",
        atlas_img=jhu_img,
        atlas_data=jhu_data
    )

    if out_path:
        saved_files.append(out_path)
        weighted_imgs_for_combination.append(("JHU white matter", out_img))
else:
    print("JHU atlas unavailable; no JHU map saved.")


if suit_img is not None:
    out_path, out_img = save_atlas_map(
        atlas_df=suit_df,
        atlas_name="SUIT cerebellum",
        out_filename=f"suit_cerebellum_{map_mode_suffix}_weighted_mechanistic_{mechanistic_suffix}_{mood_col}_{mood_suffix}.nii.gz",
        atlas_img=suit_img,
        atlas_data=suit_data
    )

    if out_path:
        saved_files.append(out_path)
        weighted_imgs_for_combination.append(("SUIT cerebellum", out_img))
else:
    print("SUIT atlas unavailable; no SUIT map saved.")


# ============================================================
# COMBINED ALL-ATLAS MAP
# ============================================================

combined_path = combine_weighted_maps(
    weighted_imgs=weighted_imgs_for_combination,
    reference_img=brainnetome_img,
    out_filename=f"combined_all_atlases_{map_mode_suffix}_weighted_mechanistic_{mechanistic_suffix}_{mood_col}_{mood_suffix}.nii.gz"
)

if combined_path:
    saved_files.append(combined_path)


# ============================================================
# FINAL SUMMARY
# ============================================================

if not saved_files:
    raise RuntimeError(
        "No atlas-specific maps were created. "
        "Check atlas labels, atlas_index values, mapped_label values, "
        "and the Mechanistic?/mood filters."
    )

print("\n=== SAVED MAPS ===")

for path in saved_files:
    print(path)

print("\n=== COMPLETE ===")
print(
    "Map mode:",
    "Directional" if DIRECTIONAL_MODE else "Non-directional",
)
print(
    f"Mechanistic filter: "
    f"{mechanistic_filter if mechanistic_filter is not None else 'All'}"
)
print(
    "Mood/function filter:",
    (
        f"{mood_col} == {mood_filter}"
        if mood_filter is not None
        else "Disabled"
    ),
)
print(f"Output directory: {output_dir}")