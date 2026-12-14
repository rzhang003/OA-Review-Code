# pip install pandas numpy nibabel nilearn rapidfuzz openpyxl

import os
import re
import glob
import xml.etree.ElementTree as ET

import pandas as pd
import numpy as np
import nibabel as nib
from nilearn import datasets
from rapidfuzz import process, fuzz


# ============================================================
# USER SETTINGS
# ============================================================

excel_file = "Data_Extraction_Sheet.xlsx"
sheet_name = "Structural ROI Summary Table"

study_col = "Study ID"
sample_size_col = "Sample Size"
region_col = "Region"
x_col = "x"
y_col = "y"
z_col = "z"
plane_col = "Plane"
mechanistic_col = "Mechanistic?"
similarity_threshold = 85

suit_img_path = "atl-Anatom_space-MNI_dseg.nii"
suit_labels_path = "atl-Anatom.tsv"

output_file = "brain_mapping_results.xlsx"


# ============================================================
# HELPERS
# ============================================================

def load_img(img_or_path):
    if isinstance(img_or_path, nib.Nifti1Image):
        return img_or_path
    return nib.load(img_or_path)


def extract_patient_n(row_val):
    if pd.isna(row_val):
        return None

    s = str(row_val).strip()

    match = re.match(r"(\d+)\s*\(\s*(\d+)\s*\)", s)
    if match:
        total = int(match.group(1))
        control = int(match.group(2))
        return total - control

    match = re.match(r"^\d+$", s)
    if match:
        return int(s)

    return None


def is_valid_coord(row):
    return (
        pd.notna(row.get(x_col)) and
        pd.notna(row.get(y_col)) and
        pd.notna(row.get(z_col))
    )


def get_coord_space(row):
    plane = str(row.get(plane_col, "")).strip().lower()

    if plane in ["mni", "mni152"]:
        return "MNI"
    if plane in ["tal", "talairach", "talrach"]:
        return "Talairach"

    return "Unknown"


def tal_to_mni(x, y, z):
    tal = np.array([float(x), float(y), float(z), 1.0])

    mni_to_tal = np.array([
        [0.9254,  0.0024, -0.0118, -1.0207],
        [-0.0048, 0.9316, -0.0871, -1.7667],
        [0.0152,  0.0883,  0.8924,  4.0926],
        [0,       0,       0,       1]
    ])

    tal_to_mni_matrix = np.linalg.inv(mni_to_tal)
    mni = tal_to_mni_matrix @ tal

    return float(mni[0]), float(mni[1]), float(mni[2])


def is_mni(x, y, z):
    return (
        -100 <= float(x) <= 100 and
        -140 <= float(y) <= 100 and
        -80 <= float(z) <= 120
    )


def detect_laterality(region):
    r = str(region).lower()

    if "ipsilateral" in r:
        return "right"
    if "contralateral" in r:
        return "left"
    if re.search(r"\bleft\b", r):
        return "left"
    if re.search(r"\bright\b", r):
        return "right"

    return "bilateral"


def normalize_name(s):
    s = str(s).lower().strip()
    s = s.replace("’", "'")
    s = s.replace("-", " ")
    s = s.replace("_", " ")
    s = s.replace("/", " ")

    s = re.sub(r"\bleft\b|\bright\b|\bbilateral\b", "", s)
    s = re.sub(r"\bipsilateral\b|\bcontralateral\b", "", s)

    s = re.sub(r"\b[lr]\b$", "", s)
    s = re.sub(r"\([lr]\)$", "", s)

    s = s.replace("cortex", "")
    s = s.replace("gyrus", "")
    s = re.sub(r"\s+", " ", s).strip()

    return s


def atlas_laterality(label):
    label = str(label).strip().lower()

    if re.search(r"\bleft\b", label):
        return "left"
    if re.search(r"\bright\b", label):
        return "right"

    if re.search(r"\bl$", label) or re.search(r"\(l\)$", label):
        return "left"
    if re.search(r"\br$", label) or re.search(r"\(r\)$", label):
        return "right"

    return "bilateral_or_midline"


def is_cerebellum(region):
    return "cerebell" in str(region).lower()


white_matter_keywords = [
    "corpus callosum",
    "corpus collosum",
    "genu",
    "splenium",
    "fimbria",
    "fornix",
    "stria terminalis",
    "internal capsule",
    "external capsule",
    "corona radiata",
    "thalamic radiation",
    "sagittal stratum",
    "superior longitudinal fasciculus",
    "corticospinal tract",
    "cingulum",
    "cerebral peduncle",
    "cerebellar peduncle",
    "medial lemniscus",
    "pontine crossing tract",
]


def choose_atlas_family(region):
    r = str(region).lower()

    for kw in white_matter_keywords:
        if kw in r:
            return "JHU"

    if is_cerebellum(r):
        return "SUIT"

    return "Harvard-Oxford"


def voxel_value_at_mni(img, data, x, y, z):
    coord = np.array([float(x), float(y), float(z)])

    voxel = nib.affines.apply_affine(
        np.linalg.inv(img.affine),
        coord
    )

    voxel = np.round(voxel).astype(int)

    if np.any(voxel < 0) or np.any(voxel >= data.shape):
        return None, tuple(voxel)

    val = int(data[tuple(voxel)])

    if val == 0:
        return None, tuple(voxel)

    return val, tuple(voxel)


def label_from_index(labels, idx):
    if idx is None:
        return None

    if 0 <= idx < len(labels):
        lab = labels[idx]
        if str(lab).lower() not in ["background", "none", ""]:
            return str(lab)

    return None


# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_excel(excel_file, sheet_name=sheet_name)

required_input_cols = [
    study_col,
    sample_size_col,
    region_col,
    mechanistic_col,
]
missing_input_cols = [c for c in required_input_cols if c not in df.columns]

if missing_input_cols:
    raise ValueError(f"Missing required input columns: {missing_input_cols}")

df["patient_n"] = df[sample_size_col].apply(extract_patient_n)


# ============================================================
# LOAD HARVARD-OXFORD
# ============================================================

print("Loading Harvard-Oxford...")

ho_cort = datasets.fetch_atlas_harvard_oxford("cort-maxprob-thr25-2mm")
ho_sub = datasets.fetch_atlas_harvard_oxford("sub-maxprob-thr25-2mm")

ho_cort_img = load_img(ho_cort.maps)
ho_sub_img = load_img(ho_sub.maps)

ho_cort_data = ho_cort_img.get_fdata()
ho_sub_data = ho_sub_img.get_fdata()

ho_cort_labels = list(ho_cort.labels)
ho_sub_labels = list(ho_sub.labels)


# ============================================================
# LOAD JHU FROM FSL
# ============================================================

def find_jhu():
    search_roots = [
        os.environ.get("FSLDIR"),
        "/usr/local/fsl",
        "/usr/share/fsl",
        "/usr/share/fsl/6.0",
        "/opt/fsl",
    ]

    xml_candidates = []
    nii_candidates = []

    for root in search_roots:
        if not root:
            continue

        xml_candidates += glob.glob(
            os.path.join(root, "**", "*JHU*ICBM*label*.xml"),
            recursive=True
        )
        nii_candidates += glob.glob(
            os.path.join(root, "**", "*JHU*ICBM*label*.nii*"),
            recursive=True
        )

        xml_candidates += glob.glob(
            os.path.join(root, "**", "JHU-labels.xml"),
            recursive=True
        )
        nii_candidates += glob.glob(
            os.path.join(root, "**", "JHU-labels-*.nii*"),
            recursive=True
        )

    return sorted(set(xml_candidates)), sorted(set(nii_candidates))


xmls, niis = find_jhu()

jhu_img = None
jhu_data = None
jhu_labels = None

if xmls and niis:
    print("Loading JHU...")

    jhu_xml = xmls[0]

    niis_sorted = sorted(
        niis,
        key=lambda p: (
            "2mm" not in os.path.basename(p).lower(),
            os.path.basename(p)
        )
    )

    jhu_nii = niis_sorted[0]

    print("Using JHU XML:", jhu_xml)
    print("Using JHU NIfTI:", jhu_nii)

    tree = ET.parse(jhu_xml)
    root = tree.getroot()

    jhu_labels = ["Background"]

    for label in root.iter("label"):
        if label.text:
            jhu_labels.append(label.text.strip())

    jhu_img = load_img(jhu_nii)
    jhu_data = jhu_img.get_fdata()

else:
    print("WARNING: JHU atlas not found.")


# ============================================================
# LOAD SUIT
# ============================================================

HAVE_SUIT = os.path.exists(suit_img_path) and os.path.exists(suit_labels_path)

suit_img = None
suit_data = None
suit_index_to_label = {}

if HAVE_SUIT:
    print("Loading SUIT cerebellum atlas...")

    suit_img = load_img(suit_img_path)
    suit_data = suit_img.get_fdata()

    suit_labels_df = pd.read_csv(suit_labels_path, sep="\t")

    if "index" in suit_labels_df.columns:
        index_col = "index"
    elif "id" in suit_labels_df.columns:
        index_col = "id"
    elif "label" in suit_labels_df.columns:
        index_col = "label"
    else:
        raise ValueError(f"Could not find index column in SUIT TSV: {suit_labels_df.columns.tolist()}")

    if "name" in suit_labels_df.columns:
        name_col = "name"
    elif "label" in suit_labels_df.columns and index_col != "label":
        name_col = "label"
    else:
        raise ValueError(f"Could not find name column in SUIT TSV: {suit_labels_df.columns.tolist()}")

    suit_index_to_label = dict(
        zip(
            suit_labels_df[index_col].astype(int),
            suit_labels_df[name_col].astype(str)
        )
    )

else:
    print("WARNING: SUIT atlas files not found.")


# ============================================================
# BUILD ATLAS TABLE
# ============================================================

atlas_rows = []


def add_labels(labels, source, family):
    for i, lab in enumerate(labels):
        lab = str(lab).strip()

        if lab.lower() not in ["background", "none", ""]:
            atlas_rows.append({
                "label": lab,
                "source": source,
                "family": family,
                "norm": normalize_name(lab),
                "lat": atlas_laterality(lab),
                "atlas_index": i,
            })


add_labels(ho_cort_labels, "HO cortical", "Harvard-Oxford")
add_labels(ho_sub_labels, "HO subcortical", "Harvard-Oxford")

if jhu_labels:
    add_labels(jhu_labels, "JHU", "JHU")

if HAVE_SUIT:
    for idx, lab in suit_index_to_label.items():
        lab = str(lab).strip()

        if lab.lower() not in ["background", "none", ""]:
            atlas_rows.append({
                "label": lab,
                "source": "SUIT",
                "family": "SUIT",
                "norm": normalize_name(lab),
                "lat": atlas_laterality(lab),
                "atlas_index": idx,
            })

atlas_df = pd.DataFrame(atlas_rows).drop_duplicates()

print("\n=== ATLAS FAMILY COUNTS ===")
print(atlas_df["family"].value_counts())


# ============================================================
# LOOKUPS
# ============================================================

def coordinate_lookup(region, x, y, z):
    preferred = choose_atlas_family(region)

    lookups = []

    if preferred == "SUIT" and HAVE_SUIT:
        lookups.append(("SUIT", "SUIT", suit_img, suit_data, None, suit_index_to_label))

    if preferred == "JHU" and jhu_img is not None:
        lookups.append(("JHU", "JHU", jhu_img, jhu_data, jhu_labels, None))

    lookups.extend([
        ("Harvard-Oxford", "HO cortical", ho_cort_img, ho_cort_data, ho_cort_labels, None),
        ("Harvard-Oxford", "HO subcortical", ho_sub_img, ho_sub_data, ho_sub_labels, None),
    ])

    if preferred != "SUIT" and HAVE_SUIT:
        lookups.append(("SUIT", "SUIT", suit_img, suit_data, None, suit_index_to_label))

    if preferred != "JHU" and jhu_img is not None:
        lookups.append(("JHU", "JHU", jhu_img, jhu_data, jhu_labels, None))

    for family, source, img, data, labels, index_to_label in lookups:
        idx, voxel = voxel_value_at_mni(img, data, x, y, z)

        if idx is None:
            continue

        if index_to_label is not None:
            lab = index_to_label.get(int(idx))
        else:
            lab = label_from_index(labels, idx)

        if lab:
            return {
                "mapped_label": lab,
                "atlas": family,
                "atlas_source": source,
                "method": "coordinate",
                "voxel_index": voxel,
                "atlas_index": idx,
                "score": None,
                "needs_review": False,
            }

    return {
        "mapped_label": None,
        "atlas": preferred,
        "atlas_source": None,
        "method": "coordinate_failed",
        "voxel_index": None,
        "atlas_index": None,
        "score": None,
        "needs_review": True,
    }


def text_lookup(region):
    preferred = choose_atlas_family(region)
    lat = detect_laterality(region)
    q = normalize_name(region)

    candidate_df = atlas_df[atlas_df["family"] == preferred].copy()

    if candidate_df.empty:
        candidate_df = atlas_df.copy()

    candidate_df = candidate_df.reset_index(drop=True)

    if lat in ["left", "right"]:
        candidate_df = candidate_df[
            candidate_df["lat"].isin([lat, "bilateral_or_midline"])
        ].copy()

        best = process.extractOne(
            q,
            candidate_df["norm"].tolist(),
            scorer=fuzz.token_sort_ratio
        )

        if best is None:
            return {"method": "text_failed", "needs_review": True}

        _, score, pos = best
        row = candidate_df.iloc[pos]

        return {
            "mapped_label": row["label"],
            "atlas": row["family"],
            "atlas_source": row["source"],
            "method": "text",
            "score": score,
            "needs_review": score < similarity_threshold,
        }

    best = process.extractOne(
        q,
        candidate_df["norm"].tolist(),
        scorer=fuzz.token_sort_ratio
    )

    if best is None:
        return {"method": "text_failed", "needs_review": True}

    _, score, pos = best
    base_row = candidate_df.iloc[pos]
    base_name = normalize_name(base_row["label"])

    hemi_matches = candidate_df[
        (candidate_df["norm"] == base_name) &
        (candidate_df["lat"].isin(["left", "right"]))
    ]

    if not hemi_matches.empty:
        return {
            "mapped_label": list(hemi_matches["label"]),
            "atlas": base_row["family"],
            "atlas_source": base_row["source"],
            "method": "text_bilateral",
            "score": score,
            "needs_review": score < similarity_threshold,
        }

    return {
        "mapped_label": base_row["label"],
        "atlas": base_row["family"],
        "atlas_source": base_row["source"],
        "method": "text",
        "score": score,
        "needs_review": score < similarity_threshold,
    }


# ============================================================
# MAIN LOOP
# ============================================================

results = []

for i, r in df.iterrows():
    region = r.get(region_col)

    if pd.isna(region):
        continue

    region = str(region).strip()

    has_xyz = is_valid_coord(r)
    coord_space = get_coord_space(r)
    converted_from_talairach = False
    coords_are_mni = False
    coordinate_lookup_failed = False

    raw_x = r.get(x_col)
    raw_y = r.get(y_col)
    raw_z = r.get(z_col)

    if has_xyz:
        x = float(raw_x)
        y = float(raw_y)
        z = float(raw_z)

        if coord_space == "Talairach":
            x, y, z = tal_to_mni(x, y, z)
            converted_from_talairach = True

        if coord_space in ["MNI", "Talairach"]:
            coords_are_mni = is_mni(x, y, z)

            if coords_are_mni:
                mapping = coordinate_lookup(region, x, y, z)

                if mapping.get("method") == "coordinate_failed" or mapping.get("mapped_label") is None:
                    coordinate_lookup_failed = True
                    mapping = text_lookup(region)
                    mapping["method"] = "text_fallback_after_coordinate_failed"
                    mapping["coordinate_lookup_failed"] = True
                else:
                    mapping["coordinate_lookup_failed"] = False

            else:
                coordinate_lookup_failed = True
                mapping = text_lookup(region)
                mapping["method"] = "text_fallback_after_invalid_mni"
                mapping["coordinate_lookup_failed"] = True

        else:
            coordinate_lookup_failed = True
            mapping = text_lookup(region)
            mapping["method"] = "text_fallback_after_unknown_plane"
            mapping["coordinate_lookup_failed"] = True

    else:
        x, y, z = None, None, None
        mapping = text_lookup(region)
        mapping["coordinate_lookup_failed"] = False

    results.append({
        "row_index": i,
        "Study ID": r.get(study_col),
        "Sample Size": r.get(sample_size_col),
        "patient_n": r.get("patient_n"),
        "Mechanistic?": r.get(mechanistic_col),

        "original_region": region,
        "plane_raw": r.get(plane_col),
        "coord_space_interpreted": coord_space,
        "converted_from_talairach": converted_from_talairach,

        "mapping_used": mapping.get("method"),
        "used_coordinate_mapping": mapping.get("method") == "coordinate",
        "used_text_mapping": mapping.get("method") in [
            "text",
            "text_bilateral",
            "text_fallback_after_coordinate_failed",
            "text_fallback_after_invalid_mni",
            "text_fallback_after_unknown_plane",
            "text_failed",
        ],

        "has_xyz": has_xyz,
        "coords_are_mni_after_conversion": coords_are_mni,
        "coordinate_lookup_failed": mapping.get("coordinate_lookup_failed", coordinate_lookup_failed),

        "mni_x": x if has_xyz and coords_are_mni else None,
        "mni_y": y if has_xyz and coords_are_mni else None,
        "mni_z": z if has_xyz and coords_are_mni else None,

        "raw_x": raw_x,
        "raw_y": raw_y,
        "raw_z": raw_z,

        "mapped_label": mapping.get("mapped_label"),
        "atlas": mapping.get("atlas"),
        "atlas_source": mapping.get("atlas_source"),
        "similarity_score": mapping.get("score"),
        "needs_review": mapping.get("needs_review"),
    })


out = pd.DataFrame(results)


# ============================================================
# EXPAND BILATERAL ROWS AND SAVE
# ============================================================

expanded_rows = []

for _, row in out.iterrows():
    labels = row["mapped_label"]

    if isinstance(labels, list):
        for lab in labels:
            new_row = row.copy()
            new_row["mapped_label"] = lab
            expanded_rows.append(new_row)
    else:
        expanded_rows.append(row)

final_df = pd.DataFrame(expanded_rows)


order = [
    "coordinate",
    "text_bilateral",
    "text_fallback_after_coordinate_failed",
    "text_fallback_after_invalid_mni",
    "text_fallback_after_unknown_plane",
    "text",
    "text_failed",
]

final_df["mapping_used"] = pd.Categorical(
    final_df["mapping_used"],
    categories=order,
    ordered=True
)

final_df = final_df.sort_values(
    by=["mapping_used", "similarity_score"],
    ascending=[True, True]
)

pd.set_option("display.max_rows", None)
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 280)

print("\n=== MAPPING METHOD COUNTS ===")
print(final_df["mapping_used"].value_counts(dropna=False))

print("\n=== FINAL MAPPING TABLE ===")
print(final_df)

final_df.to_excel(output_file, index=False)

print(f"\nSaved results to: {output_file}")