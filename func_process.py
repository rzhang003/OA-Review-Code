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
sheet_name = "Functional (Directional)"

study_col = "Study ID"
sample_size_col = "Sample Size"
region_col = "Region"
x_col = "x"
y_col = "y"
z_col = "z"
plane_col = "Plane"

mechanistic_col = "Mechanistic?"
mood_col = "Mood"
function_col = "Function"
increase_col = "Increase"
decrease_col = "Decrease"

similarity_threshold = 85

# BrainNetome atlas files
brainnetome_img_path = "BNA_MPM_thr25_1.25mm.nii.gz"
brainnetome_labels_path = "BNA_subregions.xlsx"

# SUIT cerebellum atlas files
suit_img_path = "atl-Anatom_space-MNI_dseg.nii"
suit_labels_path = "atl-Anatom.tsv"

output_file = "directional_functional_brain_mapping_results_brainnetome_ho_sub_suit_jhu.xlsx"

# Debug printing
verbose_row_output = True

# Harvard-Oxford subcortical labels that must never be matched.
# This prevents generic atlas labels such as:
#   Left/Right Cerebral Cortex
#   Left/Right Cerebral White Matter
# from being returned by either text or coordinate matching.
HO_SUB_EXCLUDED_LABEL_TERMS = [
    "cerebral cortex",
    "cerebral white matter",
]

# Preserve BrainNetome wildcard codes exactly as entered.
#
# Example:
#   Amyg_L_2_*
#
# remains:
#   Amyg_L_2_*
#
# rather than being replaced by Amyg_L_2_1 or Amyg_L_2_2.
# The concrete labels and atlas indices matched by the wildcard are written
# to separate output columns for validation and downstream use.
PRESERVE_BRAINNETOME_WILDCARDS = True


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
    s = s.replace("–", " ")
    s = s.replace("_", " ")
    s = s.replace("/", " ")

    s = re.sub(r"\bleft\b|\bright\b|\bbilateral\b", "", s)
    s = re.sub(r"\bipsilateral\b|\bcontralateral\b", "", s)

    s = re.sub(r"\b[lr]\b$", "", s)
    s = re.sub(r"\([lr]\)$", "", s)

    s = s.replace("cortex", "")
    s = s.replace("gyrus", "")
    s = s.replace("area", "")

    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()

    return s


def is_excluded_ho_sub_label(label):
    """
    Return True for Harvard-Oxford subcortical labels that should never
    be accepted as anatomical matches.
    """
    normalized_label = str(label).lower().strip()

    return any(
        excluded_term in normalized_label
        for excluded_term in HO_SUB_EXCLUDED_LABEL_TERMS
    )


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

    if label.startswith("l_") or label.startswith("lh_"):
        return "left"

    if label.startswith("r_") or label.startswith("rh_"):
        return "right"

    return "bilateral_or_midline"


def is_cerebellum(region):
    return "cerebell" in str(region).lower()


def is_white_matter_or_tract(region):
    r = str(region).lower()

    white_matter_keywords = [
        "fimbria",
        "fornix",
        "corpus callosum",
        "corpus collosum",
        "genu",
        "splenium",
        "body of corpus callosum",
        "body of corpus collosum",
        "corona radiata",
        "anterior corona radiata",
        "superior corona radiata",
        "posterior corona radiata",
        "internal capsule",
        "external capsule",
        "retrolenticular",
        "posterior thalamic radiation",
        "thalamic radiation",
        "sagittal stratum",
        "superior longitudinal fasciculus",
        "inferior longitudinal fasciculus",
        "fronto-occipital fasciculus",
        "uncinate fasciculus",
        "cingulum",
        "corticospinal tract",
        "cerebral peduncle",
        "cerebellar peduncle",
        "superior cerebellar peduncle",
        "middle cerebellar peduncle",
        "inferior cerebellar peduncle",
        "pontine crossing tract",
        "medial lemniscus",
        "tapetum",
        "white matter",
    ]

    return any(keyword in r for keyword in white_matter_keywords)


def is_subcortical(region):
    r = str(region).lower()

    subcortical_keywords = [
        "thalamus",
        "thalamic",
        "caudate",
        "putamen",
        "pallidum",
        "globus pallidus",
        "accumbens",
        "nucleus accumbens",
        "amygdala",
        "hippocampus",
        "brainstem",
        "brain stem",
        "subcallosal",
        "subcollosal",
        "subcallosal area",
        "ventral striatum",
        "striatum",
        "basal ganglia",
        "lentiform",
        "substantia nigra",
        "red nucleus",
    ]

    return any(keyword in r for keyword in subcortical_keywords)


def choose_atlas_family(region):
    """
    Atlas routing:
    - JHU for white-matter / tract regions
    - SUIT for cerebellar gray-matter regions
    - Harvard-Oxford subcortical for subcortical gray-matter regions
    - BrainNetome for cortical / remaining gray-matter regions
    """

    if is_white_matter_or_tract(region):
        return "JHU"

    if is_cerebellum(region):
        return "SUIT"

    if is_subcortical(region):
        return "Harvard-Oxford subcortical"

    return "BrainNetome"


def voxel_value_at_mni(img, data, x, y, z, radius_mm=3):
    """
    Look up atlas label at an MNI coordinate.

    First tries the exact rounded voxel.
    If that voxel is background, searches nearby voxels within radius_mm
    and returns the most frequent nonzero atlas value.
    """

    coord = np.array([float(x), float(y), float(z)])

    voxel_float = nib.affines.apply_affine(
        np.linalg.inv(img.affine),
        coord
    )

    voxel = np.round(voxel_float).astype(int)

    if np.any(voxel < 0) or np.any(voxel >= data.shape):
        return None, tuple(voxel)

    exact_val = int(data[tuple(voxel)])

    if exact_val != 0:
        return exact_val, tuple(voxel)

    voxel_sizes = np.sqrt((img.affine[:3, :3] ** 2).sum(axis=0))
    radius_vox = np.ceil(radius_mm / voxel_sizes).astype(int)

    nearby_values = []
    nearby_voxels = []

    for dx in range(-radius_vox[0], radius_vox[0] + 1):
        for dy in range(-radius_vox[1], radius_vox[1] + 1):
            for dz in range(-radius_vox[2], radius_vox[2] + 1):

                candidate_voxel = voxel + np.array([dx, dy, dz])

                if np.any(candidate_voxel < 0) or np.any(candidate_voxel >= data.shape):
                    continue

                candidate_coord = nib.affines.apply_affine(
                    img.affine,
                    candidate_voxel
                )

                distance_mm = np.linalg.norm(candidate_coord - coord)

                if distance_mm > radius_mm:
                    continue

                val = int(data[tuple(candidate_voxel)])

                if val != 0:
                    nearby_values.append(val)
                    nearby_voxels.append(tuple(candidate_voxel))

    if not nearby_values:
        return None, tuple(voxel)

    values, counts = np.unique(nearby_values, return_counts=True)
    best_val = int(values[np.argmax(counts)])

    best_voxel = nearby_voxels[nearby_values.index(best_val)]

    return best_val, best_voxel


def label_from_index(labels, idx):
    if idx is None:
        return None

    idx = int(idx)

    if 0 <= idx < len(labels):
        lab = labels[idx]

        if str(lab).lower() not in ["background", "none", ""]:
            return str(lab)

    return None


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


def infer_index_and_name_columns(labels_df, atlas_name):
    cols = labels_df.columns.tolist()
    lower_cols = {str(c).lower().strip(): c for c in cols}

    index_candidates = [
        "index",
        "idx",
        "id",
        "label",
        "value",
        "atlas_index",
        "roi",
        "roi_id",
        "number",
    ]

    name_candidates = [
        "name",
        "label_name",
        "region",
        "region_name",
        "description",
        "structure",
        "atlas_label",
        "label",
    ]

    index_col = None
    name_col = None

    for c in index_candidates:
        if c in lower_cols:
            index_col = lower_cols[c]
            break

    for c in name_candidates:
        if c in lower_cols:
            candidate = lower_cols[c]

            if candidate != index_col:
                name_col = candidate
                break

    if index_col is None:
        numeric_cols = []

        for c in cols:
            numeric = pd.to_numeric(labels_df[c], errors="coerce")
            if numeric.notna().sum() > 0:
                numeric_cols.append(c)

        if numeric_cols:
            index_col = numeric_cols[0]

    if name_col is None:
        object_cols = [
            c for c in cols
            if c != index_col and labels_df[c].astype(str).str.strip().ne("").any()
        ]

        if object_cols:
            name_col = object_cols[0]

    if index_col is None or name_col is None:
        raise ValueError(
            f"Could not infer index/name columns for {atlas_name} labels. "
            f"Available columns: {cols}"
        )

    return index_col, name_col


def load_index_to_label(labels_path, atlas_name):
    labels_df = read_label_table(labels_path)

    index_col, name_col = infer_index_and_name_columns(
        labels_df=labels_df,
        atlas_name=atlas_name
    )

    labels_df = labels_df.dropna(subset=[index_col, name_col]).copy()

    labels_df[index_col] = pd.to_numeric(
        labels_df[index_col],
        errors="coerce"
    )

    labels_df = labels_df.dropna(subset=[index_col]).copy()

    index_to_label = dict(
        zip(
            labels_df[index_col].astype(int),
            labels_df[name_col].astype(str)
        )
    )

    print(f"Loaded {atlas_name} labels: {len(index_to_label)}")
    print(f"{atlas_name} index column: {index_col}")
    print(f"{atlas_name} name column:  {name_col}")

    return index_to_label


# ============================================================
# LOAD BRAINNETOME LABELS
# ============================================================

def load_brainnetome_labels(labels_path):
    """
    Load BrainNetome labels from BNA_subregions.xlsx.

    This version preserves BrainNetome code-style labels.

    Example output:
    211 -> Amyg_L_2_1
    212 -> Amyg_R_2_1
    213 -> Amyg_L_2_2
    214 -> Amyg_R_2_2
    """

    labels_df = read_label_table(labels_path)

    print("\n=== BRAINNETOME LABEL FILE COLUMNS ===")
    print(labels_df.columns.tolist())

    labels_df = labels_df.copy()

    if "Lobe" in labels_df.columns:
        labels_df["Lobe"] = labels_df["Lobe"].ffill()

    if "Gyrus" in labels_df.columns:
        labels_df["Gyrus"] = labels_df["Gyrus"].ffill()

    required_cols = [
        "Left and Right Hemisphere",
        "Label ID.L",
        "Label ID.R",
    ]

    missing = [c for c in required_cols if c not in labels_df.columns]

    if missing:
        raise ValueError(
            f"BrainNetome label file missing required columns: {missing}. "
            f"Available columns: {labels_df.columns.tolist()}"
        )

    index_to_label = {}

    for _, row in labels_df.iterrows():
        code = str(row.get("Left and Right Hemisphere", "")).strip()

        if not code or code.lower() in ["nan", "none"]:
            continue

        left_id = pd.to_numeric(row.get("Label ID.L"), errors="coerce")
        right_id = pd.to_numeric(row.get("Label ID.R"), errors="coerce")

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

    print(f"\nLoaded BrainNetome labels: {len(index_to_label)}")
    print("First 20 label keys:", sorted(index_to_label.keys())[:20])
    print("Last 20 label keys:", sorted(index_to_label.keys())[-20:])

    print("\nFirst 20 BrainNetome index-to-label mappings:")
    for idx in sorted(index_to_label.keys())[:20]:
        print(f"  {idx}: {index_to_label[idx]}")

    if len(index_to_label) < 200:
        raise ValueError(
            "BrainNetome label loading failed: fewer than 200 labels were loaded. "
            "Check that brainnetome_labels_path points to BNA_subregions.xlsx."
        )

    return index_to_label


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
        print("White-matter labels will still be marked as JHU, but coordinate lookup cannot use JHU.")
        print("Searched roots:")
        for root in search_roots:
            print(f"  - {root}")
        return None, None, None

    jhu_xml = xml_candidates[0]
    jhu_nii = nii_candidates[0]

    print("\nLoading JHU...")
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
# LOAD DATA
# ============================================================

df = pd.read_excel(excel_file, sheet_name=sheet_name)

required_input_cols = [
    study_col,
    sample_size_col,
    region_col,
    mechanistic_col,
    mood_col,
    function_col,
]

missing_input_cols = [
    c for c in required_input_cols
    if c not in df.columns
]

if missing_input_cols:
    raise ValueError(f"Missing required input columns: {missing_input_cols}")

df["patient_n"] = df[sample_size_col].apply(extract_patient_n)


# ============================================================
# LOAD ATLASES
# ============================================================

print("Loading BrainNetome atlas...")

if not os.path.exists(brainnetome_img_path):
    raise FileNotFoundError(
        f"BrainNetome atlas image not found: {brainnetome_img_path}"
    )

if not os.path.exists(brainnetome_labels_path):
    raise FileNotFoundError(
        f"BrainNetome labels file not found: {brainnetome_labels_path}"
    )

brainnetome_img = load_img(brainnetome_img_path)
brainnetome_data = brainnetome_img.get_fdata()

brainnetome_index_to_label = load_brainnetome_labels(
    labels_path=brainnetome_labels_path
)

print(
    "BrainNetome voxel value range:",
    int(np.nanmin(brainnetome_data)),
    "to",
    int(np.nanmax(brainnetome_data))
)


print("\nLoading Harvard-Oxford subcortical atlas...")

ho_sub = datasets.fetch_atlas_harvard_oxford(
    "sub-maxprob-thr25-2mm"
)

ho_sub_img = load_img(ho_sub.maps)
ho_sub_data = ho_sub_img.get_fdata()
ho_sub_labels = list(ho_sub.labels)

print(f"Loaded Harvard-Oxford subcortical labels: {len(ho_sub_labels)}")
print(
    "Harvard-Oxford subcortical voxel value range:",
    int(np.nanmin(ho_sub_data)),
    "to",
    int(np.nanmax(ho_sub_data))
)


jhu_img, jhu_data, jhu_index_to_label = load_jhu()


HAVE_SUIT = os.path.exists(suit_img_path) and os.path.exists(suit_labels_path)

suit_img = None
suit_data = None
suit_index_to_label = {}

if HAVE_SUIT:
    print("\nLoading SUIT cerebellum atlas...")

    suit_img = load_img(suit_img_path)
    suit_data = suit_img.get_fdata()

    suit_index_to_label = load_index_to_label(
        labels_path=suit_labels_path,
        atlas_name="SUIT"
    )

    print(
        "SUIT voxel value range:",
        int(np.nanmin(suit_data)),
        "to",
        int(np.nanmax(suit_data))
    )

else:
    print("WARNING: SUIT atlas files not found.")
    print(f"Expected SUIT image:  {suit_img_path}")
    print(f"Expected SUIT labels: {suit_labels_path}")


# ============================================================
# BUILD ATLAS TABLE
# ============================================================

atlas_rows = []


def add_index_to_label(index_to_label, source, family):
    if index_to_label is None:
        return

    for idx, lab in index_to_label.items():
        lab = str(lab).strip()

        if lab.lower() not in ["background", "none", ""]:
            atlas_rows.append({
                "label": lab,
                "source": source,
                "family": family,
                "norm": normalize_name(lab),
                "lat": atlas_laterality(lab),
                "atlas_index": int(idx),
            })


add_index_to_label(
    index_to_label=brainnetome_index_to_label,
    source="BrainNetome",
    family="BrainNetome"
)

for idx, lab in enumerate(ho_sub_labels):
    lab = str(lab).strip()

    if lab.lower() in ["background", "none", ""]:
        continue

    if is_excluded_ho_sub_label(lab):
        print(
            "Excluded HO subcortical label from text matching:",
            lab,
        )
        continue

    atlas_rows.append({
        "label": lab,
        "source": "HO subcortical",
        "family": "Harvard-Oxford subcortical",
        "norm": normalize_name(lab),
        "lat": atlas_laterality(lab),
        "atlas_index": int(idx),
    })

add_index_to_label(
    index_to_label=jhu_index_to_label,
    source="JHU white matter",
    family="JHU"
)

if HAVE_SUIT:
    add_index_to_label(
        index_to_label=suit_index_to_label,
        source="SUIT",
        family="SUIT"
    )

atlas_df = pd.DataFrame(atlas_rows).drop_duplicates()

print("\n=== ATLAS FAMILY COUNTS ===")
print(atlas_df["family"].value_counts(dropna=False))


# ============================================================
# MULTI-REGION / WILDCARD HELPERS
# ============================================================

def split_region_terms(region):
    """
    Split multiple requested regions in one cell.

    Supported separators:
      - newline
      - semicolon ;
      - pipe |
      - plus sign with spaces:  + 

    Deliberately does NOT split on commas because some anatomical names
    and atlas labels contain commas.
    """

    if pd.isna(region):
        return []

    s = str(region).strip()
    if not s:
        return []

    parts = re.split(r"\s*(?:\n|\r|;|\||\s+\+\s+)\s*", s)
    return [p.strip() for p in parts if p and p.strip()]


def is_wildcard_region(term):
    """
    Detect wildcard atlas-code inputs.

    Examples:
      ITG_L(R)_7_*
      Hipp_R_2_*
      CG_L_7_*
    """

    term = str(term).strip()
    return "*" in term or "_L(R)_" in term


def wildcard_to_regex(pattern):
    """
    Convert BrainNetome-style wildcard patterns into regex.

    Examples:
      ITG_L(R)_7_* -> ITG_L_7_1 ... ITG_R_7_7
      Hipp_R_2_*   -> Hipp_R_2_1 and Hipp_R_2_2
      CG_L_7_*     -> all left cingulate BrainNetome 7-subregion labels
    """

    pattern = str(pattern).strip()
    escaped = re.escape(pattern)

    escaped = escaped.replace(r"\*", ".*")
    escaped = escaped.replace(r"_L\(R\)_", r"_(?:L|R)_")

    return re.compile(r"^" + escaped + r"$", flags=re.IGNORECASE)


def wildcard_lookup(term):
    """
    Validate a BrainNetome wildcard against the loaded BrainNetome labels
    while preserving the wildcard text exactly in ``mapped_label``.

    Example:
      Amyg_L_2_*

    Output:
      mapped_label = Amyg_L_2_*
      wildcard_expanded_labels = Amyg_L_2_1; Amyg_L_2_2
      atlas_index = 211; 213

    The wildcard is never fuzzily converted to one concrete subregion.
    """

    term = str(term).strip()
    regex = wildcard_to_regex(term)

    # BrainNetome-style wildcard codes are matched only against BrainNetome.
    # Searching all atlases could produce an unintended fuzzy or generic match.
    candidate_df = atlas_df[
        atlas_df["family"] == "BrainNetome"
    ].copy()

    matches = candidate_df[
        candidate_df["label"].astype(str).str.match(regex)
    ].copy()

    if matches.empty:
        return {
            # Preserve the exact input even when validation fails.
            "mapped_label": term if PRESERVE_BRAINNETOME_WILDCARDS else None,
            "wildcard_expanded_labels": None,
            "atlas": "BrainNetome",
            "atlas_source": "BrainNetome",
            "method": "wildcard_preserved_unverified",
            "voxel_index": None,
            "atlas_index": None,
            "score": None,
            "needs_review": True,
            "expanded_match_count": 0,
            "query_term": term,
            "query_terms": term,
        }

    matches = matches.sort_values(
        ["atlas_index", "label"]
    )

    expanded_labels = "; ".join(
        matches["label"].astype(str).tolist()
    )

    expanded_indices = "; ".join(
        matches["atlas_index"].astype(int).astype(str).tolist()
    )

    return {
        # Important: retain the wildcard exactly as the mapped label.
        "mapped_label": (
            term
            if PRESERVE_BRAINNETOME_WILDCARDS
            else expanded_labels
        ),
        # Store the actual matching BrainNetome labels separately.
        "wildcard_expanded_labels": expanded_labels,
        "atlas": "BrainNetome",
        "atlas_source": "BrainNetome",
        "method": "wildcard_preserved",
        "voxel_index": None,
        "atlas_index": expanded_indices,
        "score": None,
        "needs_review": False,
        "expanded_match_count": int(len(matches)),
        "query_term": term,
        "query_terms": term,
    }


def unique_keep_order(values):
    out = []
    seen = set()

    for v in values:
        if v is None:
            continue

        v = str(v).strip()
        if not v:
            continue

        if v not in seen:
            out.append(v)
            seen.add(v)

    return out


def combine_mappings(mappings, original_region):
    """
    Combine several term-level mappings into one row-level mapping.
    """

    if not mappings:
        return {
            "mapped_label": None,
            "atlas": None,
            "atlas_source": None,
            "method": "text_failed",
            "voxel_index": None,
            "atlas_index": None,
            "score": None,
            "needs_review": True,
            "expanded_match_count": 0,
            "wildcard_expanded_labels": None,
            "query_terms": None,
        }

    mapped_labels = []
    atlas_values = []
    source_values = []
    index_values = []
    voxel_values = []
    scores = []
    methods = []
    terms = []
    wildcard_expanded_values = []
    needs_review = False
    expanded_match_count = 0

    for m in mappings:
        if m.get("mapped_label") is not None:
            mapped_labels.append(str(m.get("mapped_label")))

        if m.get("atlas") is not None:
            atlas_values.extend([
                x.strip()
                for x in str(m.get("atlas")).split(";")
                if x.strip()
            ])

        if m.get("atlas_source") is not None:
            source_values.extend([
                x.strip()
                for x in str(m.get("atlas_source")).split(";")
                if x.strip()
            ])

        if m.get("atlas_index") is not None:
            index_values.extend([
                x.strip()
                for x in str(m.get("atlas_index")).split(";")
                if x.strip()
            ])

        if m.get("voxel_index") is not None:
            voxel_values.append(str(m.get("voxel_index")))

        if m.get("score") is not None:
            scores.append(float(m.get("score")))

        if m.get("method") is not None:
            methods.append(str(m.get("method")))

        if m.get("query_term") is not None:
            terms.append(str(m.get("query_term")))

        if m.get("wildcard_expanded_labels") is not None:
            wildcard_expanded_values.extend([
                x.strip()
                for x in str(m.get("wildcard_expanded_labels")).split(";")
                if x.strip()
            ])

        needs_review = needs_review or bool(m.get("needs_review"))
        expanded_match_count += int(
            m.get("expanded_match_count") or
            (1 if m.get("mapped_label") else 0)
        )

    unique_methods = unique_keep_order(methods)

    if len(mappings) == 1:
        method = unique_methods[0] if unique_methods else "text_failed"
    else:
        method = "multi_" + "+".join(unique_methods)

    return {
        "mapped_label": "; ".join(mapped_labels) if mapped_labels else None,
        "atlas": "; ".join(unique_keep_order(atlas_values)) if atlas_values else None,
        "atlas_source": "; ".join(unique_keep_order(source_values)) if source_values else None,
        "method": method,
        "voxel_index": "; ".join(unique_keep_order(voxel_values)) if voxel_values else None,
        "atlas_index": "; ".join(unique_keep_order(index_values)) if index_values else None,
        "score": min(scores) if scores else None,
        "needs_review": needs_review,
        "expanded_match_count": expanded_match_count,
        "wildcard_expanded_labels": (
            "; ".join(unique_keep_order(wildcard_expanded_values))
            if wildcard_expanded_values
            else None
        ),
        "query_terms": "; ".join(terms) if terms else str(original_region),
    }


# ============================================================
# LOOKUPS
# ============================================================

def lookup_in_atlas(family, source, img, data, index_to_label, labels, x, y, z):
    if img is None or data is None:
        return None

    idx, voxel = voxel_value_at_mni(img, data, x, y, z)

    if idx is None:
        return None

    if index_to_label is not None:
        lab = index_to_label.get(int(idx))
    else:
        lab = label_from_index(labels, idx)

    if not lab:
        return None

    # Reject broad Harvard-Oxford labels so coordinate lookup can
    # continue to the next atlas rather than returning a generic match.
    if (
        family == "Harvard-Oxford subcortical"
        and is_excluded_ho_sub_label(lab)
    ):
        if verbose_row_output:
            print(
                "Rejected excluded HO subcortical coordinate label:",
                lab,
            )
        return None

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


def coordinate_lookup(region, x, y, z):
    preferred = choose_atlas_family(region)

    if verbose_row_output:
        print("\n--- COORDINATE LOOKUP ---")
        print(f"Region: {region}")
        print(f"Preferred atlas from text: {preferred}")
        print(f"MNI coordinate: ({x}, {y}, {z})")

    lookups = []

    if preferred == "JHU":
        lookups.append(
            ("JHU", "JHU white matter", jhu_img, jhu_data, jhu_index_to_label, None)
        )

    else:
        lookups.append(
            ("BrainNetome", "BrainNetome", brainnetome_img, brainnetome_data, brainnetome_index_to_label, None)
        )
        lookups.append(
            ("Harvard-Oxford subcortical", "HO subcortical", ho_sub_img, ho_sub_data, None, ho_sub_labels)
        )

        if HAVE_SUIT:
            lookups.append(
                ("SUIT", "SUIT", suit_img, suit_data, suit_index_to_label, None)
            )

        if preferred == "SUIT" and HAVE_SUIT:
            lookups = [
                ("SUIT", "SUIT", suit_img, suit_data, suit_index_to_label, None),
                ("BrainNetome", "BrainNetome", brainnetome_img, brainnetome_data, brainnetome_index_to_label, None),
                ("Harvard-Oxford subcortical", "HO subcortical", ho_sub_img, ho_sub_data, None, ho_sub_labels),
            ]

    for family, source, img, data, index_to_label, labels in lookups:
        if verbose_row_output:
            print(f"Trying atlas: {family}")

        result = lookup_in_atlas(
            family=family,
            source=source,
            img=img,
            data=data,
            index_to_label=index_to_label,
            labels=labels,
            x=x,
            y=y,
            z=z
        )

        if result is not None:
            if verbose_row_output:
                print(
                    f"Coordinate matched {family}: "
                    f"{result['mapped_label']} | index={result['atlas_index']}"
                )
            return result

    if verbose_row_output:
        print("Coordinate lookup failed in allowed atlases.")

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


def text_lookup_single(region):
    preferred = choose_atlas_family(region)

    if verbose_row_output:
        print("\n--- TEXT LOOKUP ---")
        print(f"Region: {region}")
        print(f"Preferred atlas from text: {preferred}")

    lat = detect_laterality(region)
    q = normalize_name(region)

    candidate_df = atlas_df[atlas_df["family"] == preferred].copy()

    if candidate_df.empty:
        if verbose_row_output:
            print(f"No candidate labels found for preferred atlas: {preferred}")

        return {
            "mapped_label": region if preferred == "JHU" else None,
            "atlas": preferred,
            "atlas_source": "JHU white matter" if preferred == "JHU" else None,
            "method": "text_failed" if preferred != "JHU" else "text_jhu_white_matter_unmatched",
            "score": None,
            "atlas_index": None,
            "needs_review": True,
        }

    candidate_df = candidate_df.reset_index(drop=True)

    if lat in ["left", "right"]:
        laterality_filtered = candidate_df[
            candidate_df["lat"].isin([lat, "bilateral_or_midline"])
        ].copy()

        if not laterality_filtered.empty:
            candidate_df = laterality_filtered.reset_index(drop=True)

    best = process.extractOne(
        q,
        candidate_df["norm"].tolist(),
        scorer=fuzz.token_sort_ratio
    )

    if best is None:
        return {
            "mapped_label": region if preferred == "JHU" else None,
            "atlas": preferred,
            "atlas_source": "JHU white matter" if preferred == "JHU" else None,
            "method": "text_failed",
            "score": None,
            "atlas_index": None,
            "needs_review": True,
        }

    _, score, pos = best
    row = candidate_df.iloc[pos]

    if verbose_row_output:
        print(f"Text query normalized: {q}")
        print(f"Best match: {row['label']}")
        print(f"Atlas: {row['family']} | Source: {row['source']} | Index: {row['atlas_index']}")
        print(f"Similarity score: {score}")

    return {
        "mapped_label": row["label"],
        "atlas": row["family"],
        "atlas_source": row["source"],
        "method": "text",
        "score": score,
        "atlas_index": row["atlas_index"],
        "needs_review": score < similarity_threshold,
    }


def text_lookup(region):
    """
    Text lookup that accepts:
      1. a single anatomical label,
      2. multiple labels in one cell separated by newline, semicolon, pipe, or ' + ',
      3. BrainNetome-style wildcard codes such as ITG_L(R)_7_* or Hipp_R_2_*.

    Wildcards are expanded directly and are NOT fuzzily matched.
    """

    terms = split_region_terms(region)

    if not terms:
        return {
            "mapped_label": None,
            "atlas": None,
            "atlas_source": None,
            "method": "text_failed",
            "voxel_index": None,
            "atlas_index": None,
            "score": None,
            "needs_review": True,
            "expanded_match_count": 0,
            "query_terms": None,
        }

    mappings = []

    for term in terms:
        if is_wildcard_region(term):
            m = wildcard_lookup(term)
        else:
            m = text_lookup_single(term)
            m["query_term"] = term
            m["query_terms"] = term
            m["expanded_match_count"] = 1 if m.get("mapped_label") is not None else 0

        mappings.append(m)

    return combine_mappings(mappings, original_region=region)


# ============================================================
# MAIN LOOP
# ============================================================

results = []

for i, r in df.iterrows():
    region = r.get(region_col)

    if pd.isna(region):
        continue

    region = str(region).strip()
    region_terms = split_region_terms(region)

    has_xyz = is_valid_coord(r)
    has_wildcard_term = any(
        is_wildcard_region(term)
        for term in region_terms
    )

    # A wildcard describes a group of BrainNetome parcels, so a single
    # coordinate must not collapse it to one concrete parcel.
    use_coordinate_mapping = has_xyz and not has_wildcard_term

    coord_space = get_coord_space(r)
    converted_from_talairach = False
    coords_are_mni = False
    coordinate_lookup_failed = False

    raw_x = r.get(x_col)
    raw_y = r.get(y_col)
    raw_z = r.get(z_col)

    preferred_atlas = choose_atlas_family(region)

    if verbose_row_output:
        print("\n============================================================")
        print(f"ROW INDEX: {i}")
        print(f"Study ID: {r.get(study_col)}")
        print(f"Original region: {region}")
        print(f"Preferred atlas by text: {preferred_atlas}")
        print(f"Has coordinates: {has_xyz}")
        print(f"Contains wildcard term: {has_wildcard_term}")
        print(f"Use coordinate mapping: {use_coordinate_mapping}")
        if has_xyz and has_wildcard_term:
            print(
                "Coordinate mapping disabled because the wildcard must "
                "remain grouped."
            )
        print(f"Plane: {r.get(plane_col)} -> {coord_space}")
        print(f"{mechanistic_col}: {r.get(mechanistic_col)}")
        print(f"{mood_col}: {r.get(mood_col)}")
        print(f"{function_col}: {r.get(function_col)}")

    # ------------------------------------------------------------
    # IMPORTANT:
    # Use coordinate lookup only for non-wildcard rows.
    #
    # Wildcards such as Amyg_L_2_* describe several BrainNetome parcels.
    # They therefore bypass coordinate mapping even when x/y/z values are
    # present, preventing the wildcard from collapsing to Amyg_L_2_1.
    #
    # For ordinary non-wildcard rows with coordinates, coordinate lookup
    # remains the first-choice method.
    # ------------------------------------------------------------
    if use_coordinate_mapping:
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

                if (
                    mapping.get("method") == "coordinate_failed"
                    or mapping.get("mapped_label") is None
                ):
                    coordinate_lookup_failed = True

                    primary_region = region_terms[0] if region_terms else region

                    mapping = text_lookup_single(primary_region)
                    mapping["method"] = "text_fallback_after_coordinate_failed"
                    mapping["coordinate_lookup_failed"] = True
                    mapping["query_term"] = primary_region
                    mapping["query_terms"] = primary_region
                    mapping["expanded_match_count"] = (
                        1 if mapping.get("mapped_label") is not None else 0
                    )
                else:
                    mapping["coordinate_lookup_failed"] = False
                    mapping["query_term"] = region
                    mapping["query_terms"] = region
                    mapping["expanded_match_count"] = 1

            else:
                coordinate_lookup_failed = True

                primary_region = region_terms[0] if region_terms else region

                mapping = text_lookup_single(primary_region)
                mapping["method"] = "text_fallback_after_invalid_mni"
                mapping["coordinate_lookup_failed"] = True
                mapping["query_term"] = primary_region
                mapping["query_terms"] = primary_region
                mapping["expanded_match_count"] = (
                    1 if mapping.get("mapped_label") is not None else 0
                )

        else:
            coordinate_lookup_failed = True

            primary_region = region_terms[0] if region_terms else region

            mapping = text_lookup_single(primary_region)
            mapping["method"] = "text_fallback_after_unknown_plane"
            mapping["coordinate_lookup_failed"] = True
            mapping["query_term"] = primary_region
            mapping["query_terms"] = primary_region
            mapping["expanded_match_count"] = (
                1 if mapping.get("mapped_label") is not None else 0
            )

    # ------------------------------------------------------------
    # No usable coordinate mapping:
    # This includes rows without coordinates and all wildcard rows.
    # ------------------------------------------------------------
    else:
        x, y, z = None, None, None

        mapping = text_lookup(region)
        mapping["coordinate_lookup_failed"] = False
        mapping["coordinates_ignored_for_wildcard"] = bool(
            has_xyz and has_wildcard_term
        )

    mapping_used = mapping.get("method")

    results.append({
        "row_index": i,
        "Study ID": r.get(study_col),
        "Sample Size": r.get(sample_size_col),
        "patient_n": r.get("patient_n"),

        "Mechanistic?": r.get(mechanistic_col),
        "mood": r.get(mood_col),
        "function": r.get(function_col),
        "increase": r.get(increase_col),
        "decrease": r.get(decrease_col),

        "original_region": region,
        "query_terms": mapping.get("query_terms", mapping.get("query_term", region)),
        "expanded_match_count": mapping.get("expanded_match_count"),
        "wildcard_expanded_labels": mapping.get(
            "wildcard_expanded_labels"
        ),
        "contains_wildcard": has_wildcard_term,
        "coordinates_ignored_for_wildcard": mapping.get(
            "coordinates_ignored_for_wildcard",
            False,
        ),

        "plane_raw": r.get(plane_col),
        "coord_space_interpreted": coord_space,
        "converted_from_talairach": converted_from_talairach,

        "mapping_used": mapping_used,
        "used_coordinate_mapping": mapping_used == "coordinate",
        "used_text_mapping": mapping_used in [
            "text",
            "text_bilateral",
            "text_fallback_after_coordinate_failed",
            "text_fallback_after_invalid_mni",
            "text_fallback_after_unknown_plane",
            "text_failed",
            "text_jhu_white_matter_unmatched",
        ],
        "used_wildcard_mapping": (
            "wildcard" in str(mapping_used)
        ),
        "used_multi_mapping": str(mapping_used).startswith("multi_"),

        "has_xyz": has_xyz,
        "coords_are_mni_after_conversion": coords_are_mni,
        "coordinate_lookup_failed": mapping.get(
            "coordinate_lookup_failed",
            coordinate_lookup_failed
        ),

        "mni_x": x if has_xyz and coords_are_mni else None,
        "mni_y": y if has_xyz and coords_are_mni else None,
        "mni_z": z if has_xyz and coords_are_mni else None,

        "raw_x": raw_x,
        "raw_y": raw_y,
        "raw_z": raw_z,

        "mapped_label": mapping.get("mapped_label"),
        "atlas": mapping.get("atlas"),
        "atlas_source": mapping.get("atlas_source"),
        "atlas_index": mapping.get("atlas_index"),
        "voxel_index": mapping.get("voxel_index"),
        "similarity_score": mapping.get("score"),
        "needs_review": mapping.get("needs_review"),
    })


final_df = pd.DataFrame(results)


# ============================================================
# SORT AND SAVE
# ============================================================

order = [
    "coordinate",

    "wildcard_preserved",
    "multi_wildcard_preserved",
    "multi_wildcard_preserved+text",
    "multi_text+wildcard_preserved",
    "multi_text",
    "multi_text+text",
    "multi_text_jhu_white_matter_unmatched+text",
    "multi_text+text_jhu_white_matter_unmatched",

    "text",
    "text_jhu_white_matter_unmatched",

    "text_fallback_after_coordinate_failed",
    "text_fallback_after_invalid_mni",
    "text_fallback_after_unknown_plane",

    "wildcard_preserved_unverified",
    "multi_wildcard_preserved_unverified",
    "multi_wildcard_preserved_unverified+text",
    "multi_text+wildcard_preserved_unverified",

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


print("\n=== FINAL MAPPING TABLE ===")
print(final_df)

final_df.to_excel(output_file, index=False)

print(f"\nSaved results to: {output_file}")