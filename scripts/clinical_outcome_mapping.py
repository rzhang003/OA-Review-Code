#!/usr/bin/env python3

from __future__ import annotations

import os
import re
import difflib
import xml.etree.ElementTree as ET
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd


# ============================================================
# USER SETTINGS
# ============================================================

INPUT_TABLE = "Data_Extraction_Sheet.xlsx"

OUTPUT_DIR = "HO_patient_weight_maps"


# ============================================================
# EXCEL SHEETS
# ============================================================
#
# Choose which Excel sheets should be included.
#
# ALL SHEETS:
#
# SHEETS = "all"
#
# ONE SHEET:
#
# SHEETS = ["Pain"]
#
# MULTIPLE SHEETS:
#
# SHEETS = [
#     "Pain",
#     "Function",
#     "Mood",
# ]
#
# You can also specify sheet indexes:
#
# SHEETS = [0, 1, 2]
#
# Rows from all selected sheets are combined BEFORE filtering.
#

SHEETS = "Clinical Outcome"


# ============================================================
# FILTERS
# ============================================================
#
# None = do not filter on that variable.
#
# Structural / Functional / Surgical:
#     None
#     0
#     1
#
# Clinical Outcome:
#     None
#     "pain"
#     "function"
#     "mood"
#     ["pain", "function"]
#
# Increase/Decrease:
#     None
#     "Increase"
#     "Decrease"
#     ["Increase", "Decrease"]
#

FILTER_STRUCTURAL = None
FILTER_FUNCTIONAL = None
FILTER_SURGICAL = 1

FILTER_CLINICAL_OUTCOME = ["mood"]

FILTER_DIRECTION = None


# ============================================================
# HARVARD-OXFORD SETTINGS
# ============================================================
#
# Default:
#
# HarvardOxford-cort-maxprob-thr25-2mm.nii.gz
# HarvardOxford-sub-maxprob-thr25-2mm.nii.gz
#

HO_THRESHOLD = 25
HO_RES_MM = 2


# ============================================================
# LATERALITY SETTINGS
# ============================================================
#
# Used only when input contains terms such as:
#
# Ipsilateral Insula
# Contralateral S1
#
# If your studies define ipsilateral/contralateral differently,
# change these.
#

IPSILATERAL_TO = "right"
CONTRALATERAL_TO = "left"


# ============================================================
# FUZZY MATCHING
# ============================================================

ENABLE_FUZZY_MATCHING = True

FUZZY_CUTOFF = 0.86


# ============================================================
# REGION ALIASES
# ============================================================
#
# Left/right/bilateral terms are removed BEFORE region lookup.
#
# Therefore:
#
#     Left Insula
#
# becomes:
#
#     region = "insula"
#     laterality = "left"
#
#
# Format:
#
# "input name":
#     ("cortical", ["HO label"])
#
# or
#
# "input name":
#     ("subcortical", ["HO label"])
#

REGION_ALIASES = {

    # ========================================================
    # INSULA
    # ========================================================

    "insula":
        ("cortical", [
            "Insular Cortex"
        ]),

    "insular cortex":
        ("cortical", [
            "Insular Cortex"
        ]),

    "anterior insula":
        ("cortical", [
            "Insular Cortex"
        ]),

    "anterior insular cortex":
        ("cortical", [
            "Insular Cortex"
        ]),

    "mid insula":
        ("cortical", [
            "Insular Cortex"
        ]),

    "mid insular cortex":
        ("cortical", [
            "Insular Cortex"
        ]),


    # ========================================================
    # SENSORIMOTOR
    # ========================================================

    "precentral gyrus":
        ("cortical", [
            "Precentral Gyrus"
        ]),

    "primary motor cortex":
        ("cortical", [
            "Precentral Gyrus"
        ]),

    "motor cortex":
        ("cortical", [
            "Precentral Gyrus"
        ]),

    "postcentral gyrus":
        ("cortical", [
            "Postcentral Gyrus"
        ]),

    "primary somatosensory cortex":
        ("cortical", [
            "Postcentral Gyrus"
        ]),

    "primary somatosensory cortex s1":
        ("cortical", [
            "Postcentral Gyrus"
        ]),

    "somatosensory cortex":
        ("cortical", [
            "Postcentral Gyrus"
        ]),

    "s1":
        ("cortical", [
            "Postcentral Gyrus"
        ]),

    "sensorimotor cortex":
        ("cortical", [
            "Precentral Gyrus",
            "Postcentral Gyrus",
        ]),

    "supplementary motor area":
        ("cortical", [
            "Juxtapositional Lobule Cortex "
            "(formerly Supplementary Motor Cortex)"
        ]),

    "supplementary motor cortex":
        ("cortical", [
            "Juxtapositional Lobule Cortex "
            "(formerly Supplementary Motor Cortex)"
        ]),


    # ========================================================
    # FRONTAL
    # ========================================================

    "superior frontal gyrus":
        ("cortical", [
            "Superior Frontal Gyrus"
        ]),

    "superior frontal cortex":
        ("cortical", [
            "Superior Frontal Gyrus"
        ]),

    "dorsolateral superior frontal gyrus":
        ("cortical", [
            "Superior Frontal Gyrus"
        ]),

    "middle frontal gyrus":
        ("cortical", [
            "Middle Frontal Gyrus"
        ]),

    "rostral middle frontal cortex":
        ("cortical", [
            "Middle Frontal Gyrus"
        ]),

    "dorsolateral prefrontal cortex":
        ("cortical", [
            "Middle Frontal Gyrus"
        ]),

    "dlpfc":
        ("cortical", [
            "Middle Frontal Gyrus"
        ]),

    "medial prefrontal cortex":
        ("cortical", [
            "Frontal Medial Cortex"
        ]),

    "medial frontal cortex":
        ("cortical", [
            "Frontal Medial Cortex"
        ]),

    "medial frontal gyrus":
        ("cortical", [
            "Frontal Medial Cortex"
        ]),

    "frontal pole":
        ("cortical", [
            "Frontal Pole"
        ]),

    "orbitofrontal cortex":
        ("cortical", [
            "Frontal Orbital Cortex"
        ]),

    "orbitofrontal gyrus":
        ("cortical", [
            "Frontal Orbital Cortex"
        ]),

    "superior orbitofrontal gyrus":
        ("cortical", [
            "Frontal Orbital Cortex"
        ]),

    "frontal orbital cortex":
        ("cortical", [
            "Frontal Orbital Cortex"
        ]),

    "pars orbitalis":
        ("cortical", [
            "Frontal Orbital Cortex"
        ]),

    "inferior frontal gyrus":
        ("cortical", [
            "Inferior Frontal Gyrus, pars triangularis",
            "Inferior Frontal Gyrus, pars opercularis",
        ]),


    # ========================================================
    # CINGULATE
    # ========================================================

    "anterior cingulate cortex":
        ("cortical", [
            "Cingulate Gyrus, anterior division"
        ]),

    "anterior cingulate gyrus":
        ("cortical", [
            "Cingulate Gyrus, anterior division"
        ]),

    "anterior mid cingulate cortex":
        ("cortical", [
            "Cingulate Gyrus, anterior division"
        ]),

    "anterior mid-cingulate cortex":
        ("cortical", [
            "Cingulate Gyrus, anterior division"
        ]),

    "mid cingulate cortex":
        ("cortical", [
            "Cingulate Gyrus, anterior division"
        ]),

    "caudal anterior cingulate cortex":
        ("cortical", [
            "Cingulate Gyrus, anterior division"
        ]),

    "posterior cingulate cortex":
        ("cortical", [
            "Cingulate Gyrus, posterior division"
        ]),

    "posterior cingulate gyrus":
        ("cortical", [
            "Cingulate Gyrus, posterior division"
        ]),

    "subgenual anterior cingulate cortex":
        ("cortical", [
            "Subcallosal Cortex"
        ]),

    "subgenual acc":
        ("cortical", [
            "Subcallosal Cortex"
        ]),

    "subcallosal area":
        ("cortical", [
            "Subcallosal Cortex"
        ]),

    "subcallosal cortex":
        ("cortical", [
            "Subcallosal Cortex"
        ]),


    # ========================================================
    # OPERCULUM
    # ========================================================

    "central operculum":
        ("cortical", [
            "Central Opercular Cortex"
        ]),

    "central opercular cortex":
        ("cortical", [
            "Central Opercular Cortex"
        ]),

    "frontal operculum":
        ("cortical", [
            "Frontal Operculum Cortex"
        ]),

    "frontal operculum cortex":
        ("cortical", [
            "Frontal Operculum Cortex"
        ]),

    "parietal operculum":
        ("cortical", [
            "Parietal Operculum Cortex"
        ]),

    "parietal operculum cortex":
        ("cortical", [
            "Parietal Operculum Cortex"
        ]),


    # ========================================================
    # PARIETAL
    # ========================================================

    "angular gyrus":
        ("cortical", [
            "Angular Gyrus"
        ]),

    "supramarginal gyrus":
        ("cortical", [
            "Supramarginal Gyrus, anterior division",
            "Supramarginal Gyrus, posterior division",
        ]),

    "superior parietal cortex":
        ("cortical", [
            "Superior Parietal Lobule"
        ]),

    "superior parietal lobule":
        ("cortical", [
            "Superior Parietal Lobule"
        ]),

    "inferior parietal gyrus":
        ("cortical", [
            "Angular Gyrus",
            "Supramarginal Gyrus, anterior division",
            "Supramarginal Gyrus, posterior division",
        ]),

    "inferior parietal cortex":
        ("cortical", [
            "Angular Gyrus",
            "Supramarginal Gyrus, anterior division",
            "Supramarginal Gyrus, posterior division",
        ]),

    "inferior parietal lobule":
        ("cortical", [
            "Angular Gyrus",
            "Supramarginal Gyrus, anterior division",
            "Supramarginal Gyrus, posterior division",
        ]),

    "precuneus":
        ("cortical", [
            "Precuneous Cortex"
        ]),

    "precuneus cortex":
        ("cortical", [
            "Precuneous Cortex"
        ]),


    # ========================================================
    # TEMPORAL
    # ========================================================

    "superior temporal cortex":
        ("cortical", [
            "Superior Temporal Gyrus, anterior division",
            "Superior Temporal Gyrus, posterior division",
        ]),

    "superior temporal gyrus":
        ("cortical", [
            "Superior Temporal Gyrus, anterior division",
            "Superior Temporal Gyrus, posterior division",
        ]),

    "middle temporal cortex":
        ("cortical", [
            "Middle Temporal Gyrus, anterior division",
            "Middle Temporal Gyrus, posterior division",
            "Middle Temporal Gyrus, temporooccipital part",
        ]),

    "middle temporal gyrus":
        ("cortical", [
            "Middle Temporal Gyrus, anterior division",
            "Middle Temporal Gyrus, posterior division",
            "Middle Temporal Gyrus, temporooccipital part",
        ]),

    "inferior temporal cortex":
        ("cortical", [
            "Inferior Temporal Gyrus, anterior division",
            "Inferior Temporal Gyrus, posterior division",
            "Inferior Temporal Gyrus, temporooccipital part",
        ]),

    "inferior temporal gyrus":
        ("cortical", [
            "Inferior Temporal Gyrus, anterior division",
            "Inferior Temporal Gyrus, posterior division",
            "Inferior Temporal Gyrus, temporooccipital part",
        ]),

    "temporal occipital fusiform cortex":
        ("cortical", [
            "Temporal Occipital Fusiform Cortex"
        ]),

    "fusiform gyrus":
        ("cortical", [
            "Temporal Fusiform Cortex, anterior division",
            "Temporal Fusiform Cortex, posterior division",
            "Temporal Occipital Fusiform Cortex",
            "Occipital Fusiform Gyrus",
        ]),

    "temporal fusiform cortex":
        ("cortical", [
            "Temporal Fusiform Cortex, anterior division",
            "Temporal Fusiform Cortex, posterior division",
        ]),

    "lingual gyrus":
        ("cortical", [
            "Lingual Gyrus"
        ]),

    "parahippocampal gyrus":
        ("cortical", [
            "Parahippocampal Gyrus, anterior division",
            "Parahippocampal Gyrus, posterior division",
        ]),


    # ========================================================
    # OCCIPITAL
    # ========================================================

    "lateral occipital cortex":
        ("cortical", [
            "Lateral Occipital Cortex, superior division",
            "Lateral Occipital Cortex, inferior division",
        ]),

    "occipital cortex":
        ("cortical", [
            "Lateral Occipital Cortex, superior division",
            "Lateral Occipital Cortex, inferior division",
            "Occipital Pole",
        ]),

    "occipital pole":
        ("cortical", [
            "Occipital Pole"
        ]),

    "cuneus":
        ("cortical", [
            "Cuneal Cortex"
        ]),

    "cuneal cortex":
        ("cortical", [
            "Cuneal Cortex"
        ]),


    # ========================================================
    # SUBCORTICAL
    # ========================================================

    "thalamus":
        ("subcortical", [
            "Thalamus"
        ]),

    "posterior thalamus":
        ("subcortical", [
            "Thalamus"
        ]),

    "dorsomedial thalamus":
        ("subcortical", [
            "Thalamus"
        ]),

    "caudate":
        ("subcortical", [
            "Caudate"
        ]),

    "caudate nucleus":
        ("subcortical", [
            "Caudate"
        ]),

    "putamen":
        ("subcortical", [
            "Putamen"
        ]),

    "pallidum":
        ("subcortical", [
            "Pallidum"
        ]),

    "globus pallidus":
        ("subcortical", [
            "Pallidum"
        ]),

    "hippocampus":
        ("subcortical", [
            "Hippocampus"
        ]),

    "anterior hippocampus":
        ("subcortical", [
            "Hippocampus"
        ]),

    "hippocampal tail":
        ("subcortical", [
            "Hippocampus"
        ]),

    "amygdala":
        ("subcortical", [
            "Amygdala"
        ]),

    "nucleus accumbens":
        ("subcortical", [
            "Accumbens"
        ]),

    "accumbens":
        ("subcortical", [
            "Accumbens"
        ]),

    "brainstem":
        ("subcortical", [
            "Brain-Stem"
        ]),

    "brain stem":
        ("subcortical", [
            "Brain-Stem"
        ]),

    # Optional:
    # HO does not contain a specific PAG parcel.
    # Uncomment this if you WANT PAG represented as whole brainstem.
    #
    # "periaqueductal gray":
    #     ("subcortical", [
    #         "Brain-Stem"
    #     ]),
    #
    # "pag":
    #     ("subcortical", [
    #         "Brain-Stem"
    #     ]),
}


# ============================================================
# REQUIRED INPUT COLUMNS
# ============================================================

REQUIRED_COLUMNS = [
    "Study ID",
    "Region",
    "Clinical Outcome",
    "Increase/Decrease",
    "Structural",
    "Functional",
    "Surgical",
    "patients",
]


# ============================================================
# NORMALIZE TEXT
# ============================================================

def normalize_text(x):

    if pd.isna(x):
        return ""

    s = str(x).strip().lower()

    s = s.replace("–", "-")
    s = s.replace("—", "-")
    s = s.replace("_", " ")
    s = s.replace("/", " ")

    # Remove bracketed abbreviations.
    #
    # e.g.
    # Primary Somatosensory Cortex (S1)
    # ->
    # Primary Somatosensory Cortex

    s = re.sub(
        r"\([^)]*\)",
        " ",
        s
    )

    s = re.sub(
        r"[^a-z0-9\- ]+",
        " ",
        s
    )

    s = re.sub(
        r"\s+",
        " ",
        s
    )

    return s.strip()


# ============================================================
# READ INPUT TABLE / EXCEL SHEETS
# ============================================================

def read_table(path, sheets="all"):

    path = Path(path)

    suffix = path.suffix.lower()


    # ========================================================
    # EXCEL
    # ========================================================

    if suffix in {".xlsx", ".xls"}:

        excel_file = pd.ExcelFile(path)

        available_sheets = excel_file.sheet_names

        print("\nAvailable Excel sheets:")

        for name in available_sheets:
            print(f"  - {name}")


        # ----------------------------------------------------
        # Determine selected sheets
        # ----------------------------------------------------

        if (
            isinstance(sheets, str)
            and sheets.strip().lower() == "all"
        ):

            selected_sheets = available_sheets

        else:

            if not isinstance(
                sheets,
                (list, tuple, set)
            ):
                sheets = [sheets]

            selected_sheets = []

            for sheet in sheets:

                # Sheet index
                if isinstance(sheet, int):

                    if (
                        sheet < 0
                        or sheet >= len(available_sheets)
                    ):

                        raise IndexError(
                            f"Excel sheet index {sheet} "
                            f"is out of range."
                        )

                    selected_sheets.append(
                        available_sheets[sheet]
                    )

                # Sheet name
                else:

                    sheet = str(sheet)

                    if sheet not in available_sheets:

                        raise ValueError(
                            f"\nSheet '{sheet}' was not found.\n\n"
                            f"Available sheets:\n"
                            +
                            "\n".join(
                                available_sheets
                            )
                        )

                    selected_sheets.append(
                        sheet
                    )


        # Remove duplicates while preserving order
        selected_sheets = list(
            dict.fromkeys(
                selected_sheets
            )
        )


        print("\nSelected sheets:")

        for name in selected_sheets:
            print(f"  - {name}")


        # ----------------------------------------------------
        # Load sheets
        # ----------------------------------------------------

        combined = []

        skipped_sheets = []

        for sheet_name in selected_sheets:

            sheet_df = pd.read_excel(
                excel_file,
                sheet_name=sheet_name
            )

            # Remove completely empty rows
            sheet_df = sheet_df.dropna(
                how="all"
            )

            if sheet_df.empty:

                print(
                    f"\nSkipping empty sheet: "
                    f"{sheet_name}"
                )

                skipped_sheets.append(
                    (
                        sheet_name,
                        "empty"
                    )
                )

                continue


            # Strip spaces from column names
            sheet_df.columns = [
                str(c).strip()
                for c in sheet_df.columns
            ]


            missing = [

                col

                for col in REQUIRED_COLUMNS

                if col not in sheet_df.columns
            ]


            # If using SHEETS="all", skip irrelevant sheets
            # rather than crashing.
            if missing:

                print(
                    f"\nSkipping sheet "
                    f"'{sheet_name}' because it is "
                    f"missing required columns:"
                )

                for col in missing:
                    print(f"    {col}")

                skipped_sheets.append(
                    (
                        sheet_name,
                        "missing columns"
                    )
                )

                continue


            sheet_df = sheet_df.copy()

            sheet_df["Source Sheet"] = (
                sheet_name
            )

            combined.append(
                sheet_df
            )


        if not combined:

            raise ValueError(
                "\nNo usable Excel sheets were found.\n"
                "Each selected sheet must contain:\n\n"
                +
                "\n".join(
                    REQUIRED_COLUMNS
                )
            )


        df = pd.concat(
            combined,
            ignore_index=True
        )


        print(
            f"\nTotal rows loaded "
            f"across sheets: {len(df)}"
        )

        return df


    # ========================================================
    # CSV
    # ========================================================

    elif suffix == ".csv":

        df = pd.read_csv(path)

        df.columns = [
            str(c).strip()
            for c in df.columns
        ]

        df["Source Sheet"] = ""

        return df


    # ========================================================
    # TSV / TXT
    # ========================================================

    elif suffix in {".tsv", ".txt"}:

        df = pd.read_csv(
            path,
            sep="\t"
        )

        df.columns = [
            str(c).strip()
            for c in df.columns
        ]

        df["Source Sheet"] = ""

        return df


    else:

        raise ValueError(
            f"Unsupported input format: {path}"
        )


# ============================================================
# PARSE BINARY VALUES
# ============================================================

def parse_binary_value(x):

    if pd.isna(x):
        return np.nan

    if isinstance(
        x,
        (
            int,
            np.integer,
            float,
            np.floating,
        )
    ):

        return int(
            float(x)
        )


    s = str(x).strip().lower()


    if s in {
        "1",
        "yes",
        "y",
        "true",
        "t",
    }:

        return 1


    if s in {
        "0",
        "no",
        "n",
        "false",
        "f",
    }:

        return 0


    raise ValueError(
        f"Could not interpret binary "
        f"value: {x}"
    )


# ============================================================
# FILTER UTILITIES
# ============================================================

def as_set_or_none(value):

    if value is None:
        return None

    if isinstance(
        value,
        (
            list,
            tuple,
            set,
        )
    ):

        values = value

    else:

        values = [value]


    return {

        str(v)
        .strip()
        .lower()

        for v in values
    }


# ============================================================
# APPLY FILTERS
# ============================================================

def apply_filters(df):

    df = df.copy()


    # ========================================================
    # STRUCTURAL / FUNCTIONAL / SURGICAL
    # ========================================================

    for column, wanted in [

        (
            "Structural",
            FILTER_STRUCTURAL
        ),

        (
            "Functional",
            FILTER_FUNCTIONAL
        ),

        (
            "Surgical",
            FILTER_SURGICAL
        ),

    ]:

        df[column] = df[column].map(
            parse_binary_value
        )


        if wanted is not None:

            df = df[
                df[column]
                ==
                int(wanted)
            ]


    # ========================================================
    # CLINICAL OUTCOME
    # ========================================================

    outcomes = as_set_or_none(
        FILTER_CLINICAL_OUTCOME
    )


    if outcomes is not None:

        df = df[

            df["Clinical Outcome"]

            .astype(str)

            .str.strip()

            .str.lower()

            .isin(outcomes)

        ]


    # ========================================================
    # INCREASE / DECREASE
    # ========================================================

    directions = as_set_or_none(
        FILTER_DIRECTION
    )


    if directions is not None:

        df = df[

            df["Increase/Decrease"]

            .astype(str)

            .str.strip()

            .str.lower()

            .isin(directions)

        ]


    return df.copy()


# ============================================================
# LATERALITY
# ============================================================

def extract_laterality(region):

    s = normalize_text(
        region
    )


    # Default:
    # if no side is specified,
    # map the region bilaterally.

    laterality = "bilateral"


    if re.search(
        r"\bbilateral\b",
        s
    ):

        laterality = "bilateral"


    elif re.search(
        r"\b(left|lt)\b",
        s
    ):

        laterality = "left"


    elif re.search(
        r"\b(right|rt)\b",
        s
    ):

        laterality = "right"


    elif re.search(
        r"\bipsilateral\b",
        s
    ):

        laterality = (
            IPSILATERAL_TO
        )


    elif re.search(
        r"\bcontralateral\b",
        s
    ):

        laterality = (
            CONTRALATERAL_TO
        )


    # Remove laterality words before matching.

    s = re.sub(

        r"\b("
        r"bilateral|"
        r"left|"
        r"right|"
        r"lt|"
        r"rt|"
        r"ipsilateral|"
        r"contralateral|"
        r"ipsi|"
        r"contra"
        r")\b",

        " ",

        s
    )


    s = re.sub(
        r"\s+",
        " ",
        s
    )


    return (
        laterality,
        s.strip(" -")
    )


# ============================================================
# LOAD HARVARD-OXFORD XML LABELS
# ============================================================

def load_atlas_xml(
    xml_path
):

    root = ET.parse(
        xml_path
    ).getroot()


    labels = {}


    for label in root.findall(
        ".//label"
    ):

        # FSL XML index starts at 0.
        # Max-probability NIfTI labels start at 1.

        index = (
            int(
                label.attrib["index"]
            )
            + 1
        )


        name = (
            label.text
            or ""
        ).strip()


        labels[name] = index


    return labels


# ============================================================
# FIND EXACT OR FUZZY ATLAS LABEL
# ============================================================

def find_exact_or_fuzzy_label(
    requested,
    labels
):

    # ========================================================
    # EXACT
    # ========================================================

    if requested in labels:

        return (
            requested,
            "exact"
        )


    # ========================================================
    # NORMALIZED EXACT
    # ========================================================

    normalized_lookup = {

        normalize_text(name):
            name

        for name
        in labels
    }


    requested_norm = (
        normalize_text(
            requested
        )
    )


    if requested_norm in normalized_lookup:

        return (

            normalized_lookup[
                requested_norm
            ],

            "normalized_exact"
        )


    # ========================================================
    # FUZZY
    # ========================================================

    if not ENABLE_FUZZY_MATCHING:

        return (
            None,
            None
        )


    matches = (
        difflib
        .get_close_matches(
            requested_norm,
            list(
                normalized_lookup.keys()
            ),
            n=1,
            cutoff=FUZZY_CUTOFF
        )
    )


    if not matches:

        return (
            None,
            None
        )


    matched_name = (
        normalized_lookup[
            matches[0]
        ]
    )


    return (
        matched_name,
        "fuzzy"
    )


# ============================================================
# RESOLVE INPUT REGION TO HO LABELS
# ============================================================

def resolve_region(
    region,
    cortical_labels,
    subcortical_labels
):

    laterality, base_region = (
        extract_laterality(
            region
        )
    )


    key = normalize_text(
        base_region
    )


    # ========================================================
    # MANUAL ALIAS
    # ========================================================

    if key in REGION_ALIASES:

        (
            atlas_type,
            requested_labels

        ) = REGION_ALIASES[
            key
        ]


        initial_match_type = (
            "manual"
        )


    # ========================================================
    # DIRECT ATLAS MATCHING
    # ========================================================

    else:

        (
            cortical_match,
            cortical_match_type

        ) = find_exact_or_fuzzy_label(

            base_region,

            cortical_labels
        )


        (
            subcortical_match,
            subcortical_match_type

        ) = find_exact_or_fuzzy_label(

            base_region,

            subcortical_labels
        )


        # Cortical only
        if (
            cortical_match is not None
            and
            subcortical_match is None
        ):

            atlas_type = (
                "cortical"
            )

            requested_labels = [
                cortical_match
            ]

            initial_match_type = (
                cortical_match_type
            )


        # Subcortical only
        elif (
            subcortical_match is not None
            and
            cortical_match is None
        ):

            atlas_type = (
                "subcortical"
            )

            requested_labels = [
                subcortical_match
            ]

            initial_match_type = (
                subcortical_match_type
            )


        # Both matched:
        # prefer the stronger type.
        elif (
            cortical_match is not None
            and
            subcortical_match is not None
        ):

            rank = {
                "exact": 3,
                "normalized_exact": 2,
                "fuzzy": 1,
                None: 0,
            }


            if (
                rank[
                    subcortical_match_type
                ]
                >
                rank[
                    cortical_match_type
                ]
            ):

                atlas_type = (
                    "subcortical"
                )

                requested_labels = [
                    subcortical_match
                ]

                initial_match_type = (
                    subcortical_match_type
                )


            else:

                atlas_type = (
                    "cortical"
                )

                requested_labels = [
                    cortical_match
                ]

                initial_match_type = (
                    cortical_match_type
                )


        else:

            return []


    resolved = []


    # ========================================================
    # CORTICAL
    # ========================================================
    #
    # HO cortical labels generally span both hemispheres.
    #
    # Laterality is applied later using MNI x coordinate.
    #

    if atlas_type == "cortical":

        if laterality in {
            "left",
            "right",
        }:

            sides = [
                laterality
            ]

        else:

            sides = [
                "left",
                "right",
            ]


        for requested_label in requested_labels:

            (
                actual_label,
                label_match_type

            ) = find_exact_or_fuzzy_label(

                requested_label,

                cortical_labels
            )


            if actual_label is None:
                continue


            for side in sides:

                resolved.append({

                    "atlas":
                        "cortical",

                    "target_label":
                        actual_label,

                    "atlas_value":
                        cortical_labels[
                            actual_label
                        ],

                    "laterality":
                        side,

                    "match_type":
                        (
                            f"{initial_match_type}:"
                            f"{label_match_type}"
                        ),
                })


    # ========================================================
    # SUBCORTICAL
    # ========================================================

    else:

        for requested_label in requested_labels:

            requested_norm = (
                normalize_text(
                    requested_label
                )
            )


            # ------------------------------------------------
            # Brainstem does not have left/right HO labels
            # ------------------------------------------------

            if requested_norm in {
                "brain stem",
                "brain-stem",
                "brainstem",
            }:

                (
                    actual_label,
                    label_match_type

                ) = find_exact_or_fuzzy_label(

                    requested_label,

                    subcortical_labels
                )


                if actual_label is not None:

                    resolved.append({

                        "atlas":
                            "subcortical",

                        "target_label":
                            actual_label,

                        "atlas_value":
                            subcortical_labels[
                                actual_label
                            ],

                        "laterality":
                            "bilateral",

                        "match_type":
                            (
                                f"{initial_match_type}:"
                                f"{label_match_type}"
                            ),
                    })


                continue


            # ------------------------------------------------
            # Already contains explicit side
            # ------------------------------------------------

            if requested_norm.startswith(
                "left "
            ):

                targets = [
                    requested_label
                ]


            elif requested_norm.startswith(
                "right "
            ):

                targets = [
                    requested_label
                ]


            # ------------------------------------------------
            # Source region = left
            # ------------------------------------------------

            elif laterality == "left":

                targets = [
                    f"Left {requested_label}"
                ]


            # ------------------------------------------------
            # Source region = right
            # ------------------------------------------------

            elif laterality == "right":

                targets = [
                    f"Right {requested_label}"
                ]


            # ------------------------------------------------
            # Bilateral / unspecified
            # ------------------------------------------------

            else:

                targets = [

                    f"Left {requested_label}",

                    f"Right {requested_label}",
                ]


            for target in targets:

                (
                    actual_label,
                    label_match_type

                ) = find_exact_or_fuzzy_label(

                    target,

                    subcortical_labels
                )


                if actual_label is None:
                    continue


                actual_norm = (
                    normalize_text(
                        actual_label
                    )
                )


                if actual_norm.startswith(
                    "left "
                ):

                    side = "left"


                elif actual_norm.startswith(
                    "right "
                ):

                    side = "right"


                else:

                    side = "bilateral"


                resolved.append({

                    "atlas":
                        "subcortical",

                    "target_label":
                        actual_label,

                    "atlas_value":
                        subcortical_labels[
                            actual_label
                        ],

                    "laterality":
                        side,

                    "match_type":
                        (
                            f"{initial_match_type}:"
                            f"{label_match_type}"
                        ),
                })


    return resolved


# ============================================================
# OUTPUT FILTER NAME
# ============================================================

def make_filter_tag(
    value
):

    if value is None:
        return "any"


    if isinstance(
        value,
        (
            list,
            tuple,
            set,
        )
    ):

        values = [

            str(x)
            .strip()
            .lower()

            for x in value
        ]

        return "-".join(
            sorted(values)
        )


    return (
        str(value)
        .strip()
        .lower()
    )


def build_output_tag():

    return (

        f"struct-"
        f"{make_filter_tag(FILTER_STRUCTURAL)}"

        f"__func-"
        f"{make_filter_tag(FILTER_FUNCTIONAL)}"

        f"__surg-"
        f"{make_filter_tag(FILTER_SURGICAL)}"

        f"__outcome-"
        f"{make_filter_tag(FILTER_CLINICAL_OUTCOME)}"

        f"__dir-"
        f"{make_filter_tag(FILTER_DIRECTION)}"
    )


# ============================================================
# CHECK THAT ATLAS IMAGES USE SAME GRID
# ============================================================

def same_grid(
    image1,
    image2
):

    return (

        image1.shape
        ==
        image2.shape

        and

        np.allclose(
            image1.affine,
            image2.affine,
            atol=1e-5
        )
    )


# ============================================================
# CREATE CORTICAL LEFT / RIGHT MASK
# ============================================================

def cortical_hemi_mask(
    shape,
    affine,
    side
):

    i, j, k = np.ogrid[

        :shape[0],

        :shape[1],

        :shape[2]
    ]


    # Calculate MNI x coordinate for each voxel.

    x = (

        affine[0, 0] * i

        +

        affine[0, 1] * j

        +

        affine[0, 2] * k

        +

        affine[0, 3]
    )


    if side == "left":

        return (
            x < 0
        )


    elif side == "right":

        return (
            x > 0
        )


    else:

        return np.ones(
            shape,
            dtype=bool
        )


# ============================================================
# MAIN
# ============================================================

def main():

    # ========================================================
    # FIND FSL
    # ========================================================

    FSLDIR = Path(

        os.environ.get(
            "FSLDIR",
            "/usr/local/fsl"
        )
    )


    atlas_dir = (

        FSLDIR
        /
        "data"
        /
        "atlases"
    )


    ho_dir = (

        atlas_dir
        /
        "HarvardOxford"
    )


    # ========================================================
    # HARVARD-OXFORD FILES
    # ========================================================

    cortical_nii = (

        ho_dir
        /
        (
            f"HarvardOxford-cort-"
            f"maxprob-thr{HO_THRESHOLD}-"
            f"{HO_RES_MM}mm.nii.gz"
        )
    )


    subcortical_nii = (

        ho_dir
        /
        (
            f"HarvardOxford-sub-"
            f"maxprob-thr{HO_THRESHOLD}-"
            f"{HO_RES_MM}mm.nii.gz"
        )
    )


    cortical_xml = (

        atlas_dir
        /
        "HarvardOxford-Cortical.xml"
    )


    subcortical_xml = (

        atlas_dir
        /
        "HarvardOxford-Subcortical.xml"
    )


    # ========================================================
    # CHECK ATLAS FILES
    # ========================================================

    atlas_files = [

        cortical_nii,
        subcortical_nii,
        cortical_xml,
        subcortical_xml,
    ]


    for path in atlas_files:

        if not path.exists():

            raise FileNotFoundError(

                "\nCould not find Harvard-Oxford file:\n\n"
                f"{path}\n\n"
                f"Current FSLDIR:\n"
                f"{FSLDIR}\n\n"
                "Make sure FSL is installed and "
                "$FSLDIR is set correctly."
            )


    # ========================================================
    # OUTPUT DIRECTORY
    # ========================================================

    output_dir = Path(
        OUTPUT_DIR
    )


    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )


    # ========================================================
    # READ INPUT
    # ========================================================

    df = read_table(
        INPUT_TABLE,
        SHEETS
    )


    # ========================================================
    # CHECK REQUIRED COLUMNS
    # ========================================================

    missing = [

        col

        for col in REQUIRED_COLUMNS

        if col not in df.columns
    ]


    if missing:

        raise ValueError(

            "\nInput is missing required columns:\n\n"

            +

            "\n".join(
                missing
            )
        )


    # ========================================================
    # REMOVE EMPTY REGION/STUDY ROWS
    # ========================================================

    df = df[
        df["Study ID"].notna()
        &
        df["Region"].notna()
    ].copy()


    # ========================================================
    # PATIENT COUNTS
    # ========================================================

    df["patients"] = pd.to_numeric(
        df["patients"],
        errors="coerce"
    )


    bad_patient_rows = df[
        df["patients"].isna()
    ]


    if not bad_patient_rows.empty:

        print(
            "\nRows with missing/non-numeric "
            "'patients' values:\n"
        )

        print(

            bad_patient_rows[
                [
                    "Source Sheet",
                    "Study ID",
                    "Region",
                    "patients",
                ]
            ]

            .to_string(
                index=False
            )
        )


        raise ValueError(

            "\nFix missing/non-numeric "
            "'patients' values before running."
        )


    # ========================================================
    # APPLY FILTERS
    # ========================================================

    original_n = len(df)


    df = apply_filters(
        df
    )


    print(
        "\n===================================="
    )

    print(
        "FILTER SUMMARY"
    )

    print(
        "===================================="
    )


    print(
        f"\nRows before filtering: "
        f"{original_n}"
    )


    print(
        f"Rows after filtering:  "
        f"{len(df)}"
    )


    print(
        f"\nStructural: "
        f"{FILTER_STRUCTURAL}"
    )

    print(
        f"Functional: "
        f"{FILTER_FUNCTIONAL}"
    )

    print(
        f"Surgical: "
        f"{FILTER_SURGICAL}"
    )

    print(
        f"Clinical Outcome: "
        f"{FILTER_CLINICAL_OUTCOME}"
    )

    print(
        f"Direction: "
        f"{FILTER_DIRECTION}"
    )


    if df.empty:

        raise ValueError(
            "\nNo rows remain after filtering."
        )


    # ========================================================
    # SAVE FILTERED INPUT
    # ========================================================

    filter_tag = build_output_tag()


    filtered_input_file = (

        output_dir
        /
        (
            "filtered_input__"
            f"{filter_tag}.csv"
        )
    )


    df.to_csv(
        filtered_input_file,
        index=False
    )


    # ========================================================
    # LOAD HO ATLASES
    # ========================================================

    cortical_img = nib.load(
        cortical_nii
    )


    subcortical_img = nib.load(
        subcortical_nii
    )


    if not same_grid(
        cortical_img,
        subcortical_img
    ):

        raise RuntimeError(

            "\nHarvard-Oxford cortical and "
            "subcortical atlases are not "
            "on the same voxel grid."
        )


    cortical_data = np.asarray(
        cortical_img.dataobj
    ).astype(
        np.int16
    )


    subcortical_data = np.asarray(
        subcortical_img.dataobj
    ).astype(
        np.int16
    )


    cortical_labels = load_atlas_xml(
        cortical_xml
    )


    subcortical_labels = load_atlas_xml(
        subcortical_xml
    )


    # ========================================================
    # MAP EACH REGION
    # ========================================================

    mapping_report = []

    contributions = []


    for row_index, row in df.iterrows():

        resolved = resolve_region(

            row["Region"],

            cortical_labels,

            subcortical_labels
        )


        # ====================================================
        # UNMATCHED REGION
        # ====================================================

        if not resolved:

            mapping_report.append({

                "row":
                    row_index,

                "Source Sheet":
                    row["Source Sheet"],

                "Study ID":
                    row["Study ID"],

                "Region":
                    row["Region"],

                "Clinical Outcome":
                    row["Clinical Outcome"],

                "Increase/Decrease":
                    row["Increase/Decrease"],

                "Structural":
                    row["Structural"],

                "Functional":
                    row["Functional"],

                "Surgical":
                    row["Surgical"],

                "patients":
                    row["patients"],

                "status":
                    "UNMATCHED",

                "target_atlas":
                    "",

                "target_label":
                    "",

                "laterality":
                    "",

                "atlas_value":
                    "",

                "match_type":
                    "",
            })


            continue


        # ====================================================
        # MATCHED REGION
        # ====================================================

        for target in resolved:

            mapping_report.append({

                "row":
                    row_index,

                "Source Sheet":
                    row["Source Sheet"],

                "Study ID":
                    row["Study ID"],

                "Region":
                    row["Region"],

                "Clinical Outcome":
                    row["Clinical Outcome"],

                "Increase/Decrease":
                    row["Increase/Decrease"],

                "Structural":
                    row["Structural"],

                "Functional":
                    row["Functional"],

                "Surgical":
                    row["Surgical"],

                "patients":
                    row["patients"],

                "status":
                    "MATCHED",

                "target_atlas":
                    target["atlas"],

                "target_label":
                    target["target_label"],

                "laterality":
                    target["laterality"],

                "atlas_value":
                    target["atlas_value"],

                "match_type":
                    target["match_type"],
            })


            contributions.append({

                "Source Sheet":
                    row["Source Sheet"],

                "Study ID":
                    str(
                        row["Study ID"]
                    ),

                "Original Region":
                    row["Region"],

                "Clinical Outcome":
                    row["Clinical Outcome"],

                "Increase/Decrease":
                    row["Increase/Decrease"],

                "Structural":
                    row["Structural"],

                "Functional":
                    row["Functional"],

                "Surgical":
                    row["Surgical"],

                "patients":
                    float(
                        row["patients"]
                    ),

                "atlas":
                    target["atlas"],

                "target_label":
                    target["target_label"],

                "atlas_value":
                    int(
                        target[
                            "atlas_value"
                        ]
                    ),

                "laterality":
                    target["laterality"],

                "match_type":
                    target["match_type"],
            })


    # ========================================================
    # MAPPING REPORT
    # ========================================================

    mapping_df = pd.DataFrame(
        mapping_report
    )


    mapping_file = (

        output_dir
        /
        (
            "HO_mapping_report__"
            f"{filter_tag}.csv"
        )
    )


    mapping_df.to_csv(
        mapping_file,
        index=False
    )


    # ========================================================
    # CHECK THAT SOMETHING MATCHED
    # ========================================================

    if not contributions:

        raise ValueError(

            "\nNo regions could be mapped to "
            "Harvard-Oxford.\n\n"
            f"See:\n{mapping_file}"
        )


    contributions_df = pd.DataFrame(
        contributions
    )


    # ========================================================
    # DEDUPLICATE STUDY × ATLAS REGION
    # ========================================================
    #
    # Critical:
    #
    # A study should contribute its patient N only once to the
    # same mapped atlas region.
    #
    # For example:
    #
    # studyA   Left Amygdala   pain   25
    # studyA   Left Amygdala   pain   25
    #
    # contributes:
    #
    # 25
    #
    # NOT:
    #
    # 50
    #
    #
    # This also prevents the same study being double-counted
    # if it accidentally appears on multiple Excel sheets.
    #

    dedup_columns = [

        "Study ID",

        "atlas",

        "target_label",

        "laterality",
    ]


    before_dedup = len(
        contributions_df
    )


    contributions_df = (

        contributions_df

        .sort_values(
            dedup_columns
        )

        .drop_duplicates(
            subset=dedup_columns,
            keep="first"
        )

        .reset_index(
            drop=True
        )
    )


    after_dedup = len(
        contributions_df
    )


    print(
        f"\nMapped contributions before "
        f"deduplication: {before_dedup}"
    )


    print(
        f"Mapped contributions after "
        f"deduplication:  {after_dedup}"
    )


    # ========================================================
    # SAVE DEDUPLICATED MAPPED ROWS
    # ========================================================

    mapped_file = (

        output_dir
        /
        (
            "filtered_mapped_rows_deduplicated__"
            f"{filter_tag}.csv"
        )
    )


    contributions_df.to_csv(
        mapped_file,
        index=False
    )


    # ========================================================
    # CREATE PATIENT-WEIGHTED MAP
    # ========================================================

    weighted_map = np.zeros(
        cortical_data.shape,
        dtype=np.float32
    )


    # Cache cortical hemisphere masks so they do not have to
    # be recalculated repeatedly.

    cortical_left_mask = (
        cortical_hemi_mask(
            cortical_data.shape,
            cortical_img.affine,
            "left"
        )
    )


    cortical_right_mask = (
        cortical_hemi_mask(
            cortical_data.shape,
            cortical_img.affine,
            "right"
        )
    )


    # ========================================================
    # ADD EVERY STUDY CONTRIBUTION
    # ========================================================

    for _, row in contributions_df.iterrows():

        atlas_value = int(
            row["atlas_value"]
        )


        patient_weight = float(
            row["patients"]
        )


        # ====================================================
        # CORTICAL REGION
        # ====================================================

        if row["atlas"] == "cortical":

            mask = (
                cortical_data
                ==
                atlas_value
            )


            if row["laterality"] == "left":

                mask = (
                    mask
                    &
                    cortical_left_mask
                )


            elif row["laterality"] == "right":

                mask = (
                    mask
                    &
                    cortical_right_mask
                )


        # ====================================================
        # SUBCORTICAL REGION
        # ====================================================

        else:

            mask = (
                subcortical_data
                ==
                atlas_value
            )


        # ====================================================
        # ADD PATIENT N
        # ====================================================

        weighted_map[
            mask
        ] += patient_weight


    # ========================================================
    # REGION WEIGHT SUMMARY
    # ========================================================

    region_weights = (

        contributions_df

        .groupby(
            [
                "atlas",
                "target_label",
                "laterality",
            ],
            as_index=False
        )

        .agg(

            patients=(
                "patients",
                "sum"
            ),

            studies=(
                "Study ID",
                "nunique"
            ),
        )

        .sort_values(
            [
                "patients",
                "studies",
            ],
            ascending=[
                False,
                False,
            ]
        )

        .reset_index(
            drop=True
        )
    )


    weights_file = (

        output_dir
        /
        (
            "HO_region_patient_weights__"
            f"{filter_tag}.csv"
        )
    )


    region_weights.to_csv(
        weights_file,
        index=False
    )


    # ========================================================
    # UNMATCHED REGIONS
    # ========================================================

    unmatched = mapping_df[
        mapping_df["status"]
        ==
        "UNMATCHED"
    ].copy()


    unmatched_file = (

        output_dir
        /
        (
            "HO_unmatched_regions__"
            f"{filter_tag}.csv"
        )
    )


    unmatched.to_csv(
        unmatched_file,
        index=False
    )


    # ========================================================
    # SAVE PATIENT-WEIGHTED NIFTI
    # ========================================================

    output_nii = (

        output_dir
        /
        (
            "HO_patient_weighted__"
            f"{filter_tag}.nii.gz"
        )
    )


    output_img = nib.Nifti1Image(
        weighted_map,
        cortical_img.affine,
        cortical_img.header
    )


    output_img.set_data_dtype(
        np.float32
    )


    nib.save(
        output_img,
        output_nii
    )


    # ========================================================
    # ALSO SAVE BINARIZED UNION MAP
    # ========================================================

    binary_map = (
        weighted_map > 0
    ).astype(
        np.uint8
    )


    binary_nii = (

        output_dir
        /
        (
            "HO_union_binary__"
            f"{filter_tag}.nii.gz"
        )
    )


    binary_img = nib.Nifti1Image(
        binary_map,
        cortical_img.affine,
        cortical_img.header
    )


    binary_img.set_data_dtype(
        np.uint8
    )


    nib.save(
        binary_img,
        binary_nii
    )


    # ========================================================
    # PRINT REGION WEIGHTS
    # ========================================================

    print(
        "\n===================================="
    )

    print(
        "REGION PATIENT WEIGHTS"
    )

    print(
        "====================================\n"
    )


    print(

        region_weights[
            [
                "laterality",
                "target_label",
                "patients",
                "studies",
            ]
        ]

        .to_string(
            index=False
        )
    )


    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print(
        "\n===================================="
    )

    print(
        "DONE"
    )

    print(
        "===================================="
    )


    print(
        f"\nFiltered rows: "
        f"{len(df)}"
    )


    print(
        f"Mapped study-region "
        f"contributions: "
        f"{len(contributions_df)}"
    )


    print(
        f"Unmatched rows: "
        f"{len(unmatched)}"
    )


    print(
        f"\nMaximum patient weight "
        f"in NIfTI: "
        f"{weighted_map.max():.0f}"
    )


    print(
        "\nPatient-weighted NIfTI:"
    )

    print(
        output_nii
    )


    print(
        "\nBinary union NIfTI:"
    )

    print(
        binary_nii
    )


    print(
        "\nRegion patient weights:"
    )

    print(
        weights_file
    )


    print(
        "\nMapped rows:"
    )

    print(
        mapped_file
    )


    print(
        "\nMapping report:"
    )

    print(
        mapping_file
    )


    print(
        "\nUnmatched regions:"
    )

    print(
        unmatched_file
    )


    print(
        "\nFiltered original rows:"
    )

    print(
        filtered_input_file
    )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    main()