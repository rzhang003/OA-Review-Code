from pathlib import Path
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.colorbar import ColorbarBase
import nibabel as nib
import numpy as np
from nilearn import image, plotting


# ============================================================
# USER SETTINGS
# ============================================================

BASE_DIR = Path(
    "/mnt/c/Users/logic/Documents/Schoolwork/Research/First Review/for_ricky"
)

PANELS = [
    {
        "label": "(c) Non-surgical",
        "nii_path": (
            BASE_DIR
            / "non_surgical_patient_weighted_weighted_mean_MNI.nii.gz"
        ),
    },
    {
        "label": "(d) Surgical",
        "nii_path": (
            BASE_DIR
            / "surgical_patient_weighted_weighted_mean_MNI.nii.gz"
        ),
    },
]


FIGURE_TITLE = "Patient Weighted External Network Maps"

OUT_DIR = BASE_DIR / "publication_figures"
OUT_BASENAME = "surgical_vs_non_surgical_weighted_mean_top_quartile"

SAVE_PNG = True
SAVE_PDF = True
SAVE_TIF = True
DPI = 1200


# ============================================================
# AXIAL SLICES
# ============================================================

CUT_COORDS_Z = [
    -40,
    -30,
    -20,
    -10,
    0,
    10,
    25,
    40,
]


# ============================================================
# TOP QUARTILE
# ============================================================

# Retain values >= the 75th percentile of positive,
# nonzero voxels in each individual map.
TOP_QUARTILE_PERCENTILE = 75


# ============================================================
# GREEN OVERLAY
# ============================================================

BASE_GREEN_CMAP = "Greens"

USE_DARKER_GREENS = True

# Higher number removes more of the pale green.
DARKER_GREEN_MIN = 0.32

ALPHA = 0.90


# ============================================================
# MNI UNDERLAY
# ============================================================

BLACK_BACKGROUND = False
MNI_UNDERLAY_DIM = 0.0

# Preserve map values.
MAP_RESAMPLING_INTERPOLATION = "nearest"


# ============================================================
# COLORBAR
# ============================================================

COLORBAR_LABEL = "Weighted mean"

COLORBAR_WIDTH = 0.32
COLORBAR_LABEL_SIZE = 10
COLORBAR_TICK_SIZE = 9
COLORBAR_TICK_COUNT = 5


# ============================================================
# FIGURE LAYOUT
# ============================================================

FIGURE_WIDTH = 10.5
ROW_HEIGHT = 1.65

LEFT_MARGIN = 0.04
RIGHT_MARGIN = 0.96
TOP_MARGIN = 0.88
BOTTOM_MARGIN = 0.10

ROW_LABEL_SIZE = 10
TITLE_SIZE = 12


# ============================================================
# SETUP
# ============================================================

OUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": DPI,
        "font.size": 9,
        "font.family": "DejaVu Sans",
        "axes.linewidth": 0.6,
    }
)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def get_green_cmap():
    """
    Return a green colormap with the palest portion removed.
    """

    base = mpl.colormaps[BASE_GREEN_CMAP]

    if not USE_DARKER_GREENS:
        return base

    colors = base(
        np.linspace(
            DARKER_GREEN_MIN,
            1.0,
            256,
        )
    )

    return LinearSegmentedColormap.from_list(
        "Greens_darker",
        colors,
    )


def make_img(data, reference_img):
    """
    Create a float32 NIfTI using the MNI reference geometry.
    """

    out = nib.Nifti1Image(
        np.asarray(
            data,
            dtype=np.float32,
        ),
        affine=reference_img.affine,
        header=reference_img.header.copy(),
    )

    out.header.set_data_dtype(
        np.float32
    )

    out.header["scl_slope"] = 1
    out.header["scl_inter"] = 0

    return out


def format_number(value):
    """
    Format colorbar values cleanly.
    """

    value = float(value)

    if np.isclose(
        value,
        round(value),
    ):
        return str(
            int(round(value))
        )

    return (
        f"{value:.2f}"
        .rstrip("0")
        .rstrip(".")
    )


def apply_top_quartile(data):
    """
    Keep only the top quartile of positive, nonzero values.

    Zeros are excluded from percentile calculation.
    Values equal to the 75th-percentile cutoff are retained.
    """

    clean = np.nan_to_num(
        data,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    # Keep positive values only.
    clean = np.where(
        clean > 0,
        clean,
        0.0,
    )

    positive_values = clean[
        clean > 0
    ]

    if positive_values.size == 0:
        return clean, None

    cutoff = np.percentile(
        positive_values,
        TOP_QUARTILE_PERCENTILE,
    )

    thresholded = np.where(
        clean >= cutoff,
        clean,
        0.0,
    )

    return thresholded, cutoff


def load_panel_map(
    path,
    reference_img,
):
    """
    Load one weighted-mean map and retain its top quartile.
    """

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Input NIfTI not found:\n{path}"
        )

    print()
    print("=" * 70)
    print("Loading:", path.name)

    raw_img = nib.load(
        str(path)
    )

    print(
        "Shape:",
        raw_img.shape,
    )

    print(
        "Voxel size:",
        raw_img.header.get_zooms()[:3],
    )

    print(
        "Orientation:",
        nib.aff2axcodes(
            raw_img.affine
        ),
    )

    # Ensures exact geometry match to the MNI152 2-mm underlay.
    resampled_img = image.resample_to_img(
        raw_img,
        reference_img,
        interpolation=MAP_RESAMPLING_INTERPOLATION,
        force_resample=True,
        copy_header=True,
    )

    data = resampled_img.get_fdata()

    data, cutoff = apply_top_quartile(
        data
    )

    print(
        "75th-percentile cutoff:",
        (
            format_number(cutoff)
            if cutoff is not None
            else "N/A"
        ),
    )

    print(
        "Displayed voxels:",
        int(np.count_nonzero(data)),
    )

    if np.count_nonzero(data) > 0:

        shown = data[
            data > 0
        ]

        print(
            "Displayed range:",
            format_number(
                np.min(shown)
            ),
            "to",
            format_number(
                np.max(shown)
            ),
        )

    return data, cutoff


def make_visible_ticks(
    vmin,
    vmax,
    n_ticks=5,
):
    """
    Generate readable colorbar ticks.
    """

    vmin = float(vmin)
    vmax = float(vmax)

    if np.isclose(
        vmin,
        vmax,
    ):
        return np.array(
            [vmin]
        )

    ticks = np.linspace(
        vmin,
        vmax,
        n_ticks,
    )

    return np.unique(
        np.round(
            ticks,
            2,
        )
    )


def draw_colorbar(
    holder_ax,
    vmin,
    vmax,
):
    """
    Draw one vertical green colorbar.
    """

    holder_ax.set_axis_off()

    display_vmax = float(vmax)

    if np.isclose(
        vmin,
        vmax,
    ):
        display_vmax = float(vmax) + 1e-6

    norm = mpl.colors.Normalize(
        vmin=float(vmin),
        vmax=display_vmax,
    )

    colorbar_ax = holder_ax.inset_axes(
        [
            0.12,
            0.08,
            COLORBAR_WIDTH,
            0.84,
        ]
    )

    colorbar = ColorbarBase(
        colorbar_ax,
        cmap=get_green_cmap(),
        norm=norm,
        orientation="vertical",
    )

    ticks = make_visible_ticks(
        vmin,
        vmax,
        n_ticks=COLORBAR_TICK_COUNT,
    )

    colorbar.set_ticks(
        ticks
    )

    colorbar.set_ticklabels(
        [
            format_number(tick)
            for tick in ticks
        ]
    )

    colorbar.ax.tick_params(
        labelsize=COLORBAR_TICK_SIZE,
        length=3.5,
        width=0.8,
        pad=3,
    )

    colorbar.outline.set_linewidth(
        0.8
    )

    colorbar.set_label(
        COLORBAR_LABEL,
        rotation=270,
        labelpad=18,
        fontsize=COLORBAR_LABEL_SIZE,
        fontweight="bold",
    )


# ============================================================
# LOAD BRAIN-EXTRACTED MNI152 2-MM TEMPLATE
# ============================================================

MNI_PATH = (
    Path(os.environ["FSLDIR"])
    / "data"
    / "standard"
    / "MNI152_T1_2mm_brain.nii.gz"
)

if not MNI_PATH.is_file():
    raise FileNotFoundError(
        f"MNI152 brain template not found:\n{MNI_PATH}"
    )

bg_img = nib.load(
    str(MNI_PATH)
)

print()
print("=" * 70)
print("MNI UNDERLAY")
print("=" * 70)

print(
    "Path:",
    MNI_PATH,
)

print(
    "Shape:",
    bg_img.shape,
)

print(
    "Voxel size:",
    bg_img.header.get_zooms()[:3],
)

print(
    "Orientation:",
    nib.aff2axcodes(
        bg_img.affine
    ),
)


# ============================================================
# PREPARE DATA
# ============================================================

prepared_panels = []

for panel in PANELS:

    values, cutoff = load_panel_map(
        panel["nii_path"],
        bg_img,
    )

    positive = values[
        values > 0
    ]

    if positive.size > 0:

        row_min = float(
            np.min(positive)
        )

        row_max = float(
            np.max(positive)
        )

    else:

        row_min = 0.0
        row_max = 1.0

    prepared_panels.append(
        {
            **panel,
            "values": values,
            "cutoff": cutoff,
            "row_min": row_min,
            "row_max": row_max,
        }
    )


# ============================================================
# DRAW FIGURE
# ============================================================

n_rows = len(
    prepared_panels
)

figure_height = max(
    2.6,
    ROW_HEIGHT * n_rows + 1.05,
)

fig = plt.figure(
    figsize=(
        FIGURE_WIDTH,
        figure_height,
    ),
    facecolor="white",
)

fig.subplots_adjust(
    left=LEFT_MARGIN,
    right=RIGHT_MARGIN,
    top=TOP_MARGIN,
    bottom=BOTTOM_MARGIN,
)

grid = fig.add_gridspec(
    nrows=n_rows,
    ncols=2,
    width_ratios=[
        21,
        2.2,
    ],
    hspace=0.30,
    wspace=0.03,
)

fig.suptitle(
    FIGURE_TITLE,
    x=0.06,
    y=0.965,
    ha="left",
    va="top",
    fontsize=TITLE_SIZE,
)


# ============================================================
# DRAW EACH ROW
# ============================================================

for row_index, panel in enumerate(
    prepared_panels
):

    brain_ax = fig.add_subplot(
        grid[
            row_index,
            0,
        ]
    )

    colorbar_holder = fig.add_subplot(
        grid[
            row_index,
            1,
        ]
    )

    brain_ax.set_axis_off()

    # --------------------------------------------------------
    # Brain-extracted MNI underlay
    # --------------------------------------------------------

    display = plotting.plot_anat(
        bg_img,
        display_mode="z",
        cut_coords=CUT_COORDS_Z,
        axes=brain_ax,
        annotate=False,
        draw_cross=False,
        black_bg=BLACK_BACKGROUND,
        dim=MNI_UNDERLAY_DIM,
        radiological=False,
        colorbar=False,
    )

    # --------------------------------------------------------
    # Green top-quartile overlay
    # --------------------------------------------------------

    overlay_img = make_img(
        panel["values"],
        bg_img,
    )

    if np.count_nonzero(
        panel["values"]
    ) > 0:

        display.add_overlay(
            overlay_img,
            threshold=1e-12,
            cmap=get_green_cmap(),
            alpha=ALPHA,
            vmin=panel["row_min"],
            vmax=panel["row_max"],
        )

    # --------------------------------------------------------
    # Colorbar
    # --------------------------------------------------------

    draw_colorbar(
        colorbar_holder,
        panel["row_min"],
        panel["row_max"],
    )

    # --------------------------------------------------------
    # Row label
    # --------------------------------------------------------

    bbox = brain_ax.get_position()

    cutoff_text = ""

    if panel["cutoff"] is not None:

        cutoff_text = (
            " | top quartile ≥ "
            + format_number(
                panel["cutoff"]
            )
        )

    fig.text(
        bbox.x0,
        bbox.y1 + 0.010,
        panel["label"] + cutoff_text,
        ha="left",
        va="bottom",
        fontsize=ROW_LABEL_SIZE,
    )


# ============================================================
# SAVE OUTPUTS
# ============================================================

png_path = (
    OUT_DIR
    / f"{OUT_BASENAME}.png"
)

pdf_path = (
    OUT_DIR
    / f"{OUT_BASENAME}.pdf"
)

if SAVE_PNG:

    fig.savefig(
        png_path,
        dpi=DPI,
        bbox_inches="tight",
        pad_inches=0.05,
        facecolor="white",
    )

    print(
        "\nSaved:",
        png_path,
    )


if SAVE_PDF:

    fig.savefig(
        pdf_path,
        bbox_inches="tight",
        pad_inches=0.05,
        facecolor="white",
    )

    print(
        "Saved:",
        pdf_path,
    )


if SAVE_TIF:
    tif_path = OUT_DIR / f"{OUT_BASENAME}.tif"
    fig.savefig(
        tif_path,
        format="tiff",
        dpi=DPI,
        bbox_inches="tight",
        pad_inches=0.05,
        facecolor="white",
        pil_kwargs={"compression": "tiff_lzw"},
    )
    print("Saved:", tif_path)


plt.close(fig)

print("\nDone.")