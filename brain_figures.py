from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.colorbar import ColorbarBase
from matplotlib.patches import FancyArrowPatch
import nibabel as nib
import numpy as np
from nilearn import datasets, image, plotting


# ============================================================
# USER SETTINGS
# ============================================================

# Add one dictionary per figure row.
# "N" is printed in the row label.
PANELS = [
    {
        "label": "(a) Non-surgical changes",
        "N": 26,
        "nii_path": (
            "all_maps/nondirectional_no_mood_all/combined_all_atlases_nondirectional_weighted_mechanistic_no_mood_all.nii.gz"
        ),
    },
    {
        "label": "(b) Structural changes in non-surgical studies",
        "N": 13,
        "nii_path": (
            "struct_maps/nondirectional_no_mood_all/combined_all_atlases_nondirectional_weighted_mechanistic_no_mood_all.nii.gz"
        ),
    },
    {
        "label": "(c) Functional changes in non-surgical studies",
        "N": 13,
        "nii_path": (
             "func_maps/nondirectional_no_mood_all/combined_all_atlases_nondirectional_weighted_mechanistic_no_mood_all.nii.gz"
        ),
    },
    {
        "label": "(d) Surgical changes",
        "N": 11,
        "nii_path": (
            "all_maps/nondirectional_yes_mood_all/combined_all_atlases_nondirectional_weighted_mechanistic_yes_mood_all.nii.gz"
        ),
    },
    {
        "label": "(e) Structural changes in surgical studies",
        "N": 7,
        "nii_path": (
            "struct_maps/nondirectional_yes_mood_all/combined_all_atlases_nondirectional_weighted_mechanistic_yes_mood_all.nii.gz"
        ),
    },
    {
        "label": "(f) Functional changes in surgical studies",
        "N": 4,
        "nii_path": (
                "func_maps/nondirectional_yes_mood_all/combined_all_atlases_nondirectional_weighted_mechanistic_yes_mood_all.nii.gz"
        ),
    },
]

FIGURE_TITLE = "Brain regions commonly reported in non-surgical and surgical studies"
OUT_DIR = Path("publication_figures")
OUT_BASENAME = "preoperative_regions_green_axial_panel"

SAVE_PNG = True
SAVE_PDF = True
SAVE_TIF = True
DPI = 1200

# Axial slices, left to right.
CUT_COORDS_Z = [-40, -30, -20, -10, 0, 10, 25, 40]

# How signed values in the input maps should be displayed:
#
# "positive"
#     Keep only values greater than zero.
#
# "negative_magnitude"
#     Keep only negative values and plot their absolute magnitudes in green.
#
# "absolute"
#     Plot the absolute magnitude of all nonzero values in green.
VALUE_MODE = "positive"

# Value inclusion settings.
THRESHOLD = 1
TOP_N_VALUES = None
INCLUDE_TIES = True

# Overlay appearance.
#
# DARKER_GREEN_MIN controls how much of the very pale end of the
# Greens colormap is removed.
#
# Higher values = darker minimum green.
# A good range is usually 0.25 to 0.45.
BASE_GREEN_CMAP = "Greens"
USE_DARKER_GREENS = True
DARKER_GREEN_MIN = 0.32
ALPHA = 0.90

BLACK_BACKGROUND = False
MNI_TEMPLATE_RESOLUTION = 1
MNI_UNDERLAY_DIM = 0.0

# Nearest-neighbour interpolation preserves integer patient counts.
MAP_RESAMPLING_INTERPOLATION = "nearest"

# True:
# Each row has its own patient-count maximum.
#
# False:
# Every row shares one common maximum.
INDEPENDENT_ROW_SCALES = True

# Colorbar settings.
COLORBAR_LABEL = "Patient count"
COLORBAR_WIDTH = 0.32
COLORBAR_LABEL_SIZE = 10
COLORBAR_TICK_SIZE = 9
COLORBAR_TICK_COUNT = 5

# Figure layout.
FIGURE_WIDTH = 10.5
ROW_HEIGHT = 2.4

LEFT_MARGIN = 0.04
RIGHT_MARGIN = 0.96
TOP_MARGIN = 0.88
BOTTOM_MARGIN = 0.15

ROW_LABEL_SIZE = 10
TITLE_SIZE = 16


# ============================================================
# SETUP
# ============================================================

OUT_DIR.mkdir(parents=True, exist_ok=True)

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
    Return a darker green colormap by truncating the palest part
    of matplotlib's Greens colormap.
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
    """Create a float32 NIfTI using the reference geometry."""
    out = nib.Nifti1Image(
        np.asarray(data, dtype=np.float32),
        affine=reference_img.affine,
        header=reference_img.header.copy(),
    )

    out.header.set_data_dtype(np.float32)
    out.header["scl_slope"] = 1
    out.header["scl_inter"] = 0

    return out


def format_number(value):
    """Format numbers without scientific notation."""
    value = float(value)

    if np.isclose(value, round(value)):
        return str(int(round(value)))

    return f"{value:.2f}".rstrip("0").rstrip(".")


def convert_signed_values(data):
    """Convert signed values according to VALUE_MODE."""
    clean = np.nan_to_num(
        data,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    if VALUE_MODE == "positive":
        return np.where(clean > 0, clean, 0.0)

    if VALUE_MODE == "negative_magnitude":
        return np.where(clean < 0, np.abs(clean), 0.0)

    if VALUE_MODE == "absolute":
        return np.abs(clean)

    raise ValueError(
        "VALUE_MODE must be 'positive', "
        "'negative_magnitude', or 'absolute'."
    )


def filter_top_n_values(data, top_n=None, include_ties=True):
    """
    Retain the largest unique nonzero map values.

    This filters by map value rather than connected anatomical region.
    """
    clean = np.nan_to_num(
        data,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    nonzero = clean[clean > 0]

    if top_n is None or nonzero.size == 0:
        return clean

    top_n = int(top_n)

    if top_n <= 0:
        raise ValueError(
            "TOP_N_VALUES must be None or a positive integer."
        )

    unique_values = np.sort(np.unique(nonzero))[::-1]
    n_keep = min(top_n, len(unique_values))

    if include_ties:
        cutoff = unique_values[n_keep - 1]
        return np.where(clean >= cutoff, clean, 0.0)

    retained = unique_values[:n_keep]
    return np.where(np.isin(clean, retained), clean, 0.0)


def load_background():
    """Load the Nilearn MNI152 anatomical template."""
    return datasets.load_mni152_template(
        resolution=MNI_TEMPLATE_RESOLUTION
    )


def load_panel_map(path, reference_img):
    """Load and prepare one weighted NIfTI map."""
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Input NIfTI not found:\n  {path}"
        )

    print("\nLoading panel map:", path)

    raw_img = nib.load(str(path))

    print("Original shape:", raw_img.shape)
    print("Original voxel size:", raw_img.header.get_zooms()[:3])

    resampled_img = image.resample_to_img(
        raw_img,
        reference_img,
        interpolation=MAP_RESAMPLING_INTERPOLATION,
        force_resample=True,
        copy_header=True,
    )

    values = convert_signed_values(
        resampled_img.get_fdata()
    )

    values = filter_top_n_values(
        values,
        top_n=TOP_N_VALUES,
        include_ties=INCLUDE_TIES,
    )

    if THRESHOLD is not None:
        values = np.where(
            values >= THRESHOLD,
            values,
            0.0,
        )

    print(
        "Displayed nonzero voxels:",
        int(np.count_nonzero(values)),
    )

    if np.count_nonzero(values) > 0:
        positive_values = values[values > 0]

        print(
            "Displayed value range:",
            format_number(np.min(positive_values)),
            "to",
            format_number(np.max(positive_values)),
        )

    return values


def make_visible_ticks(vmax, n_ticks=5):
    """Create readable patient-count ticks from zero to vmax."""
    vmax = max(float(vmax), 1.0)

    raw_ticks = np.linspace(0.0, vmax, n_ticks)

    # Prefer integer ticks when the map contains patient counts.
    if vmax >= n_ticks - 1:
        ticks = np.unique(np.round(raw_ticks).astype(int)).astype(float)
    else:
        ticks = np.unique(np.round(raw_ticks, 2))

    # Always include both endpoints.
    ticks = np.unique(np.concatenate(([0.0], ticks, [vmax])))

    return ticks


def draw_patient_colorbar(holder_ax, vmax):
    """Draw one large, readable green patient-count colorbar."""
    holder_ax.set_axis_off()

    vmax = max(float(vmax), 1.0)

    norm = mpl.colors.Normalize(
        vmin=0.0,
        vmax=vmax,
    )

    # A wider bar makes the scale easier to see in the exported figure.
    colorbar_ax = holder_ax.inset_axes(
        [0.12, 0.08, COLORBAR_WIDTH, 0.84]
    )

    colorbar = ColorbarBase(
        colorbar_ax,
        cmap=get_green_cmap(),
        norm=norm,
        orientation="vertical",
    )

    ticks = make_visible_ticks(
        vmax,
        n_ticks=COLORBAR_TICK_COUNT,
    )

    colorbar.set_ticks(ticks)
    colorbar.set_ticklabels(
        [format_number(tick) for tick in ticks]
    )

    colorbar.ax.tick_params(
        labelsize=COLORBAR_TICK_SIZE,
        length=3.5,
        width=0.8,
        pad=3,
    )

    colorbar.outline.set_linewidth(0.8)

    colorbar.set_label(
        COLORBAR_LABEL,
        rotation=270,
        labelpad=18,
        fontsize=COLORBAR_LABEL_SIZE,
        fontweight="bold",
    )


def add_horizontal_orientation_arrow(
    fig,
    x1,
    x2,
    y,
    left_label,
    right_label,
):
    """Draw a horizontal double-headed arrow with custom end labels."""
    arrow = FancyArrowPatch(
        (x1, y),
        (x2, y),
        transform=fig.transFigure,
        arrowstyle="<->",
        mutation_scale=10,
        linewidth=0.9,
        color="black",
        clip_on=False,
    )

    fig.add_artist(arrow)

    fig.text(
        x1 - 0.012,
        y,
        left_label,
        ha="right",
        va="center",
        fontsize=9,
    )

    fig.text(
        x2 + 0.012,
        y,
        right_label,
        ha="left",
        va="center",
        fontsize=9,
    )


def add_horizontal_orientation_labels(
    fig,
    x1,
    x2,
    y,
    left_label,
    right_label,
):
    """Place horizontal orientation labels with NO arrow between them."""
    fig.text(
        x1,
        y,
        left_label,
        ha="center",
        va="center",
        fontsize=9,
    )

    fig.text(
        x2,
        y,
        right_label,
        ha="center",
        va="center",
        fontsize=9,
    )


# ============================================================
# PREPARE DATA
# ============================================================

if not PANELS:
    raise ValueError(
        "PANELS is empty. Add at least one input map."
    )

bg_img = load_background()

print("MNI background shape:", bg_img.shape)
print(
    "MNI background voxel size:",
    bg_img.header.get_zooms()[:3],
)

prepared_panels = []

for panel in PANELS:
    values = load_panel_map(
        panel["nii_path"],
        bg_img,
    )

    row_max = (
        float(np.max(values))
        if np.count_nonzero(values) > 0
        else 1.0
    )

    prepared_panels.append(
        {
            **panel,
            "values": values,
            "row_max": row_max,
        }
    )


if not INDEPENDENT_ROW_SCALES:
    common_max = max(
        panel["row_max"]
        for panel in prepared_panels
    )

    for panel in prepared_panels:
        panel["row_max"] = common_max


# ============================================================
# DRAW FIGURE
# ============================================================

n_rows = len(prepared_panels)

figure_height = max(
    2.6,
    ROW_HEIGHT * n_rows + 1.05,
)

fig = plt.figure(
    figsize=(FIGURE_WIDTH, figure_height),
    facecolor="white",
)

fig.subplots_adjust(
    left=LEFT_MARGIN,
    right=RIGHT_MARGIN,
    top=TOP_MARGIN,
    bottom=BOTTOM_MARGIN,
)

# The right column is wider than before so the patient legend is clearer.
grid = fig.add_gridspec(
    nrows=n_rows,
    ncols=2,
    width_ratios=[21, 2.2],
    hspace=0.30,
    wspace=0.03,
)

fig.suptitle(
    FIGURE_TITLE,
    x=0.06,
    y=0.920,
    ha="left",
    va="top",
    fontsize=TITLE_SIZE,
)

row_axes = []

for row_index, panel in enumerate(prepared_panels):
    brain_ax = fig.add_subplot(
        grid[row_index, 0]
    )

    colorbar_holder = fig.add_subplot(
        grid[row_index, 1]
    )

    row_axes.append(brain_ax)
    brain_ax.set_axis_off()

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

    vmax = max(
        panel["row_max"],
        1.0,
    )

    overlay_img = make_img(
        panel["values"],
        bg_img,
    )

    if np.count_nonzero(panel["values"]) > 0:
        display.add_overlay(
            overlay_img,
            threshold=1e-12,
            cmap=get_green_cmap(),
            alpha=ALPHA,
            vmin=0.0,
            vmax=vmax,
        )

    draw_patient_colorbar(
        colorbar_holder,
        vmax,
    )

    bbox = brain_ax.get_position()

    fig.text(
        bbox.x0,
        bbox.y1 + 0.010,
        f"{panel['label']} ($N = {panel['N']}$)",
        ha="left",
        va="bottom",
        fontsize=ROW_LABEL_SIZE,
    )


# ============================================================
# ORIENTATION ARROWS
# ============================================================

fig.canvas.draw()

n_slices = len(CUT_COORDS_Z)

# 1) Middle position: keep a HORIZONTAL arrow, but label it I/S.


# 2) Under the VERY FIRST axial slice of each row, draw an L/R arrow.
for row_ax in row_axes:
    box = row_ax.get_position()

    first_slice_center_x = box.x0 + box.width * (0.5 / n_slices)
    half_arrow_len = box.width * (0.17 / n_slices)

    lr_x1 = first_slice_center_x - half_arrow_len
    lr_x2 = first_slice_center_x + half_arrow_len
    lr_y = box.y0 

    add_horizontal_orientation_labels(
        fig,
        lr_x1,
        lr_x2,
        lr_y,
        "L",
        "R",
    )
   
    mid_x1 = box.x0 + 0.39 * box.width
    mid_x2 = box.x0 + 0.60 * box.width
    add_horizontal_orientation_arrow(
    fig,
    mid_x1,
    mid_x2,
    lr_y,
    "I",
    "S",
    )



# ============================================================
# SAVE OUTPUTS
# ============================================================

png_path = OUT_DIR / f"{OUT_BASENAME}.png"
pdf_path = OUT_DIR / f"{OUT_BASENAME}.pdf"
tif_path = OUT_DIR / f"{OUT_BASENAME}.tif"

if SAVE_PNG:
    fig.savefig(
        png_path,
        dpi=DPI,
        bbox_inches="tight",
        pad_inches=0.05,
        facecolor="white",
    )

    print("Saved:", png_path)

if SAVE_PDF:
    fig.savefig(
        pdf_path,
        bbox_inches="tight",
        pad_inches=0.05,
        facecolor="white",
    )

    print("Saved:", pdf_path)

if SAVE_TIF:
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

print("Done.")