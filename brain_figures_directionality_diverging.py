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

# Four inputs:
#   (a) Structural non-surgical
#   (b) Structural surgical
#   (c) Functional non-surgical
#   (d) Functional surgical
#
# Fill in the NIfTI paths and N values below.
PANELS = [
    {
        "label": "(a) Non-surgical changes in brain volume",
        "N": 11,
        "nii_path": "directional_struct_maps/directional_no_function_all/combined_all_atlases_weighted_mechanistic_no_function_all.nii.gz",
    },
    {
        "label": "(b) Surgical changes in brain volume",
        "N": 13,
        "nii_path": "directional_struct_maps/directional_yes_function_all/combined_all_atlases_weighted_mechanistic_yes_function_all.nii.gz",
    },
    {
        "label": "(c) Non-surgical changes in brain connectivity",
        "N": 7,
        "nii_path": "directional_func_maps/directional_no_function_all/combined_all_atlases_weighted_mechanistic_no_function_all.nii.gz",
    },
    {
        "label": "(d) Surgical changes in brain connectivity",
        "N": 4,
        "nii_path": "directional_func_maps/directional_yes_function_all/combined_all_atlases_weighted_mechanistic_yes_function_all.nii.gz",
    },
]

FIGURE_TITLE = (
    "Increases and decreases of brain volume and connectivity in non-surgical and surgical patients"
)

OUT_DIR = Path("publication_figures")
OUT_BASENAME = "directionality_structural_functional_surgical_nonsurgical"

SAVE_PNG = True
SAVE_PDF = True
SAVE_TIF = True
DPI = 1200

CUT_COORDS_Z = [-40, -30, -20, -10, 0, 10, 25, 40]

# Keep all nonzero signed values by default.
THRESHOLD = 0.0

# Optional filtering by largest absolute unique values.
TOP_N_VALUES = None
INCLUDE_TIES = True

# Overlay appearance.
# Positive = orange, negative = purple.
#
# To make lighter colours easier to see, the palest part of each
# colormap is removed. Increase the *_MIN values to make the light end
# darker/more visible.
POSITIVE_CMAP = "Oranges"
NEGATIVE_CMAP = "Purples"
USE_DARKER_LIGHT_TONES = True
POSITIVE_CMAP_MIN = 0.28
NEGATIVE_CMAP_MIN = 0.28
ALPHA = 0.90

BLACK_BACKGROUND = False
MNI_TEMPLATE_RESOLUTION = 1
MNI_UNDERLAY_DIM = 0.0
MAP_RESAMPLING_INTERPOLATION = "nearest"

# True: each row gets its own symmetric scale.
# False: all rows share one symmetric scale.
INDEPENDENT_ROW_SCALES = True

# Use a shorter, cleaner label and draw it only once for the full figure.
COLORBAR_LABEL = "Standardized directionality index"
SHOW_COLORBAR_LABEL_ON_EACH_ROW = False
FIGURE_LEVEL_COLORBAR_LABEL = True

COLORBAR_WIDTH = 0.32
COLORBAR_LABEL_SIZE = 10
COLORBAR_TICK_SIZE = 9
COLORBAR_TICK_COUNT = 5

FIGURE_WIDTH = 10.5
ROW_HEIGHT = 1.90

LEFT_MARGIN = 0.04
RIGHT_MARGIN = 0.96
TOP_MARGIN = 0.92
BOTTOM_MARGIN = 0.10

ROW_LABEL_SIZE = 10
TITLE_SIZE = 12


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
# HELPERS
# ============================================================

def make_img(data, reference_img):
    out = nib.Nifti1Image(
        np.asarray(data, dtype=np.float32),
        affine=reference_img.affine,
        header=reference_img.header.copy(),
    )
    out.header.set_data_dtype(np.float32)
    out.header["scl_slope"] = 1
    out.header["scl_inter"] = 0
    return out


def format_integer(value):
    """Show legend ticks as integers only."""
    return str(int(round(float(value))))


def clean_signed_values(data):
    return np.nan_to_num(
        data,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )


def filter_top_n_absolute_values(data, top_n=None, include_ties=True):
    clean = clean_signed_values(data)
    magnitudes = np.abs(clean[clean != 0])

    if top_n is None or magnitudes.size == 0:
        return clean

    top_n = int(top_n)

    if top_n <= 0:
        raise ValueError(
            "TOP_N_VALUES must be None or a positive integer."
        )

    unique_magnitudes = np.sort(np.unique(magnitudes))[::-1]
    n_keep = min(top_n, len(unique_magnitudes))

    if include_ties:
        cutoff = unique_magnitudes[n_keep - 1]
        return np.where(np.abs(clean) >= cutoff, clean, 0.0)

    retained = unique_magnitudes[:n_keep]
    return np.where(np.isin(np.abs(clean), retained), clean, 0.0)


def load_background():
    return datasets.load_mni152_template(
        resolution=MNI_TEMPLATE_RESOLUTION
    )


def load_panel_map(path, reference_img):
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Input NIfTI not found:\n  {path}"
        )

    print("\nLoading panel map:", path)

    raw_img = nib.load(str(path))
    raw_data = clean_signed_values(raw_img.get_fdata())

    print("Original shape:", raw_img.shape)
    print("Original voxel size:", raw_img.header.get_zooms()[:3])
    print("Raw positive voxels:", int(np.count_nonzero(raw_data > 0)))
    print("Raw negative voxels:", int(np.count_nonzero(raw_data < 0)))

    resampled_img = image.resample_to_img(
        raw_img,
        reference_img,
        interpolation=MAP_RESAMPLING_INTERPOLATION,
        force_resample=True,
        copy_header=True,
    )

    values = clean_signed_values(
        resampled_img.get_fdata()
    )

    values = filter_top_n_absolute_values(
        values,
        top_n=TOP_N_VALUES,
        include_ties=INCLUDE_TIES,
    )

    if THRESHOLD is not None and THRESHOLD > 0:
        values = np.where(
            np.abs(values) >= THRESHOLD,
            values,
            0.0,
        )

    print("Displayed positive voxels:", int(np.count_nonzero(values > 0)))
    print("Displayed negative voxels:", int(np.count_nonzero(values < 0)))

    return values


def split_signed_values(values):
    positive = np.where(values > 0, values, 0.0)
    negative_magnitude = np.where(values < 0, np.abs(values), 0.0)
    return positive, negative_magnitude


def get_truncated_cmap(cmap_name, minval):
    base = mpl.colormaps[cmap_name]

    if not USE_DARKER_LIGHT_TONES:
        return base

    colors = base(np.linspace(minval, 1.0, 256))
    return LinearSegmentedColormap.from_list(
        f"{cmap_name}_truncated",
        colors,
    )


def build_directionality_cmap():
    neg_cmap = get_truncated_cmap(NEGATIVE_CMAP, NEGATIVE_CMAP_MIN)
    pos_cmap = get_truncated_cmap(POSITIVE_CMAP, POSITIVE_CMAP_MIN)

    return mpl.colors.LinearSegmentedColormap.from_list(
        "purple_white_orange",
        [
            neg_cmap(0.85),
            (1.0, 1.0, 1.0, 1.0),
            pos_cmap(0.85),
        ],
        N=256,
    )


def make_integer_diverging_ticks(vmax, n_ticks=5):
    """
    Make symmetric integer-only ticks. No .5 values are allowed.
    The endpoints are rounded outward to the nearest integer.
    """
    vmax_int = max(int(np.ceil(float(vmax))), 1)

    if vmax_int <= n_ticks - 1:
        positive = np.arange(0, vmax_int + 1, 1, dtype=int)
    else:
        step = max(int(np.ceil(vmax_int / ((n_ticks - 1) / 2))), 1)
        positive = np.arange(0, vmax_int + 1, step, dtype=int)
        if positive[-1] != vmax_int:
            positive = np.append(positive, vmax_int)

    negative = -positive[positive > 0][::-1]
    ticks = np.concatenate((negative, positive)).astype(float)

    if 0.0 not in ticks:
        ticks = np.sort(np.append(ticks, 0.0))

    return ticks, float(vmax_int)


def draw_directionality_colorbar(holder_ax, vmax, show_label=False):
    holder_ax.set_axis_off()

    ticks, vmax_for_scale = make_integer_diverging_ticks(
        vmax,
        n_ticks=COLORBAR_TICK_COUNT,
    )

    colorbar_ax = holder_ax.inset_axes(
        [0.12, 0.08, COLORBAR_WIDTH, 0.84]
    )

    colorbar = ColorbarBase(
        colorbar_ax,
        cmap=build_directionality_cmap(),
        norm=mpl.colors.Normalize(
            vmin=-vmax_for_scale,
            vmax=vmax_for_scale,
        ),
        orientation="vertical",
    )

    colorbar.set_ticks(ticks)
    colorbar.set_ticklabels(
        [format_integer(tick) for tick in ticks]
    )

    colorbar.ax.tick_params(
        labelsize=COLORBAR_TICK_SIZE,
        length=3.5,
        width=0.8,
        pad=3,
    )

    colorbar.outline.set_linewidth(0.8)

    if show_label:
        colorbar.set_label(
            COLORBAR_LABEL,
            rotation=270,
            labelpad=22,
            fontsize=COLORBAR_LABEL_SIZE,
            fontweight="bold",
        )

    return vmax_for_scale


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
    raise ValueError("PANELS is empty. Add at least one input map.")

bg_img = load_background()

print("MNI background shape:", bg_img.shape)
print("MNI background voxel size:", bg_img.header.get_zooms()[:3])

prepared_panels = []

for panel in PANELS:
    signed_values = load_panel_map(
        panel["nii_path"],
        bg_img,
    )

    positive, negative_magnitude = split_signed_values(
        signed_values
    )

    row_max = (
        float(np.max(np.abs(signed_values)))
        if np.count_nonzero(signed_values) > 0
        else 1.0
    )

    prepared_panels.append(
        {
            **panel,
            "positive": positive,
            "negative": negative_magnitude,
            "row_max": row_max,
        }
    )

if not INDEPENDENT_ROW_SCALES:
    common_max = max(panel["row_max"] for panel in prepared_panels)
    for panel in prepared_panels:
        panel["row_max"] = common_max


# ============================================================
# DRAW FIGURE
# ============================================================

n_rows = len(prepared_panels)
figure_height = max(4.5, ROW_HEIGHT * n_rows + 1.10)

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

grid = fig.add_gridspec(
    nrows=n_rows,
    ncols=2,
    width_ratios=[21, 2.2],
    hspace=0.52,
    wspace=0.03,
)

fig.suptitle(
    FIGURE_TITLE,
    x=0.06,
    y=0.975,
    ha="left",
    va="top",
    fontsize=TITLE_SIZE,
)

row_axes = []

for row_index, panel in enumerate(prepared_panels):
    brain_ax = fig.add_subplot(grid[row_index, 0])
    colorbar_holder = fig.add_subplot(grid[row_index, 1])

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

    # Round outward for the plot scale so legend and image match.
    _, vmax_for_scale = make_integer_diverging_ticks(
        panel["row_max"],
        n_ticks=COLORBAR_TICK_COUNT,
    )

    positive_img = make_img(panel["positive"], bg_img)
    negative_img = make_img(panel["negative"], bg_img)

    if np.count_nonzero(panel["negative"]) > 0:
        display.add_overlay(
            negative_img,
            threshold=1e-12,
            cmap=get_truncated_cmap(NEGATIVE_CMAP, NEGATIVE_CMAP_MIN),
            alpha=ALPHA,
            vmin=0.0,
            vmax=vmax_for_scale,
        )

    if np.count_nonzero(panel["positive"]) > 0:
        display.add_overlay(
            positive_img,
            threshold=1e-12,
            cmap=get_truncated_cmap(POSITIVE_CMAP, POSITIVE_CMAP_MIN),
            alpha=ALPHA,
            vmin=0.0,
            vmax=vmax_for_scale,
        )

    draw_directionality_colorbar(
        colorbar_holder,
        panel["row_max"],
        show_label=SHOW_COLORBAR_LABEL_ON_EACH_ROW,
    )

    bbox = brain_ax.get_position()

    fig.text(
        bbox.x0,
        bbox.y1 + 0.006,
        f"{panel['label']} ($N = {panel['N']}$)",
        ha="left",
        va="bottom",
        fontsize=ROW_LABEL_SIZE,
    )

# Add one single figure-level label instead of repeating it on each row.
if FIGURE_LEVEL_COLORBAR_LABEL:
    fig.text(
        0.985,
        0.5,
        COLORBAR_LABEL,
        rotation=270,
        ha="center",
        va="center",
        fontsize=COLORBAR_LABEL_SIZE,
        fontweight="bold",
    )


# ============================================================
# ORIENTATION MARKERS
# ============================================================

fig.canvas.draw()

n_slices = len(CUT_COORDS_Z)

# Middle position: horizontal I <-> S arrow between the top two rows,
# or below the only row if there is just one.
if n_rows >= 2:
    top_box = row_axes[0].get_position()
    second_box = row_axes[1].get_position()

    mid_y = (top_box.y0 + second_box.y1) / 2.0
    mid_x1 = top_box.x0 + 0.39 * top_box.width
    mid_x2 = top_box.x0 + 0.60 * top_box.width
else:
    only_box = row_axes[0].get_position()
    mid_y = only_box.y0 - 0.035
    mid_x1 = only_box.x0 + 0.39 * only_box.width
    mid_x2 = only_box.x0 + 0.60 * only_box.width

add_horizontal_orientation_arrow(
    fig,
    mid_x1,
    mid_x2,
    mid_y,
    "I",
    "S",
)

# Under the very first axial slice of each row, place only L and R labels.
for row_ax in row_axes:
    box = row_ax.get_position()

    first_slice_center_x = box.x0 + box.width * (0.5 / n_slices)
    half_label_span = box.width * (0.17 / n_slices)

    lr_x1 = first_slice_center_x - half_label_span
    lr_x2 = first_slice_center_x + half_label_span
    lr_y = box.y0 - 0.012

    add_horizontal_orientation_labels(
        fig,
        lr_x1,
        lr_x2,
        lr_y,
        "L",
        "R",
    )


# ============================================================
# SAVE OUTPUTS
# ============================================================

png_path = OUT_DIR / f"{OUT_BASENAME}.png"
pdf_path = OUT_DIR / f"{OUT_BASENAME}.pdf"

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

print("Done.")