# -*- coding: utf-8 -*-
"""
Created on Wed Dec 23 17:08:26 2026

@author: debar
"""

import os
import numpy as np
import pandas as pd
import MDAnalysis as mda
from MDAnalysis.analysis import pca, align

# ==============================
# PATH
# ==============================
folder = "/home/debarati.mazumder/Gromacs_Analysis_500_1000ns/PAX3-FOXO1-SET1"
gro = os.path.join(folder, "P3F_set1_1000ns.gro")
xtc = os.path.join(folder, "P3F_set1_fit_0_1000ns.xtc")

u = mda.Universe(gro, xtc)

# ==============================
# TIME WINDOW (in ps)
# ==============================
t_start = 500000
t_end   = 1000000

dt = u.trajectory.dt
start_frame = int(round(t_start / dt))
end_frame   = min(int(round(t_end / dt)) + 1, u.trajectory.n_frames)

print("Analyzing frames " + str(start_frame) + " to " + str(end_frame - 1))
print("Window start time (ps):", u.trajectory[start_frame].time)
print("Window end time (ps):", u.trajectory[end_frame - 1].time)

step = 10

# ==============================
# SELECT ATOMS FOR PCA (backbone Calpha is standard)
# ==============================
select_str = "protein and name CA"
selection = u.select_atoms(select_str)
print("Number of CA atoms used for PCA:", len(selection))

# ==============================
# ALIGN TRAJECTORY FIRST (PCA requires removing translation/rotation)
# ==============================
print("Aligning trajectory to first frame (backbone)...")
aligner = align.AlignTraj(
    u, u, select=select_str,
    in_memory=True
).run(start=start_frame, stop=end_frame, step=step)

# ==============================
# RUN PCA
# ==============================
print("Running PCA...")
pca_analysis = pca.PCA(
    u, select=select_str,
    align=False,   # already aligned above
    mean=None
).run(start=start_frame, stop=end_frame, step=step, verbose=True)

# ==============================
# VARIANCE EXPLAINED
# ==============================
cumulated_variance = pca_analysis.cumulated_variance
n_pcs_90 = np.searchsorted(cumulated_variance, 0.90) + 1
print(f"Number of PCs explaining 90% of variance: {n_pcs_90}")

df_variance = pd.DataFrame({
    "PC": np.arange(1, len(pca_analysis.variance) + 1),
    "Eigenvalue": pca_analysis.variance,
    "Variance_%": pca_analysis.variance / pca_analysis.variance.sum() * 100,
    "Cumulative_Variance_%": cumulated_variance * 100
})
df_variance.to_csv(os.path.join(folder, "pca_variance.csv"), index=False)

# ==============================
# ==============================
# PROJECT TRAJECTORY ONTO TOP PCs (e.g. PC1, PC2, PC3)
# ==============================
n_pcs_to_project = 3
transformed = pca_analysis.transform(
    selection,
    n_components=n_pcs_to_project,
    start=start_frame,
    stop=end_frame,
    step=step
)

times_ns = [u.trajectory[i].time / 1000 for i in range(start_frame, end_frame, step)]

print("Transformed shape:", transformed.shape)
print("times_ns length:", len(times_ns))

df_projection = pd.DataFrame(
    transformed,
    columns=[f"PC{i+1}" for i in range(n_pcs_to_project)]
)
df_projection.insert(0, "Time_ns", times_ns)
df_projection.to_csv(os.path.join(folder, "pca_projection.csv"), index=False)
# ==============================
# SAVE THE FIRST PC's MOTION AS A TRAJECTORY (optional, for visualization)
# Extreme structures along PC1 - useful for animating the dominant motion
# ==============================
pc1 = pca_analysis.p_components[:, 0]
trans1 = transformed[:, 0]
# ==============================
# Residue contribution to PC1
# ==============================

print("Calculating residue contributions to PC1...")

# PC1 eigenvector
pc1 = pca_analysis.p_components[:, 0]

# reshape into (N residues, 3 coordinates)
pc1_xyz = pc1.reshape(len(selection), 3)

# magnitude of each residue vector
contribution = np.linalg.norm(pc1_xyz, axis=1)

# normalize to percentage
contribution_percent = contribution / contribution.sum() * 100

df = pd.DataFrame({
    "Residue": selection.resids,
    "ResidueName": selection.resnames,
    "Contribution": contribution,
    "Contribution_%": contribution_percent
})

df.to_csv(
    os.path.join(folder, "PC1_residue_contribution.csv"),
    index=False
)

print("Saved: PC1_residue_contribution.csv")

print("Done. Files written:")
print(" - pca_variance.csv          (eigenvalues, % variance per PC)")
print(" - pca_projection.csv        (frame-by-frame projection onto PC1-3)")
#%%
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from scipy.ndimage import gaussian_filter
from scipy import ndimage
from scipy.optimize import curve_fit
import pandas as pd
import os

# =====================================================
# PUBLICATION STYLE
# =====================================================

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9,
    "axes.linewidth": 2.0,
    "axes.labelsize": 12,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.labelweight": "bold",
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 2.0,
    "ytick.major.width": 2.0,
    "xtick.major.size": 8,
    "ytick.major.size": 8,
    "xtick.major.pad": 6,
    "ytick.major.pad": 6,
    "legend.fontsize": 10,
    "legend.frameon": False,
    "savefig.dpi": 600,
    "figure.dpi": 150,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})

OUTPUT_FORMATS = ["png", "pdf"]

# =====================================================
# LOAD PCA COORDINATES
# =====================================================

folder = r"D:\Gromacs_Analysis\PCA"

df = pd.read_csv(
    os.path.join(folder, "pca_projection(P1E).csv")
)

print(df.columns.tolist())

if "System" in df.columns:

    print(df["System"].unique())

    system_to_use = "Protein_only"

    df = df[
        df["System"] == system_to_use
    ].reset_index(drop=True)

    print(
        f"Using {len(df)} frames from system: {system_to_use}"
    )

PC1 = df["PC1"].values
PC2 = df["PC2"].values

n_frames = len(PC1)

PC_combined = np.sqrt(PC1**2 + PC2**2)

# =====================================================
# BUILD FREE ENERGY LANDSCAPE
# =====================================================

H, xedges, yedges = np.histogram2d(
    PC1,
    PC2,
    bins=150,
    density=True
)

H[H <= 0] = np.nan

kT = 2.494

F = -kT * np.log(H)

F -= np.nanmin(F)

F = gaussian_filter(
    np.nan_to_num(F, nan=np.nanmax(F)),
    sigma=1
)

x = 0.5 * (xedges[:-1] + xedges[1:])
y = 0.5 * (yedges[:-1] + yedges[1:])

# =====================================================
# DEFINE BASINS
# =====================================================

energy_cutoff = 5.0

F_plot_for_labeling = F.T

low_energy_mask = (
    F_plot_for_labeling <= energy_cutoff
)

labeled_array, num_basins_found = ndimage.label(
    low_energy_mask
)

print(
    f"Connected low-energy regions found "
    f"(cutoff={energy_cutoff} kJ/mol): {num_basins_found}"
)

# =====================================================
# CUTOFF SENSITIVITY CHECK
# =====================================================

print("\nCutoff sensitivity check:")

for cutoff_test in [2, 3, 4, 5, 6]:

    mask_test = F.T <= cutoff_test

    _, n_test = ndimage.label(mask_test)

    print(
        f"cutoff={cutoff_test} kJ/mol -> "
        f"{n_test} connected regions"
    )

# =====================================================
# FIND MINIMUM ENERGY OF EACH BASIN
# =====================================================

basins = []

for label_id in range(1, num_basins_found + 1):

    ys, xs = np.where(
        labeled_array == label_id
    )

    region_energies = F_plot_for_labeling[
        ys, xs
    ]

    min_idx = np.argmin(region_energies)

    min_energy = region_energies[min_idx]

    min_pc1 = x[xs[min_idx]]

    min_pc2 = y[ys[min_idx]]

    basins.append(
        (
            min_energy,
            min_pc1,
            min_pc2,
            label_id
        )
    )

basins.sort(key=lambda b: b[0])

print("\nAll distinct basins found:\n")

for n, b in enumerate(basins):

    print(
        f"Basin {n+1:2d} "
        f"Energy={b[0]:6.2f} "
        f"PC1={b[1]:8.3f} "
        f"PC2={b[2]:8.3f}"
    )

if len(basins) == 0:
    raise ValueError(
        "No basins found. Check the energy cutoff."
    )

# =====================================================
# ASSIGN EVERY FRAME TO A BASIN
# =====================================================

N_CANDIDATES = len(basins)

basin_centers = np.array([
    (b[1], b[2]) for b in basins
])

basin_energies = np.array([
    b[0] for b in basins
])

basin_label_ids = np.array([
    b[3] for b in basins
])

x_bin_idx = np.clip(
    np.digitize(PC1, x) - 1,
    0,
    len(x) - 1
)

y_bin_idx = np.clip(
    np.digitize(PC2, y) - 1,
    0,
    len(y) - 1
)

frame_region_label = labeled_array[
    y_bin_idx,
    x_bin_idx
]

label_to_basin_idx = {
    lbl: i
    for i, lbl in enumerate(basin_label_ids)
}

assigned_basin = np.array([
    label_to_basin_idx.get(lbl, -1)
    for lbl in frame_region_label
])

frames_outside = np.sum(
    assigned_basin == -1
)

total_frames = len(PC1)

populations = np.array([
    np.mean(assigned_basin == b)
    for b in range(N_CANDIDATES)
])

print(
    f"\nFrames outside all basins "
    f"(> {energy_cutoff} kJ/mol): "
    f"{frames_outside} "
    f"({100*frames_outside/total_frames:.2f}%)"
)

# =====================================================
# SELECT BASINS WITH MEANINGFUL POPULATION
# =====================================================

min_population_pct = 2.0

candidate_idx = np.where(
    populations * 100 >= min_population_pct
)[0]

candidate_idx = candidate_idx[
    np.argsort(basin_energies[candidate_idx])
]

if len(candidate_idx) == 0:

    print(
        f"WARNING: no basins passed population >= "
        f"{min_population_pct}% - falling back to top 4 by energy."
    )

    candidate_idx = np.argsort(
        basin_energies
    )[:4]

top3_idx = candidate_idx

top_n = len(top3_idx)

print(
    f"\nAutomatically selected {top_n} basins "
    f"(population >= {min_population_pct}%):\n"
)

for rank, b in enumerate(top3_idx):

    print(
        f"Rank {rank+1} "
        f"Energy={basin_energies[b]:6.2f} "
        f"Population={populations[b]*100:6.2f}% "
        f"PC1={basin_centers[b,0]:8.3f} "
        f"PC2={basin_centers[b,1]:8.3f}"
    )

# =====================================================
# PLOT 2D FREE ENERGY LANDSCAPE
# =====================================================

X, Y = np.meshgrid(x, y)

F_plot = F.T

fig_fel, ax_fel = plt.subplots(
    figsize=(6, 5)
)

max_level = 12

levels = np.arange(
    0,
    max_level + 1,
    1
)

F_capped = np.clip(
    F_plot,
    0,
    max_level + 5
)

c = ax_fel.contourf(
    X,
    Y,
    F_capped,
    levels=levels,
    cmap="jet",
    extend="max"
)

ax_fel.contour(
    X,
    Y,
    F_capped,
    levels=levels,
    colors="black",
    linewidths=0.3
)

# Basin labels and population

for rank, b in enumerate(top3_idx):

    ax_fel.annotate(
        f"B{rank+1}\n{populations[b]*100:.1f}%",
        xy=(
            basin_centers[b, 0],
            basin_centers[b, 1]
        ),
        color="white",
        fontsize=11,
        fontweight="bold",
        ha="center",
        va="center",
        bbox=dict(
            boxstyle="round,pad=0.25",
            facecolor="black",
            alpha=0.65,
            edgecolor="none"
        )
    )

# Axis labels

ax_fel.set_xlabel(
    "Principal Component 1",
    fontsize=14,
    fontweight="bold",
    fontname="Times New Roman"
)

ax_fel.set_ylabel(
    "Principal Component 2",
    fontsize=14,
    fontweight="bold",
    fontname="Times New Roman"
)

# Colorbar

cbar_fel = fig_fel.colorbar(
    c,
    ax=ax_fel,
    ticks=np.arange(0, max_level + 4, 4)
)

cbar_fel.set_label(
    "Free Energy (kJ/mol)",
    fontsize=12,
    fontweight="bold",
    fontname="Times New Roman"
)

# =====================================================
# FULL BOX + OUTWARD TICKS FOR FEL
# =====================================================

for spine in ax_fel.spines.values():

    spine.set_visible(True)

    spine.set_linewidth(2.5)

    spine.set_color("black")

ax_fel.tick_params(
    axis="both",
    which="major",
    direction="out",
    bottom=True,
    left=True,
    top=False,
    right=False,
    length=8,
    width=2.2,
    colors="black",
    pad=6
)

ax_fel.xaxis.set_ticks_position("bottom")

ax_fel.yaxis.set_ticks_position("left")

for label in (
    ax_fel.get_xticklabels()
    + ax_fel.get_yticklabels()
):

    label.set_fontweight("bold")

    label.set_fontname("Times New Roman")

    label.set_fontsize(11)

# Colorbar tick formatting

cbar_fel.ax.tick_params(
    direction="out",
    length=6,
    width=1.8
)

for label in cbar_fel.ax.get_yticklabels():

    label.set_fontname("Times New Roman")

    label.set_fontweight("bold")

# Prevent clipping

fig_fel.subplots_adjust(
    left=0.17,
    bottom=0.16,
    right=0.88,
    top=0.96
)

# Display FEL

plt.show()

# =====================================================
# GAUSSIAN FIT FUNCTION
# =====================================================

def gaussian(x, A, mu, sigma):

    return A * np.exp(
        -((x - mu)**2) / (2 * sigma**2)
    )

# =====================================================
# BUILD COMBINED-COORDINATE HISTOGRAMS
# =====================================================

base_colors = [
    "#3182BD",
    "#E6550D",
    "#31A354",
    "#756BB1",
    "#E7298A",
    "#66A61E",
    "#A6761D"
]

colors = [
    base_colors[i % len(base_colors)]
    for i in range(top_n)
]

N_BINS = 60

bin_edges = np.linspace(
    PC_combined.min(),
    PC_combined.max(),
    N_BINS + 1
)

bin_centers = 0.5 * (
    bin_edges[:-1] + bin_edges[1:]
)

bin_width = bin_edges[1] - bin_edges[0]

fig, ax = plt.subplots(
    figsize=(2.6, 2.1)
)

count_curves = {}

fit_curves = {}

x_fit = np.linspace(
    PC_combined.min(),
    PC_combined.max(),
    400
)

# =====================================================
# HISTOGRAM + GAUSSIAN FIT
# =====================================================

for rank, b in enumerate(top3_idx):

    mask = assigned_basin == b

    n_pts = np.sum(mask)

    counts, _ = np.histogram(
        PC_combined[mask],
        bins=bin_edges
    )

    count_curves[b] = counts

    label_hist = f"B{rank+1}"

    offset = (
        (rank - (top_n-1)/2)
        * bin_width * 0.12
    )

    ax.bar(
        bin_centers + offset,
        counts,
        width=bin_width * 0.50,
        color=colors[rank % len(colors)],
        alpha=0.60,
        label=label_hist,
        edgecolor="black",
        linewidth=0.3
    )

    if n_pts > 3 and np.max(counts) > 0:

        p0 = [
            np.max(counts),
            PC_combined[mask].mean(),
            PC_combined[mask].std() or 1.0
        ]

        try:

            popt, _ = curve_fit(
                gaussian,
                bin_centers,
                counts,
                p0=p0,
                maxfev=10000
            )

            fit_curves[b] = popt

            fit_y = gaussian(
                x_fit,
                *popt
            )

            ax.plot(
                x_fit,
                fit_y,
                color=colors[rank % len(colors)],
                lw=1.4,
                linestyle="--"
            )

        except RuntimeError:

            print(
                f"Warning: Gaussian fit failed "
                f"for Basin {rank+1}."
            )

    else:

        print(
            f"Warning: Basin {rank+1} "
            f"has too few frames ({n_pts}) to fit."
        )

# =====================================================
# HISTOGRAM AXIS LABELS
# =====================================================

ax.set_xlabel(
    r"$\sqrt{PC1^2+PC2^2}$",
    fontsize=12,
    fontweight="bold",
    fontname="Times New Roman",
    labelpad=4
)

ax.set_ylabel(
    "Count",
    fontsize=12,
    fontweight="bold",
    fontname="Times New Roman",
    labelpad=4
)

ax.locator_params(
    axis="x",
    nbins=4
)

ax.locator_params(
    axis="y",
    nbins=4
)

# =====================================================
# FULL BOX + OUTWARD TICKS FOR HISTOGRAM
# =====================================================

for spine in ax.spines.values():

    spine.set_visible(True)

    spine.set_linewidth(2.5)

    spine.set_color("black")

ax.tick_params(
    axis="both",
    which="major",
    direction="out",
    bottom=True,
    left=True,
    top=False,
    right=False,
    length=8,
    width=2.2,
    colors="black",
    pad=6
)

ax.xaxis.set_ticks_position("bottom")

ax.yaxis.set_ticks_position("left")

for label in (
    ax.get_xticklabels()
    + ax.get_yticklabels()
):

    label.set_fontweight("bold")

    label.set_fontname("Times New Roman")

    label.set_fontsize(10)

# =====================================================
# LEGEND
# =====================================================

ax.legend(
    fontsize=8,
    frameon=False,
    loc="upper right",
    handlelength=0.8,
    handletextpad=0.35,
    borderaxespad=0.15,
    labelspacing=0.15,
    ncol=1
)

# Prevent outward tick clipping

fig.subplots_adjust(
    left=0.23,
    bottom=0.23,
    right=0.96,
    top=0.96
)

# Display histogram

plt.show()

# =====================================================
# REPORT GAUSSIAN FIT PARAMETERS
# =====================================================

print("\nGaussian fit parameters (A, mu, sigma):\n")

for rank, b in enumerate(top3_idx):

    if b in fit_curves:

        A, mu, sigma = fit_curves[b]

        print(
            f"Basin {rank+1} "
            f"A={A:8.2f} "
            f"mu={mu:8.3f} "
            f"sigma={abs(sigma):8.3f} "
            f"Population={populations[b]*100:6.2f}%"
        )

# =====================================================
# OUTPUT: DAT ARRAYS
# =====================================================

out_cols = [bin_centers]

header_parts = [
    "PC_combined_bin_center"
]

for rank, b in enumerate(top3_idx):

    out_cols.append(
        count_curves[b]
    )

    header_parts.append(
        f"Basin{rank+1}_count"
    )

fit_out_cols = [x_fit]

fit_header_parts = [
    "PC_combined_fit_x"
]

for rank, b in enumerate(top3_idx):

    if b in fit_curves:

        fit_out_cols.append(
            gaussian(
                x_fit,
                *fit_curves[b]
            )
        )

        fit_header_parts.append(
            f"Basin{rank+1}_gaussian_fit"
        )

# =====================================================
# SAVE OUTPUT DATA
# =====================================================

np.savetxt(
    os.path.join(
        folder,
        "PCA_Basin_Histogram.dat"
    ),
    np.column_stack(out_cols),
    header="\t".join(header_parts),
    fmt="%.6f",
    delimiter="\t"
)

np.savetxt(
    os.path.join(
        folder,
        "PCA_Basin_Gaussian_Fits.dat"
    ),
    np.column_stack(fit_out_cols),
    header="\t".join(fit_header_parts),
    fmt="%.6f",
    delimiter="\t"
)

print("\nOutput data saved successfully.")
