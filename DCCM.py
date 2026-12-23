# -*- coding: utf-8 -*-
"""
Created on Wed Dec 23 17:32:43 2026

@author: debarati
"""

import MDAnalysis as mda
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import os

# =====================================================
# 1. FILE PATHS
# =====================================================

folder = r"I:\P3F_DNA\set-1"

gro = os.path.join(folder, "dna_set1_1000ns.gro")
xtc = os.path.join(folder, "dna_set1_0_1000ns_fit.xtc")

prefix = "Full_DCCM_P3F_DNA_SET1"

STRIDE = 10

# =====================================================
# 2. LOAD TRAJECTORY
# =====================================================

print("Loading trajectory...", flush=True)

u = mda.Universe(gro, xtc)

# =====================================================
# 3. SELECT PROTEIN CA ATOMS
# =====================================================

selection = "protein and resid 1:836 and name CA"

atoms = u.select_atoms(selection)

n = len(atoms)

print("Selected CA atoms:", n)

if not np.array_equal(atoms.resids, np.arange(1, 837)):
    raise ValueError(
        "Unexpected CA atom count or residue numbering."
    )

# =====================================================
# 4. EXTRACT COORDINATES
# =====================================================
# Entire trajectory without time restriction

print("\nExtracting coordinates...", flush=True)

n_frames = len(range(0, len(u.trajectory), STRIDE))

if n_frames < 2:
    raise ValueError("Insufficient trajectory frames.")

coords = np.empty(
    (n_frames, n, 3),
    dtype=np.float64
)

times_ns = np.empty(n_frames, dtype=np.float64)

for i, ts in enumerate(u.trajectory[::STRIDE]):

    coords[i] = atoms.positions
    times_ns[i] = ts.time / 1000.0

    if (i + 1) % 1000 == 0:
        print(
            f"Processed {i + 1}/{n_frames} frames",
            flush=True
        )

if not np.all(np.isfinite(coords)):
    raise ValueError("Invalid coordinates detected.")

print("Coordinate array shape:", coords.shape)
print("Frames analyzed:", n_frames)
print("Start time (ns):", times_ns[0])
print("End time (ns):", times_ns[-1])

# =====================================================
# 5. CALCULATE POSITIONAL FLUCTUATIONS
# =====================================================

print("\nCalculating fluctuations...", flush=True)

# Time-averaged coordinates
mean_pos = np.mean(coords, axis=0)

# Subtract mean coordinates
coords -= mean_pos

fluctuations = coords

# =====================================================
# 6. COMPUTE DCCM
# =====================================================

print("\nComputing DCCM...", flush=True)

# Mean dot product of positional fluctuation vectors

numerator = np.einsum(
    "tik,tjk->ij",
    fluctuations,
    fluctuations,
    optimize=True
) / n_frames

# Mean-square positional fluctuations

msf = np.diag(numerator).copy()

# Normalization factor

denominator = np.sqrt(
    np.outer(msf, msf)
)

# Calculate normalized cross-correlation

dccm = np.divide(
    numerator,
    denominator,
    out=np.full((n, n), np.nan),
    where=denominator > 0
)

# Correct minor floating-point deviations

dccm = np.clip(dccm, -1.0, 1.0)

print("DCCM complete.", flush=True)

# =====================================================
# 7. VALIDATE DCCM
# =====================================================

print("\n" + "=" * 60)
print("DCCM VALIDATION")
print("=" * 60)

print("Matrix shape:", dccm.shape)

print("Minimum correlation:", np.nanmin(dccm))

print("Maximum correlation:", np.nanmax(dccm))

print(
    "Symmetric matrix:",
    np.allclose(dccm, dccm.T, equal_nan=True)
)

print(
    "Diagonal equals 1:",
    np.allclose(np.diag(dccm)[msf > 0], 1.0)
)

print(
    "Zero-fluctuation residues:",
    np.count_nonzero(msf <= 0)
)

# =====================================================
# 8. SAVE DCCM MATRIX
# =====================================================

csv_file = os.path.join(
    folder,
    f"{prefix}.csv"
)

npy_file = os.path.join(
    folder,
    f"{prefix}.npy"
)

np.savetxt(
    csv_file,
    dccm,
    delimiter=",",
    fmt="%.8f"
)

np.save(
    npy_file,
    dccm
)

print("DCCM matrix saved.")

# =====================================================
# 9. SAVE RESIDUE LABELS
# =====================================================

residue_df = pd.DataFrame({

    "Matrix_Index": np.arange(n),

    "Residue_ID": atoms.resids,

    "Residue_Name": atoms.resnames,

    "Residue_Label": [
        f"{rn}{ri}"
        for rn, ri in zip(
            atoms.resnames,
            atoms.resids
        )
    ]

})

residue_df.to_csv(
    os.path.join(
        folder,
        f"{prefix}_residue_labels.csv"
    ),
    index=False
)

# =====================================================
# 10. SAVE ANALYSIS SUMMARY
# =====================================================

# Upper triangle excludes self-correlations
# and duplicate residue pairs

upper = dccm[np.triu_indices(n, k=1)]

summary = {

    "Start_Time_ns": times_ns[0],

    "End_Time_ns": times_ns[-1],

    "Frames_Analyzed": n_frames,

    "Stride": STRIDE,

    "Selected_CA_Atoms": n,

    "Unique_Residue_Pairs": n * (n - 1) // 2,

    "Valid_Residue_Pairs": np.count_nonzero(
        np.isfinite(upper)
    ),

    "Mean_Pairwise_Correlation": np.nanmean(upper),

    "Minimum_Correlation": np.nanmin(upper),

    "Maximum_Correlation": np.nanmax(upper),

    "Positive_Pairs": np.sum(upper > 0),

    "Negative_Pairs": np.sum(upper < 0),

    "Strong_Positive_Pairs": np.sum(upper >= 0.5),

    "Strong_Negative_Pairs": np.sum(upper <= -0.5)

}

pd.DataFrame([summary]).to_csv(
    os.path.join(
        folder,
        f"{prefix}_summary.csv"
    ),
    index=False
)

print("Analysis summary saved.")

# =====================================================
# 11. PLOT STYLE
# =====================================================

plt.rcParams.update({

    "figure.facecolor": "white",
    "axes.facecolor": "white",

    "font.family": "Times New Roman",
    "font.weight": "bold",

    "axes.labelweight": "bold",
    "axes.labelsize": 20,
    "axes.titlesize": 22,

    "xtick.labelsize": 18,
    "ytick.labelsize": 18,

    "axes.linewidth": 2.2,

    "xtick.direction": "out",
    "ytick.direction": "out",

    "xtick.major.size": 8,
    "ytick.major.size": 8,

    "xtick.major.width": 1.8,
    "ytick.major.width": 1.8

})

# =====================================================
# 12. PLOT DCCM
# =====================================================

print("\nGenerating figure...", flush=True)

fig, ax = plt.subplots(figsize=(10, 8))

im = ax.imshow(

    dccm,

    cmap="RdYlBu_r",

    vmin=-1,
    vmax=1,

    origin="lower",

    interpolation="nearest",

    extent=[0.5, 836.5, 0.5, 836.5]

)

ax.set_xlabel(
    "Residue number",
    fontweight="bold"
)

ax.set_ylabel(
    "Residue number",
    fontweight="bold"
)

ax.set_xticks([1, 200, 400, 600, 836])
ax.set_yticks([1, 200, 400, 600, 836])

for spine in ax.spines.values():

    spine.set_visible(True)
    spine.set_linewidth(2.2)

ax.tick_params(
    direction="out",
    length=8,
    width=1.8
)

for label in (
    ax.get_xticklabels() +
    ax.get_yticklabels()
):

    label.set_fontweight("bold")

# =====================================================
# 13. COLORBAR
# =====================================================

cbar = fig.colorbar(

    im,

    ax=ax,

    ticks=[-1, -0.5, 0, 0.5, 1]

)

cbar.set_label(

    "Correlation",

    fontsize=18,

    fontweight="bold"

)

for label in cbar.ax.get_yticklabels():

    label.set_fontweight("bold")

cbar.outline.set_linewidth(2)

plt.tight_layout()

# =====================================================
# 14. SAVE FIGURES
# =====================================================

png_file = os.path.join(
    folder,
    f"{prefix}.png"
)

pdf_file = os.path.join(
    folder,
    f"{prefix}.pdf"
)

fig.savefig(
    png_file,
    dpi=600,
    bbox_inches="tight"
)

fig.savefig(
    pdf_file,
    bbox_inches="tight"
)

plt.close(fig)

print("Figures saved successfully.")

# =====================================================
# 15. FINAL SUMMARY
# =====================================================

print("\n" + "=" * 60)
print("DCCM ANALYSIS COMPLETED SUCCESSFULLY")
print("=" * 60)

print("Output directory:", folder)

print("\nSaved files:")

print(f"1. {prefix}.csv")
print(f"2. {prefix}.npy")
print(f"3. {prefix}_residue_labels.csv")
print(f"4. {prefix}_summary.csv")
print(f"5. {prefix}.png")
print(f"6. {prefix}.pdf")