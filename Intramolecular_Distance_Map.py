# -*- coding: utf-8 -*-
"""
@author: debarati
"""
#
import os
import numpy as np
import pandas as pd
import MDAnalysis as mda
import matplotlib.pyplot as plt
from MDAnalysis.lib.distances import distance_array

# ============================================================
# 1. FILE PATHS
# ============================================================

folder = r"I:\P3F_DNA\set-1"

topology = os.path.join(folder, "dna_set1_1000ns.gro")
trajectory = os.path.join(folder, "dna_set1_0_1000ns_fit.xtc")

# ============================================================
# 2. ANALYSIS PARAMETERS
# ============================================================

t_start_ns = 500
t_end_ns = 1000

stride = 10

resid_start = 1
resid_end = 836

# No distance cutoff

# ============================================================
# 3. OUTPUT FILES
# ============================================================

output_folder = os.path.join(
    folder,
    "Sidechain_COM_Mean_Distance"
)

os.makedirs(output_folder, exist_ok=True)

output_npy = os.path.join(
    output_folder,
    "DNA_Sidechain_COM_Mean_Distance_500-1000ns.npy"
)

output_csv = os.path.join(
    output_folder,
    "DNA_Sidechain_COM_Mean_Distance_500-1000ns.csv"
)

output_resids = os.path.join(
    output_folder,
    "DNA_Sidechain_COM_Residue_Numbers.csv"
)

output_png = os.path.join(
    output_folder,
    "DNA_Sidechain_COM_Mean_Distance_Map_500-1000ns.png"
)

# ============================================================
# 4. LOAD TRAJECTORY
# ============================================================

print("Loading trajectory...")

u = mda.Universe(topology, trajectory)

print("Trajectory loaded successfully.")

protein = u.select_atoms(
    f"protein and resid {resid_start}:{resid_end}"
)

print("Total protein residues:", len(protein.residues))

# ============================================================
# 5. SELECT SIDECHAIN HEAVY ATOMS + GLYCINE CA
# ============================================================

bb = u.select_atoms(
    f"protein and resid {resid_start}:{resid_end} and "
    "((not backbone and not name H* OXT OT1 OT2) "
    "or (resname GLY and name CA))"
)

if len(bb) == 0:
    raise ValueError("No selected atoms found.")

print("Number of selected atoms:", len(bb))

gly_residues = protein.select_atoms(
    "resname GLY and name CA"
).residues

print("Number of glycine residues:", len(gly_residues))

# ============================================================
# 6. PREPARE RESIDUE-WISE COM CALCULATION
# ============================================================

# Sort atoms according to residue index

order = np.argsort(bb.resindices)

bb = bb[order]

atom_resindices = bb.resindices

unique_resindices, starts, counts = np.unique(
    atom_resindices,
    return_index=True,
    return_counts=True
)

n_res = len(unique_resindices)

# Atom masses

masses = bb.masses.astype(np.float64)

if np.any(~np.isfinite(masses)) or np.any(masses <= 0):
    raise ValueError(
        "Some atoms have invalid or zero masses."
    )

# Total selected mass per residue

res_mass = np.add.reduceat(
    masses,
    starts
)

# Actual residue numbers

resids = np.array([
    u.residues[resindex].resid
    for resindex in unique_resindices
])

# Residue names

resnames = np.array([
    u.residues[resindex].resname
    for resindex in unique_resindices
])

# Residue labels: ALA1, GLY2, etc.

residue_labels = [
    f"{name}{resid}"
    for name, resid in zip(resnames, resids)
]

# ============================================================
# 7. CHECK WHETHER ALL 836 RESIDUES ARE INCLUDED
# ============================================================

expected_resids = np.arange(
    resid_start,
    resid_end + 1
)

missing_resids = np.setdiff1d(
    expected_resids,
    resids
)

print("\nResidue information")
print("----------------------------------")
print("Expected residues:", len(expected_resids))
print("Selected residues:", n_res)
print("First residue:", resids[0])
print("Last residue:", resids[-1])
print("Missing residues:", missing_resids)

if not np.array_equal(resids, expected_resids):
    raise ValueError(
        "Selected residues do not match the continuous "
        "residue range 1-836. Check topology and atom selection."
    )

print("All 836 residues successfully included.")

# ============================================================
# 8. DETERMINE FRAME RANGE
# ============================================================

dt_ps = u.trajectory.dt
t0_ps = u.trajectory[0].time

start_ps = t_start_ns * 1000
end_ps = t_end_ns * 1000

f_start = int(
    np.ceil((start_ps - t0_ps) / dt_ps - 1e-8)
)

f_end = int(
    np.floor((end_ps - t0_ps) / dt_ps + 1e-8)
) + 1

f_start = max(0, f_start)

f_end = min(
    len(u.trajectory),
    f_end
)

if f_start >= f_end:
    raise ValueError(
        "Invalid frame range. Check trajectory time."
    )

print("\nAnalysis settings")
print("----------------------------------")
print("Start time:", t_start_ns, "ns")
print("End time:", t_end_ns, "ns")
print("Frame interval:", dt_ps, "ps")
print("Stride:", stride)
print("Sampling interval:", dt_ps * stride, "ps")
print("Start frame:", f_start)
print("End frame (exclusive):", f_end)
print("Distance cutoff: None")

# ============================================================
# 9. INITIALIZE DISTANCE MATRIX
# ============================================================

sum_d = np.zeros(
    (n_res, n_res),
    dtype=np.float64
)

n_used = 0

# ============================================================
# 10. CALCULATE SIDECHAIN COM DISTANCES
# ============================================================

print("\nStarting sidechain COM distance calculation...")

for count, ts in enumerate(
    u.trajectory[f_start:f_end:stride],
    start=1
):

    # Mass-weighted atomic positions

    weighted_positions = (
        bb.positions.astype(np.float64)
        * masses[:, None]
    )

    # Residue-wise sidechain COM
    # For glycine, CA position is used

    coms = (
        np.add.reduceat(
            weighted_positions,
            starts,
            axis=0
        )
        / res_mass[:, None]
    )

    # Pairwise intramolecular COM distances
    # Assumes protein is whole and PBC-corrected

    d = distance_array(
        coms,
        coms,
        box=None
    )

    # Accumulate all distances without cutoff

    sum_d += d

    n_used += 1

    if count % 100 == 0:

        print(
            f"Processed {count} frames | "
            f"Time: {ts.time / 1000:.2f} ns"
        )

if n_used == 0:
    raise ValueError(
        "No trajectory frames were analysed."
    )

print("\nDistance calculation completed.")

# ============================================================
# 11. CALCULATE MEAN DISTANCE
# ============================================================

mean_d = sum_d / n_used

# Diagonal represents self-distance

np.fill_diagonal(
    mean_d,
    0
)

print("Mean distance matrix shape:", mean_d.shape)

# ============================================================
# 12. SAVE NUMPY AND CSV FILES
# ============================================================

# Save NumPy matrix

np.save(
    output_npy,
    mean_d
)

# Save CSV matrix with actual residue numbers

df = pd.DataFrame(
    mean_d,
    index=resids,
    columns=resids
)

df.index.name = "Residue"

df.to_csv(
    output_csv,
    float_format="%.4f"
)

# Save residue identities separately

residue_df = pd.DataFrame({
    "Residue_Number": resids,
    "Residue_Name": resnames,
    "Residue_Label": residue_labels,
    "COM_Representation": [
        "CA" if name == "GLY" else "Sidechain_COM"
        for name in resnames
    ]
})

residue_df.to_csv(
    output_resids,
    index=False
)

print("\nFiles saved:")
print(output_npy)
print(output_csv)
print(output_resids)

# ============================================================
# 13. PRINT SUMMARY
# ============================================================

# Upper triangle excludes diagonal and duplicate pairs

upper_indices = np.triu_indices(
    n_res,
    k=1
)

values = mean_d[upper_indices]

print("\nAnalysis summary")
print("==================================")
print("Frames analysed:", n_used)
print("Residues analysed:", n_res)
print("Residue pairs analysed:", len(values))

print(
    "Minimum mean distance:",
    round(np.min(values), 4),
    "Å"
)

print(
    "Maximum mean distance:",
    round(np.max(values), 4),
    "Å"
)

print(
    "Average mean distance:",
    round(np.mean(values), 4),
    "Å"
)

print(
    "SD of mean distances:",
    round(np.std(values), 4),
    "Å"
)

print("==================================")

