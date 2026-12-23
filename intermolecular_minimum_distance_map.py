# -*- coding: utf-8 -*-
"""
Created on Wed Dec 23 17:02:30 2026

@author: debarati
"""


import os
import numpy as np
import pandas as pd
import MDAnalysis as mda
from MDAnalysis.analysis.distances import distance_array

# =====================================================
# PATHS
# =====================================================
folder = (
    "/home/debarati.mazumder/"
    "Gromacs_Analysis_500_1000ns/PAX3-FOXO1-DNA-SET1"
)

gro = os.path.join(folder, "dna_set1_1000ns.gro")
xtc = os.path.join(folder, "dna_set1_0_1000ns_fit.xtc")

u = mda.Universe(gro, xtc)

# =====================================================
# TIME WINDOW: 500-1000 ns
# =====================================================
t_start = 500000.0       # ps
t_end = 1000000.0        # ps
step = 10                # Every 10th trajectory frame

dt = u.trajectory.dt

if dt <= 0:
    raise ValueError("Invalid trajectory time step.")

start_frame = max(0, int(np.ceil(t_start / dt)))
end_frame = min(
    u.trajectory.n_frames,
    int(np.floor(t_end / dt)) + 1
)

if start_frame >= end_frame:
    raise ValueError("No frames available in the requested time window.")

step_frames = list(range(start_frame, end_frame, step))
n_frames_target = len(step_frames)

if n_frames_target == 0:
    raise ValueError("No trajectory frames selected.")

print("=" * 60)
print("OVERALL P3F-DNA DISTANCE AND PERSISTENCE ANALYSIS")
print("=" * 60)
print("Trajectory frames:", u.trajectory.n_frames)
print("Analyzing frame indices:", start_frame, "to", step_frames[-1])
print("Start time (ps):", u.trajectory[start_frame].time)
print("End time (ps):", u.trajectory[step_frames[-1]].time)
print("Frames to analyze:", n_frames_target)

cutoff = 4.5   # Angstroms

# =====================================================
# DNA SELECTION
# =====================================================
dna_all = u.select_atoms("nucleic and not name H*")
dna_residues = dna_all.residues

n_dna_res = len(dna_residues)
dna_resids = dna_residues.resids
dna_resnames = dna_residues.resnames

dna_labels = [
    str(resname) for resname in dna_resnames
]

dna_atom_groups = [
    res.atoms.select_atoms("not name H*")
    for res in dna_residues
]

if n_dna_res == 0:
    raise ValueError(
        "No DNA residues selected. Check the nucleic selection."
    )

print("\nDNA residues:", n_dna_res)
print("DNA residue types:", dna_labels)

# =====================================================
# SELECT ALL PROTEIN RESIDUES: 1-836
# =====================================================
protein = u.select_atoms(
    "protein and resid 1:836 and not name H*"
)

protein_residues = protein.residues
n_prot_res = len(protein_residues)

if n_prot_res == 0:
    raise ValueError("No protein residues selected.")

protein_resids = protein_residues.resids
protein_resnames = protein_residues.resnames

protein_labels = [
    f"{rn}{ri}"
    for rn, ri in zip(protein_resnames, protein_resids)
]

protein_atom_groups = [
    res.atoms.select_atoms("not name H*")
    for res in protein_residues
]

print("\nProtein residues selected:", n_prot_res)
print("Protein heavy atoms:", len(protein))

if n_prot_res != 836:
    print(
        "WARNING: The selected protein has",
        n_prot_res,
        "residues, not 836. Check residue numbering."
    )

# =====================================================
# DISTANCE MATRICES
# Rows = protein residues
# Columns = sampled trajectory frames
# =====================================================
min_dist_matrix = np.full(
    (n_prot_res, n_frames_target),
    np.nan,
    dtype=np.float32
)

closest_dna_idx_matrix = np.full(
    (n_prot_res, n_frames_target),
    -1,
    dtype=np.int32
)

# =====================================================
# CALCULATE MINIMUM DISTANCE TO DNA
# =====================================================
for f_idx, frame in enumerate(step_frames):

    ts = u.trajectory[frame]
    box = ts.dimensions

    if (
        box is None
        or not np.all(np.isfinite(box))
        or np.any(box[:3] <= 0)
    ):
        raise ValueError(
            f"Invalid periodic box at trajectory frame {frame}."
        )

    dna_positions_per_res = [
        ag.positions for ag in dna_atom_groups
    ]

    for i, protein_atoms in enumerate(protein_atom_groups):

        prot_pos = protein_atoms.positions

        min_dists_per_dna_res = np.empty(
            n_dna_res, dtype=np.float32
        )

        for k, dna_pos in enumerate(dna_positions_per_res):

            if len(prot_pos) == 0 or len(dna_pos) == 0:
                min_dists_per_dna_res[k] = np.inf
                continue

            distances = distance_array(
                prot_pos,
                dna_pos,
                box=box
            )

            min_dists_per_dna_res[k] = np.min(distances)

        closest_idx = int(np.argmin(min_dists_per_dna_res))
        closest_dist = min_dists_per_dna_res[closest_idx]

        if np.isfinite(closest_dist):
            min_dist_matrix[i, f_idx] = closest_dist
            closest_dna_idx_matrix[i, f_idx] = closest_idx

    if (f_idx + 1) % 50 == 0 or f_idx + 1 == n_frames_target:
        print(
            f"Processed {f_idx + 1}/{n_frames_target} frames"
        )

# =====================================================
# TRAJECTORY TIMES
# =====================================================
times_ns = np.array([
    u.trajectory[frame].time / 1000.0
    for frame in step_frames
])

# =====================================================
# CONTACT PERSISTENCE
# =====================================================
within_cutoff = min_dist_matrix <= cutoff

valid_frames_per_residue = np.sum(
    np.isfinite(min_dist_matrix), axis=1
)

contact_frame_counts = np.sum(
    within_cutoff, axis=1
)

persistence_pct = np.divide(
    100.0 * contact_frame_counts,
    valid_frames_per_residue,
    out=np.zeros(n_prot_res, dtype=float),
    where=valid_frames_per_residue > 0
)

mean_min_dist = np.full(n_prot_res, np.nan)
minimum_min_dist = np.full(n_prot_res, np.nan)

for i in range(n_prot_res):

    valid_distances = min_dist_matrix[
        i, np.isfinite(min_dist_matrix[i])
    ]

    if len(valid_distances) > 0:
        mean_min_dist[i] = np.mean(valid_distances)
        minimum_min_dist[i] = np.min(valid_distances)

# =====================================================
# MOST COMMON DNA BASE TYPE DURING CONTACT FRAMES
# =====================================================
most_common_base = []
base_consistency_pct = []

for i in range(n_prot_res):

    contact_mask = (
        within_cutoff[i, :]
        & (closest_dna_idx_matrix[i, :] >= 0)
    )

    contact_indices = closest_dna_idx_matrix[
        i, contact_mask
    ]

    if len(contact_indices) == 0:
        most_common_base.append("None")
        base_consistency_pct.append(0.0)
        continue

    contact_base_types = [
        dna_labels[idx] for idx in contact_indices
    ]

    values, counts = np.unique(
        contact_base_types,
        return_counts=True
    )

    top_idx = int(np.argmax(counts))

    most_common_base.append(values[top_idx])

    base_consistency_pct.append(
        100.0 * counts[top_idx] / len(contact_base_types)
    )

# =====================================================
# RESIDUE-WISE SUMMARY
# =====================================================
df_summary = pd.DataFrame({
    "Residue": protein_labels,
    "Residue_ID": protein_resids,
    "Residue_Name": protein_resnames,
    "Persistence_%": persistence_pct,
    "Contact_Frames": contact_frame_counts,
    "Valid_Frames": valid_frames_per_residue,
    "Mean_MinDist_A": mean_min_dist,
    "Min_MinDist_A": minimum_min_dist,
    "Most_Common_DNA_Base": most_common_base,
    "Base_Consistency_%": base_consistency_pct
})

df_summary = df_summary.sort_values(
    "Persistence_%",
    ascending=False
)

summary_file = os.path.join(
    folder,
    "OVERALL_P3F_DNA_persistence_summary_500_1000ns.csv"
)

df_summary.to_csv(summary_file, index=False)

# =====================================================
# OVERALL STATISTICS
# =====================================================
residues_with_contacts = int(
    np.sum(contact_frame_counts > 0)
)

residues_persistent_50 = int(
    np.sum(persistence_pct >= 50.0)
)

print("\n" + "=" * 60)
print("OVERALL RESULTS")
print("=" * 60)

print("Total protein residues analyzed:", n_prot_res)
print("DNA residues analyzed:", n_dna_res)
print("Frames analyzed:", n_frames_target)

print(
    f"Protein residues contacting DNA at least once "
    f"(within {cutoff} A):",
    residues_with_contacts
)

print(
    "Protein residues with contact persistence >= 50%:",
    residues_persistent_50
)

print("\nTop 20 residues by DNA-contact persistence:")
print(df_summary.head(20).to_string(index=False))

# =====================================================
# SAVE FULL TIME-RESOLVED MATRICES
# =====================================================
npz_file = os.path.join(
    folder,
    "OVERALL_P3F_DNA_distance_over_time_500_1000ns.npz"
)

np.savez_compressed(
    npz_file,
    min_dist_matrix=min_dist_matrix,
    closest_dna_idx_matrix=closest_dna_idx_matrix,
    dna_labels=np.array(dna_labels),
    dna_resids=dna_resids,
    protein_resids=protein_resids,
    protein_resnames=protein_resnames,
    protein_labels=np.array(protein_labels),
    times_ns=times_ns,
    cutoff_A=np.array(cutoff)
)

print("\nSaved files:")
print(summary_file)
print(npz_file)

print("\nOverall P3F-DNA analysis completed.")
