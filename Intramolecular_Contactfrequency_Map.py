# -*- coding: utf-8 -*-
"""
Created on Wed Dec 23 17:05:01 2026

@author: debarati
"""


import os
import numpy as np
import pandas as pd
import MDAnalysis as mda
from MDAnalysis.lib.distances import capped_distance

# =====================================================
# PATHS
# =====================================================
folder = "/home/debarati.mazumder/Gromacs_Analysis_500_1000ns/PAX3-FOXO1-SET1"

gro = os.path.join(folder, "P3F_set1_1000ns.gro")
xtc = os.path.join(folder, "P3F_set1_fit_0_1000ns.xtc")

u = mda.Universe(gro, xtc)

# =====================================================
# ANALYSIS PARAMETERS
# =====================================================
t_start = 500000.0          # ps
t_end = 1000000.0      # ps = 1000 ns
step = 10              # Analyze every 10th trajectory frame
cutoff = 4.5           # Angstroms

# 0 = include all distinct residue pairs, including neighbors.
# Set to 3 to exclude pairs separated by 1-3 sequence positions.
MIN_SEQUENCE_SEPARATION = 0

# =====================================================
# SELECT ALL P3F HEAVY ATOMS: RESIDUES 1-836
# =====================================================
protein = u.select_atoms(
    "protein and not name H* and resid 1:836"
)

residues = protein.residues
n_res = len(residues)
resids = residues.resids

if n_res == 0:
    raise ValueError("No protein residues found. Check the topology and selection.")

print("=" * 60)
print("OVERALL P3F INTRAMOLECULAR CONTACT ANALYSIS")
print("=" * 60)
print("Protein residues selected:", n_res)
print("Protein heavy atoms selected:", len(protein))
print("Distance cutoff:", cutoff, "Angstrom")
print("Sequence separation exclusion:", MIN_SEQUENCE_SEPARATION)

if n_res != 836:
    print(
        "WARNING: The selection contains", n_res,
        "residues rather than 836. Check residue numbering."
    )

# Map every selected heavy atom to its local residue index
residue_index_map = {
    int(res.resindex): i
    for i, res in enumerate(residues)
}

atom_to_residue = np.array([
    residue_index_map[int(idx)]
    for idx in protein.resindices
])

# =====================================================
# SELECT TRAJECTORY FRAMES BY TIME
# =====================================================
dt = u.trajectory.dt

if dt <= 0:
    raise ValueError("Invalid trajectory time step.")

start_frame = max(0, int(np.ceil(t_start / dt)))
end_frame = min(
    u.trajectory.n_frames,
    int(np.floor(t_end / dt)) + 1
)

step_frames = list(range(start_frame, end_frame, step))

if len(step_frames) == 0:
    raise ValueError("No trajectory frames selected.")

print("Trajectory frames:", u.trajectory.n_frames)
print("Analyzing frame indices:", start_frame, "to", step_frames[-1])
print("Frames to analyze:", len(step_frames))

# =====================================================
# CONTACT MAP
# =====================================================
# contact_sum[i,j] = number of analyzed frames in which
# residue i and residue j have at least one heavy-atom
# pair within the distance cutoff.
contact_sum = np.zeros((n_res, n_res), dtype=np.int32)

for count, frame_idx in enumerate(step_frames, start=1):

    ts = u.trajectory[frame_idx]
    box = ts.dimensions

    if box is None or not np.all(np.isfinite(box)) or np.any(box[:3] <= 0):
        raise ValueError(
            f"Invalid periodic box at frame {frame_idx}. "
            "Check the trajectory dimensions."
        )

    # Find heavy-atom pairs within the cutoff.
    # Periodic boundary conditions are applied using box.
    atom_pairs = capped_distance(
        protein.positions,
        protein.positions,
        max_cutoff=cutoff,
        box=box,
        return_distances=False
    )

    if len(atom_pairs) > 0:

        # Convert atom pairs into residue-index pairs
        residue_pairs = np.column_stack((
            atom_to_residue[atom_pairs[:, 0]],
            atom_to_residue[atom_pairs[:, 1]]
        ))

        # Remove same-residue pairs and standardize pair order
        residue_pairs = np.sort(residue_pairs, axis=1)
        residue_pairs = residue_pairs[
            residue_pairs[:, 0] != residue_pairs[:, 1]
        ]

        # Optionally exclude local sequence-neighbor contacts
        if MIN_SEQUENCE_SEPARATION > 0:
            separation = np.abs(
                residue_pairs[:, 1] - residue_pairs[:, 0]
            )
            residue_pairs = residue_pairs[
                separation > MIN_SEQUENCE_SEPARATION
            ]

        # Count each residue pair only once per frame
        # even if multiple atom pairs are within the cutoff.
        if len(residue_pairs) > 0:
            residue_pairs = np.unique(residue_pairs, axis=0)

            i = residue_pairs[:, 0]
            j = residue_pairs[:, 1]

            contact_sum[i, j] += 1
            contact_sum[j, i] += 1

    if count % 100 == 0 or count == len(step_frames):
        print(f"Processed {count}/{len(step_frames)} frames")

# =====================================================
# CONTACT FREQUENCY
# =====================================================
contact_freq = contact_sum.astype(float) / len(step_frames)

# The diagonal remains zero: self-residue contacts are excluded.
np.fill_diagonal(contact_freq, 0.0)

# Unique residue pairs: use upper triangle to avoid double-counting
upper_freq = np.triu(contact_freq, k=1)
upper_sum = np.triu(contact_sum, k=1)

# =====================================================
# TOTAL CONTACT STATISTICS
# =====================================================
# Contact at least once during the analyzed trajectory
ever_contacting = upper_freq > 0

# Contact in at least 50% of sampled frames
persistent_contacting = upper_freq >= 0.50

total_unique_pairs = int(np.count_nonzero(ever_contacting))
total_persistent_pairs = int(np.count_nonzero(persistent_contacting))

# Total number of unique residues that contact another residue
residue_contact_counts = np.count_nonzero(contact_freq > 0, axis=1)
persistent_partner_counts = np.count_nonzero(
    contact_freq >= 0.50, axis=1
)

total_residues_with_contacts = int(
    np.count_nonzero(residue_contact_counts > 0)
)

# Number of residue-pair contact observations over all sampled frames.
# A pair contributes once per frame in which it contacts.
total_pair_frame_contacts = int(np.sum(upper_sum))

mean_pairs_per_frame = total_pair_frame_contacts / len(step_frames)

print("\n" + "=" * 60)
print("OVERALL CONTACT RESULTS")
print("=" * 60)
print("Frames analyzed:", len(step_frames))
print("Unique P3F residues forming contacts:",
      total_residues_with_contacts)
print("Unique residue-residue pairs contacting at least once:",
      total_unique_pairs)
print("Persistent residue-residue pairs (>=50% frames):",
      total_persistent_pairs)
print("Total pair-frame contact observations:",
      total_pair_frame_contacts)
print(f"Mean contacting residue pairs per sampled frame: "
      f"{mean_pairs_per_frame:.2f}")

# =====================================================
# SAVE CONTACT MAP
# =====================================================
np.save(
    os.path.join(folder, "contact_map_OVERALL_1_836.npy"),
    contact_freq
)

pd.DataFrame(contact_freq).to_csv(
    os.path.join(folder, "contact_map_OVERALL_1_836.csv"),
    index=False,
    header=False
)

pd.DataFrame({"resid": resids}).to_csv(
    os.path.join(folder, "contact_map_OVERALL_1_836_resids.csv"),
    index=False
)

# =====================================================
# RESIDUE-WISE DETAILS
# =====================================================
residue_details = pd.DataFrame({
    "Residue": resids,
    "Distinct_Contacting_Residues": residue_contact_counts,
    "Persistent_Contacting_Residues_ge_50pct": persistent_partner_counts
})

residue_details.to_csv(
    os.path.join(folder, "P3F_1_836_residue_contact_details.csv"),
    index=False
)

print("\nResidue-wise contact details saved.")

# =====================================================
# SAVE EVERY UNIQUE CONTACTING RESIDUE PAIR
# =====================================================
pair_i, pair_j = np.where(np.triu(contact_freq > 0, k=1))

pair_details = pd.DataFrame({
    "Residue_1": resids[pair_i],
    "Residue_2": resids[pair_j],
    "Contact_Frequency": contact_freq[pair_i, pair_j],
    "Contact_Percentage": 100.0 * contact_freq[pair_i, pair_j],
    "Persistent_ge_50pct": contact_freq[pair_i, pair_j] >= 0.50
})

pair_details = pair_details.sort_values(
    "Contact_Frequency", ascending=False
)

pair_details.to_csv(
    os.path.join(folder, "P3F_1_836_contact_pair_details.csv"),
    index=False
)

print("Contact-pair details saved.")
print("\nAll analyses completed.")
