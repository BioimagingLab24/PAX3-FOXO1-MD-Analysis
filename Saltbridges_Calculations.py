# -*- coding: utf-8 -*-
"""
Created on Wed Dec 23 14:31:36 2026

@author: debarati
"""
import MDAnalysis as mda
import numpy as np
import pandas as pd
from MDAnalysis.analysis.distances import distance_array
import os

# ----------------------------
# Load structure and trajectory
# ----------------------------
folder = r"I:\P3F_DNA\set-1"
gro = os.path.join(folder, "dna_set1_1000ns.gro")
xtc = os.path.join(folder, "dna_set1_0_1000ns_fit.xtc")
u = mda.Universe(gro, xtc)

t_start = 500000   # 500 ns, in ps
t_end   = 1000000  # 1000 ns, in ps

# ----------------------------
# Convert time window to frame indices (direct access, no wasted scanning)
# ----------------------------
dt = u.trajectory.dt  # ps per frame
start_frame = int(round(t_start / dt))
end_frame   = int(round(t_end / dt)) + 1
end_frame   = min(end_frame, u.trajectory.n_frames)

frame_indices = range(start_frame, end_frame)   # add a stride here (e.g. step=10) if you want to subsample
n_frames = len(frame_indices)
print(f"Analyzing {n_frames} frames from {t_start/1000} ns to {t_end/1000} ns")

# ----------------------------
# Whole protein salt bridges
# ----------------------------
acidic = u.select_atoms(
    "protein and ((resname ASP and name OD1 OD2) or "
    "(resname GLU and name OE1 OE2))"
)
basic = u.select_atoms(
    "protein and ((resname ARG and name NH1 NH2) or "
    "(resname LYS and name NZ) or "
    "(resname HIS and name ND1 NE2))"
)

cutoff = 4.0
time = []
saltbridge_counts = []
pair_frames = {}

# ----------------------------
# Loop through only the 500-1000 ns frames
# ----------------------------
for frame_idx in frame_indices:
    ts = u.trajectory[frame_idx]

    dist = distance_array(acidic.positions, basic.positions, box=ts.dimensions)  # PBC-aware
    pairs = np.where(dist < cutoff)

    residue_pairs = set()
    for i, j in zip(*pairs):
        res1_name = acidic[i].resname
        res1_id = acidic[i].resid
        res2_name = basic[j].resname
        res2_id = basic[j].resid
        pair = tuple(sorted((f"{res1_name}{res1_id}", f"{res2_name}{res2_id}")))
        residue_pairs.add(pair)

    saltbridge_counts.append(len(residue_pairs))
    time.append(ts.time / 1000)

    for pair in residue_pairs:
        pair_frames[pair] = pair_frames.get(pair, 0) + 1

# ----------------------------
# Save time evolution CSV
# ----------------------------
df_time = pd.DataFrame({"Time_ns": time, "Salt_Bridges": saltbridge_counts})
df_time.to_csv(
    r"D:\Gromacs_Analysis\saltbridge.csv",
    index=False
)

# ----------------------------
# Residue details
# ----------------------------
pairs_data = []
for pair, count in pair_frames.items():
    occ = 100 * count / n_frames   # now correctly uses filtered frame count
    pairs_data.append([f"{pair[0]}-{pair[1]}", count, occ])

df_pairs = pd.DataFrame(pairs_data, columns=["Salt_Bridge", "Frames_Present", "Occupancy_%"])
df_pairs = df_pairs.sort_values("Occupancy_%", ascending=False)
print(df_pairs)
df_pairs.to_csv(
    r"D:\Gromacs_Analysis\P3F_DNA.csv",
    index=False
)

#%% Region_wise.

import os
import MDAnalysis as mda
import numpy as np
import pandas as pd
from MDAnalysis.analysis.distances import distance_array

# ----------------------------
# LOAD
# ----------------------------
folder = r"I:\P3F_DNA\set-1"
gro = os.path.join(folder, "dna_set1_1000ns.gro")
xtc = os.path.join(folder, "dna_set1_0_1000ns_fit.xtc")
u = mda.Universe(gro, xtc)

u = mda.Universe(gro, xtc)

t_start = 500000   # 500 ns, ps
t_end   = 1000000  # 1000 ns, ps

# ----------------------------
# CONVERT TIME WINDOW -> FRAME INDICES
# ----------------------------
dt = u.trajectory.dt
start_frame = int(round(t_start / dt))
end_frame   = min(int(round(t_end / dt)) + 1, u.trajectory.n_frames)

frame_indices = range(start_frame, end_frame)   # add step=N here if you want to subsample
n_frames = len(frame_indices)

print(f"Analyzing {n_frames} frames")
print("Window start (ps):", u.trajectory[start_frame].time)
print("Window end (ps):", u.trajectory[end_frame - 1].time)

# ----------------------------
# SELECTION
# ----------------------------
acidic = u.select_atoms(
    "(resid 1:276) and ((resname ASP and name OD1 OD2) or (resname GLU and name OE1 OE2))"
)
basic = u.select_atoms(
    "(resid 1:276) and ((resname ARG and name NH1 NH2) or (resname LYS and name NZ) or (resname HIS and name ND1 NE2))"
)
cutoff = 4.0

# ----------------------------
# STORAGE
# ----------------------------
time = []
saltbridge_counts = []
pair_frames = {}

# ----------------------------
# LOOP — only 500-1000 ns
# ----------------------------
for frame_idx in frame_indices:
    ts = u.trajectory[frame_idx]
    dist = distance_array(acidic.positions, basic.positions, box=ts.dimensions)
    pairs = np.where(dist < cutoff)

    residue_pairs = set()
    for i, j in zip(*pairs):
        res1_name = acidic[i].resname
        res1_id   = acidic[i].resid
        res2_name = basic[j].resname
        res2_id   = basic[j].resid
        pair = tuple(sorted((f"{res1_name}{res1_id}", f"{res2_name}{res2_id}")))
        residue_pairs.add(pair)

    saltbridge_counts.append(len(residue_pairs))
    time.append(ts.time / 1000)

    for pair in residue_pairs:
        pair_frames[pair] = pair_frames.get(pair, 0) + 1

# ----------------------------
# SAVE TIME SERIES
# ----------------------------
df_time = pd.DataFrame({"Time_ns": time, "Salt_Bridges": saltbridge_counts})
df_time.to_csv(
    r"D:\Gromacs_Analysis\Saltbridges_Interaction\1-us-Saltbridges\saltbridge_P3F-DNA.csv",
    index=False
)

# ----------------------------
# OCCUPANCY TABLE
# ----------------------------
pairs_data = []
for pair, count in pair_frames.items():
    occ = 100 * count / n_frames
    pairs_data.append([f"{pair[0]}-{pair[1]}", count, occ])

df_pairs = pd.DataFrame(pairs_data, columns=["Salt_Bridge", "Frames_Present", "Occupancy_%"])
df_pairs = df_pairs.sort_values("Occupancy_%", ascending=False)

print(df_pairs.head(10))
df_pairs.to_csv(
    r"D:\Gromacs_Analysis\Saltbridges_Interaction\1-us-Saltbridges\saltbridge_residue.csv",
    index=False
)
#%% 

#Intermolecular protein-DNA salt bridge analysis


import os
import MDAnalysis as mda
import numpy as np
import pandas as pd

from MDAnalysis.lib.distances import distance_array

# ============================================================
# 1. FILE PATHS
# ============================================================

folder = r"I:\P3F_DNA\set-1"

gro = os.path.join(
    folder,
    "dna_set1_1000ns.gro"
)

xtc = os.path.join(
    folder,
    "dna_set1_0_1000ns_fit.xtc"
)

output_folder = (
    r"D:\Gromacs_Analysis\Saltbridges_Interaction"
    r"\1-us-Saltbridges\Intermolecular"
)

os.makedirs(output_folder, exist_ok=True)

prefix = "P3F_DNA_set1_500_1000ns"

# ============================================================
# 2. LOAD TRAJECTORY
# ============================================================

print("Loading trajectory...")

u = mda.Universe(gro, xtc)

print("Trajectory loaded successfully.")

# ============================================================
# 3. ANALYSIS PARAMETERS
# ============================================================

t_start = 500000     # 500 ns, ps
t_end = 1000000      # 1000 ns, ps

stride = 1

cutoff = 4.0        # Angstrom

# False: whole, PBC-corrected protein-DNA complex
# True: coordinates compatible with periodic box

use_pbc = False

# ============================================================
# 4. CONVERT TIME WINDOW TO FRAME INDICES
# ============================================================

dt = u.trajectory.dt
t0 = u.trajectory[0].time

start_frame = max(
    0,
    int(np.ceil((t_start - t0) / dt - 1e-8))
)

end_frame = min(
    int(np.floor((t_end - t0) / dt + 1e-8)) + 1,
    u.trajectory.n_frames
)

frame_indices = range(
    start_frame,
    end_frame,
    stride
)

n_frames = len(frame_indices)

if n_frames == 0:
    raise ValueError("No frames found in the selected time window.")

print("\nAnalysis settings")
print("------------------------------------")

print("Frames to analyse:", n_frames)
print("Frame interval:", dt, "ps")
print("Stride:", stride)
print("Sampling interval:", dt * stride, "ps")

print(
    "Window start:",
    u.trajectory[frame_indices[0]].time / 1000,
    "ns"
)

print(
    "Window end:",
    u.trajectory[frame_indices[-1]].time / 1000,
    "ns"
)

print("Distance cutoff:", cutoff, "Å")

# ============================================================
# 5. SELECT POSITIVELY CHARGED PROTEIN ATOMS
# ============================================================

basic = u.select_atoms(
    "(protein and resid 1:836) and "
    "((resname ARG and name NH1 NH2) or "
    "(resname LYS and name NZ))"
)

# ============================================================
# 6. SELECT NEGATIVELY CHARGED DNA PHOSPHATE ATOMS
# ============================================================

dna = u.select_atoms(
    "(resname DA DT DG DC) and "
    "(name OP1 OP2 O1P O2P)"
)

print("\nAtom selection")
print("------------------------------------")

print("Basic protein atoms:", len(basic))
print("Basic protein residues:", len(basic.residues))

print("DNA phosphate atoms:", len(dna))
print("DNA residues selected:", len(dna.residues))

print("DNA atom names:", np.unique(dna.names))

if len(basic) == 0:
    raise ValueError("No basic protein atoms selected.")

if len(dna) == 0:
    raise ValueError("No DNA phosphate atoms selected.")

# ============================================================
# 7. PREPARE RESIDUE LABELS
# ============================================================

protein_labels = [
    f"{atom.resname}{atom.resid}"
    for atom in basic
]

dna_labels = [
    f"{atom.resname}{atom.resid}"
    for atom in dna
]

# Unique residue indices prevent merging residues
# with identical residue numbers on different DNA strands.

protein_indices = basic.resindices
dna_indices = dna.resindices

protein_label_map = dict(
    zip(protein_indices, protein_labels)
)

dna_label_map = dict(
    zip(dna_indices, dna_labels)
)

# ============================================================
# 8. INITIALIZE STORAGE
# ============================================================

time = []

saltbridge_counts = []

pair_frames = {}

# ============================================================
# 9. SALT BRIDGE CALCULATION
# ============================================================

print("\nStarting intermolecular salt bridge analysis...")

for count, ts in enumerate(
    u.trajectory[start_frame:end_frame:stride],
    start=1
):

    # PBC treatment

    box = ts.dimensions if use_pbc else None

    # Calculate protein-DNA atom distances

    dist = distance_array(
        basic.positions,
        dna.positions,
        box=box
    )

    # Identify atom pairs below 4 Angstrom

    pairs = np.where(dist < cutoff)

    # Unique residue-level salt bridges

    residue_pairs = set()

    for i, j in zip(*pairs):

        pair = (
            protein_indices[i],
            dna_indices[j]
        )

        residue_pairs.add(pair)

    # Store frame-wise salt bridge counts

    saltbridge_counts.append(
        len(residue_pairs)
    )

    time.append(ts.time / 1000)

    # Count frames containing each residue pair

    for pair in residue_pairs:

        pair_frames[pair] = (
            pair_frames.get(pair, 0) + 1
        )

    # Progress

    if count % 100 == 0:

        print(
            f"Processed {count}/{n_frames} frames | "
            f"Time: {ts.time / 1000:.2f} ns | "
            f"Salt bridges: {len(residue_pairs)}"
        )

# ============================================================
# 10. SAVE TIME EVOLUTION CSV
# ============================================================

df_time = pd.DataFrame({

    "Time_ns": time,

    "Salt_Bridges": saltbridge_counts

})

output_time = os.path.join(

    output_folder,

    f"saltbridge_INTER_{prefix}.csv"

)

df_time.to_csv(
    output_time,
    index=False
)

# ============================================================
# 11. CALCULATE RESIDUE-PAIR OCCUPANCY
# ============================================================

n_used = len(time)

occupancy_data = []

for pair, frames in pair_frames.items():

    prot_index, dna_index = pair

    prot_res = protein_label_map[prot_index]
    dna_res = dna_label_map[dna_index]

    occ = (frames / n_used) * 100

    occupancy_data.append([

        prot_res,

        dna_res,

        prot_index,

        dna_index,

        f"{prot_res}-{dna_res}",

        frames,

        occ

    ])

df_occ = pd.DataFrame(

    occupancy_data,

    columns=[

        "Protein_Residue",

        "DNA_Residue",

        "Protein_Resindex",

        "DNA_Resindex",

        "Salt_Bridge",

        "Frames_Present",

        "Occupancy_%"

    ]

)

df_occ = df_occ.sort_values(

    "Occupancy_%",

    ascending=False

)

output_occ = os.path.join(

    output_folder,

    f"saltbridge_occupancy_INTER_{prefix}.csv"

)

df_occ.to_csv(
    output_occ,
    index=False
)

# ============================================================
# 12. SUMMARY STATISTICS
# ============================================================

counts = np.asarray(
    saltbridge_counts,
    dtype=float
)

print("\nAnalysis summary")
print("====================================")

print("Frames analysed:", n_used)

print(
    "Mean salt bridges:",
    round(np.mean(counts), 4)
)

print(
    "SD of salt bridges:",
    round(np.std(counts), 4)
)

print(
    "Minimum salt bridges:",
    int(np.min(counts))
)

print(
    "Maximum salt bridges:",
    int(np.max(counts))
)

print(
    "Total unique protein-DNA salt bridges:",
    len(df_occ)
)

print(
    "Salt bridges with occupancy >= 50%:",
    len(df_occ[df_occ["Occupancy_%"] >= 50])
)

print(
    "Salt bridges with occupancy >= 90%:",
    len(df_occ[df_occ["Occupancy_%"] >= 90])
)

print("====================================")

# ============================================================
# 13. VALIDATE OCCUPANCY
# ============================================================

mean_from_occupancy = (
    df_occ["Occupancy_%"].sum() / 100
)

print("\nValidation")

print(
    "Mean from time series:",
    np.mean(counts)
)

print(
    "Mean from occupancy:",
    mean_from_occupancy
)

print(
    "Validation passed:",
    np.isclose(
        np.mean(counts),
        mean_from_occupancy
    )
)

# ============================================================
# 14. PRINT TOP SALT BRIDGES
# ============================================================

print("\nTop 10 protein-DNA salt bridges:")

print(
    df_occ.head(10).to_string(index=False)
)

print("\nFiles saved:")

print(output_time)
print(output_occ)

print("\nAnalysis completed successfully.")