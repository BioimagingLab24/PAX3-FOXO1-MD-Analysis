# -*- coding: utf-8 -*-
"""
Created on Tue Apr 14 20:00:54 2026

@author: debarati
"""

import MDAnalysis as mda
from MDAnalysis.lib.distances import distance_array
import numpy as np
import pandas as pd
import os

folder = r"I:\P3F_DNA\set-1"
gro = os.path.join(folder, "dna_set1_1000ns.gro")
xtc = os.path.join(folder, "dna_set1_0_1000ns_fit.xtc")
u = mda.Universe(gro, xtc)

t_start = 500000   # 500 ns, in ps
t_end   = 1000000  # 1000 ns, in ps

# ==============================
# CONVERT TIME WINDOW TO FRAME INDICES
# ==============================
dt = u.trajectory.dt
start_frame = int(round(t_start / dt))
end_frame   = min(int(round(t_end / dt)) + 1, u.trajectory.n_frames)
stride      = 10

frame_indices = range(start_frame, end_frame, stride)
n_used = len(frame_indices)
print(f"Using {n_used} frames from {t_start/1000} ns to {t_end/1000} ns")

# sanity check
print("Window start time (ps):", u.trajectory[start_frame].time)
print("Window end time (ps):", u.trajectory[end_frame - 1].time)

# ==============================
# SELECTIONS
# ==============================
cation_atoms = u.select_atoms("resname LYS ARG")
aromatic_residues = u.select_atoms("resname PHE TYR TRP or nucleic").residues
ring_atoms = {res: res.atoms.select_atoms("not name H*") for res in aromatic_residues}

cutoff = 5.0
results = []

# ==============================
# LOOP — only the 500-1000 ns window, PBC-aware
# ==============================
for frame_idx in frame_indices:
    ts = u.trajectory[frame_idx]
    frame = ts.frame
    cat_pos = cation_atoms.positions
    box = ts.dimensions

    frame_pairs = set()
    for res, atoms in ring_atoms.items():
        center = atoms.center_of_mass().reshape(1, 3)
        dists = distance_array(cat_pos, center, box=box).flatten()

        for i, d in enumerate(dists):
            if d <= cutoff:
                atom = cation_atoms[i]
                pair = (f"{atom.resname}{atom.resid}", f"{res.resname}{res.resid}")
                frame_pairs.add(pair)

    for pair in frame_pairs:
        resname = pair[1][:2]
        results.append({
            "frame": frame,
            "time_ns": ts.time / 1000,
            "cation_res": pair[0],
            "aromatic_res": pair[1],
            "type": "DNA" if resname in ["DA", "DT", "DG", "DC"] else "Protein"
        })

# ==============================
# SAVE
# ==============================
df = pd.DataFrame(results)
df.to_csv(
    r"D:\Gromacs_Analysis\cation_pi_P3F_DNA.csv",
    index=False
)

# ==============================
# OCCUPANCY
# ==============================
occ = (
    df.groupby(["cation_res", "aromatic_res", "type"])
    .frame.nunique() / n_used * 100
).reset_index()
occ.columns = ["cation_res", "aromatic_res", "type", "occupancy_%"]

occ.to_csv(
    r"D:\Gromacs_Analysis\cation_pi_occupancyp3f.csv",
    index=False
)