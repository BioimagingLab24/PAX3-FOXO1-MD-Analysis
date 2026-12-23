# -*- coding: utf-8 -*-
"""
Created on Wed Dec 23 17:27:51 2026

@author: debarati
"""

import os
import numpy as np
import MDAnalysis as mda
from MDAnalysis.analysis.dssp import DSSP

# ==============================
# PATH
# ==============================
folder = "/home/debarati.mazumder/Gromacs_Analysis_500_1000ns/PAX3-FOXO1-SET1"
gro = os.path.join(folder, "P3F_set1_1000ns.gro")
xtc = os.path.join(folder, "P3F_set1_fit_0_1000ns.xtc")

u = mda.Universe(gro, xtc)

# ==============================
# TIME WINDOW (0-1000 ns, in ps) - match what you used before
# ==============================
t_start = 0
t_end   = 1000000

dt = u.trajectory.dt
start_frame = int(round(t_start / dt))
end_frame   = min(int(round(t_end / dt)) + 1, u.trajectory.n_frames)

print("Analyzing frames " + str(start_frame) + " to " + str(end_frame - 1))

step = 10

# ==============================
# SELECT PROTEIN, FILTER BAD RESIDUES (same as before)
# ==============================
protein_all = u.select_atoms("protein")
backbone_names = {"N", "CA", "C", "O"}
good_resids = []

for res in protein_all.residues:
    names = set(res.atoms.names)
    if backbone_names.issubset(names):
        good_resids.append(res.resid)

protein = u.select_atoms("protein and resid " + " ".join(map(str, good_resids)))
print("Total protein residues after filtering: " + str(len(protein.residues)))

# ==============================
# RUN DSSP
# ==============================
dssp_run = DSSP(protein).run(
    start=start_frame,
    stop=end_frame,
    step=step,
    verbose=True
)

ss_codes = dssp_run.results.dssp
resids = protein.residues.resids
times_ns = np.array([u.trajectory[i].time / 1000 for i in range(start_frame, end_frame, step)])

print("Matrix shape (frames, residues):", ss_codes.shape)
print("Unique DSSP codes found:", np.unique(ss_codes))

# ==============================
# SAVE RAW MATRIX
# ==============================
np.savez_compressed(
    os.path.join(folder, "dssp_raw_matrix.npz"),
    ss_codes=ss_codes,
    resids=resids,
    times_ns=times_ns
)

print("Saved: dssp_raw_matrix.npz")