# -*- coding: utf-8 -*-
"""
Created on Wed Dec 23 16:23:14 2026

@author: debarati
"""


import os
import warnings
import datetime
import numpy as np
import pandas as pd
import MDAnalysis as mda
from MDAnalysis.lib.distances import calc_angles
from MDAnalysis.analysis.hydrogenbonds.hbond_analysis import HydrogenBondAnalysis


# ============================================================
# USER SETTINGS
# ============================================================

BASE_DIR = (
    "/home/debarati.mazumder/.cache/Gromacs_Analysis_500_1000ns/"
    "PAX3-FOXO1-DNA-SET1"
)

# This TPR already matches the XTC (protein + DNA, same atom order).
TPR_FILE = os.path.join(BASE_DIR, "P3F_DNA_only.tpr")
XTC_FILE = os.path.join(BASE_DIR, "dna_set1_0_1000ns_fit.xtc")

OUT_DIR = os.path.join(BASE_DIR, "Intramolecular_HBond_Analysis")

BEGIN_NS = 500.0
END_NS = 1000.0

DBD_START, DBD_END = 1, 276
LCD_START, LCD_END = 277, 836

DA_CUTOFF_A = 3.5
DHA_ANGLE_CUTOFF = 150.0

FRAME_STEP = 1

# Explicit CHARMM-name selections (do NOT rely on MDAnalysis guessing, which
# needs H mass ~1 and charges; fails e.g. with hydrogen mass repartitioning).
HYDROGENS_SEL = "protein and name H*"
DONORS_SEL = (
    "protein and (name N NE NH1 NH2 NZ ND1 ND2 NE1 NE2 OG OG1 OH)"
)
ACCEPTORS_SEL = "protein and (name O* or name ND1 NE2)"

# GROMACS-style angle criterion: H-D-A angle (measured at the DONOR) <= 30 deg.
# Applied in addition to the MDAnalysis D-H-A >= 150 deg criterion.
APPLY_GMX_ANGLE_FILTER = True
GMX_HDA_ANGLE_MAX = 30.0

BOUNDARY_WINDOW = 1


# ============================================================
# XVG WRITER
# ============================================================

def write_xvg(path, title, time_ns, columns, legends,
              xlabel="Time (ns)", ylabel="Number of H-bonds"):
    """
    Write a Grace/GROMACS-style .xvg file.
    columns : list of 1D arrays (same length as time_ns)
    legends : list of legend strings, one per column
    """
    with open(path, "w") as f:
        f.write("# This file was created by P3F_intramolecular_hbond_xvg.py\n")
        f.write(f"# Created: {datetime.datetime.now():%Y-%m-%d %H:%M:%S}\n")
        f.write(f"# H-bond criteria: D-A <= {DA_CUTOFF_A / 10:.2f} nm, "
                f"D-H-A >= {DHA_ANGLE_CUTOFF:.0f} deg, "
                f"H-D-A <= {GMX_HDA_ANGLE_MAX:.0f} deg (filter={APPLY_GMX_ANGLE_FILTER}), "
                f"boundary window={BOUNDARY_WINDOW}\n")
        f.write(f"# Window: {BEGIN_NS:.1f}-{END_NS:.1f} ns, stride {FRAME_STEP}\n")
        f.write(f'@    title "{title}"\n')
        f.write(f'@    xaxis  label "{xlabel}"\n')
        f.write(f'@    yaxis  label "{ylabel}"\n')
        f.write("@TYPE xy\n")
        f.write("@ view 0.15, 0.15, 0.75, 0.85\n")
        f.write("@ legend on\n")
        f.write("@ legend box on\n")
        f.write("@ legend loctype view\n")
        f.write("@ legend 0.78, 0.8\n")
        f.write("@ legend length 2\n")
        for i, leg in enumerate(legends):
            f.write(f'@ s{i} legend "{leg}"\n')
        for k in range(len(time_ns)):
            row = f"{time_ns[k]:12.4f}"
            for col in columns:
                row += f"{int(col[k]):10d}"
            f.write(row + "\n")
    print(f"  wrote {path}")


# ============================================================
# ANALYSIS
# ============================================================

def domain_of(resid):
    if DBD_START <= resid <= DBD_END:
        return "DBD"
    if LCD_START <= resid <= LCD_END:
        return "LCD"
    return None


def run_analysis():
    os.makedirs(OUT_DIR, exist_ok=True)

    for path in (TPR_FILE, XTC_FILE):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Required file not found: {path}")

    print("\nLoading TPR and XTC...")
    u = mda.Universe(TPR_FILE, XTC_FILE)

    print(f"TPR atoms: {len(u.atoms)}")
    print(f"XTC atoms: {u.trajectory.n_atoms}")

    if len(u.atoms) != u.trajectory.n_atoms:
        raise ValueError(
            "TPR/XTC atom-count mismatch. The reduced TPR does not match "
            "the XTC. Confirm that the XTC was generated from the same "
            "protein+DNA atom group and atom order."
        )

    protein = u.select_atoms("protein")
    dna = u.select_atoms("nucleic")
    print(f"Protein atoms: {len(protein)}")
    print(f"DNA atoms: {len(dna)}")

    if len(protein) == 0:
        raise RuntimeError("Protein selection is empty.")
    if len(dna) == 0:
        warnings.warn("The 'nucleic' selection is empty in the reduced TPR.")

    protein_resids = np.unique(protein.resids)
    print(f"Protein residue range: {protein_resids.min()}-{protein_resids.max()}")

    if protein_resids.min() > DBD_START or protein_resids.max() < LCD_END:
        raise ValueError(
            "Protein residue numbering does not cover 1-836 as expected."
        )

    # Frame selection by timestamp (MDAnalysis time is ps)
    selected_frames, selected_times_ns = [], []
    for ts in u.trajectory:
        time_ns = float(ts.time) / 1000.0
        if BEGIN_NS <= time_ns <= END_NS:
            selected_frames.append(int(ts.frame))
            selected_times_ns.append(time_ns)

    selected_frames = np.asarray(selected_frames, dtype=int)
    selected_times_ns = np.asarray(selected_times_ns, dtype=float)

    if len(selected_frames) == 0:
        raise ValueError(f"No frames between {BEGIN_NS} and {END_NS} ns.")

    selected_frames = selected_frames[::FRAME_STEP]
    selected_times_ns = selected_times_ns[::FRAME_STEP]

    print("\nAnalysis window:")
    print(f"First time: {selected_times_ns[0]:.3f} ns")
    print(f"Last time: {selected_times_ns[-1]:.3f} ns")
    print(f"Analyzed frames: {len(selected_frames)}")
    print(f"Frame stride: {FRAME_STEP}")

    frame_to_time = {int(f): float(t)
                     for f, t in zip(selected_frames, selected_times_ns)}

    print("\nRunning MDAnalysis HydrogenBondAnalysis...")
    # Diagnostics: show what the selections capture
    hyd = u.select_atoms(HYDROGENS_SEL)
    don = u.select_atoms(DONORS_SEL)
    acc = u.select_atoms(ACCEPTORS_SEL)
    print(f"Hydrogens selected: {len(hyd)}")
    print(f"Donor heavy atoms selected: {len(don)}")
    print(f"Acceptor atoms selected: {len(acc)}")
    if len(hyd) > 0:
        print(f"Hydrogen masses (unique): {np.unique(np.round(hyd.masses, 3))}")
    if len(hyd) == 0 or len(don) == 0 or len(acc) == 0:
        raise RuntimeError(
            "Empty donor/hydrogen/acceptor selection. Check atom names "
            "(print u.select_atoms('protein').names[:50])."
        )

    hba = HydrogenBondAnalysis(
        universe=u,
        donors_sel=DONORS_SEL,
        hydrogens_sel=HYDROGENS_SEL,
        acceptors_sel=ACCEPTORS_SEL,
        d_a_cutoff=DA_CUTOFF_A,
        d_h_a_angle_cutoff=DHA_ANGLE_CUTOFF
    )
    hba.run(
        start=int(selected_frames[0]),
        stop=int(selected_frames[-1]) + 1,
        step=FRAME_STEP,
        verbose=True
    )

    hbonds = np.asarray(hba.results.hbonds)
    if hbonds.size == 0:
        raise RuntimeError("No hydrogen bonds detected.")
    hbonds = hbonds.reshape((-1, 6))
    n_raw = len(hbonds)

    # --------------------------------------------------------
    # GROMACS-style filter: H-D-A angle at the donor <= 30 deg
    # (PBC-aware via calc_angles with the frame box)
    # --------------------------------------------------------
    if APPLY_GMX_ANGLE_FILTER:
        print("\nApplying GROMACS-style H-D-A <= "
              f"{GMX_HDA_ANGLE_MAX:.0f} deg filter...")
        keep = np.zeros(len(hbonds), dtype=bool)
        frames_col = hbonds[:, 0].astype(int)
        for frame in np.unique(frames_col):
            idx = np.where(frames_col == frame)[0]
            ts = u.trajectory[int(frame)]
            box = ts.dimensions
            d = hbonds[idx, 1].astype(int)
            h = hbonds[idx, 2].astype(int)
            a = hbonds[idx, 3].astype(int)
            ang = np.degrees(calc_angles(
                u.atoms.positions[h], u.atoms.positions[d],
                u.atoms.positions[a], box=box))
            keep[idx] = ang <= GMX_HDA_ANGLE_MAX
        hbonds = hbonds[keep]
        print(f"H-bonds before filter: {n_raw}; after: {len(hbonds)}")
        if len(hbonds) == 0:
            raise RuntimeError("No H-bonds left after H-D-A angle filter.")

    protein_indices = set(map(int, protein.indices))
    records = []
    n_boundary_excluded = 0

    for row in hbonds:
        frame = int(row[0])
        if frame not in frame_to_time:
            continue

        donor_idx, hydrogen_idx, acceptor_idx = int(row[1]), int(row[2]), int(row[3])

        # Protein-protein only
        if donor_idx not in protein_indices or acceptor_idx not in protein_indices:
            continue

        donor = u.atoms[donor_idx]
        hydrogen = u.atoms[hydrogen_idx]
        acceptor = u.atoms[acceptor_idx]

        donor_domain = domain_of(int(donor.resid))
        acceptor_domain = domain_of(int(acceptor.resid))
        if donor_domain is None or acceptor_domain is None:
            continue

        if donor_domain == "DBD" and acceptor_domain == "DBD":
            category = "DBD-DBD"
        elif donor_domain == "LCD" and acceptor_domain == "LCD":
            category = "LCD-LCD"
        elif donor_domain == "DBD" and acceptor_domain == "LCD":
            category = "DBD-LCD"
        else:
            category = "LCD-DBD"

        # Drop junction artefacts: sequence neighbours across DBD/LCD boundary
        if BOUNDARY_WINDOW > 0 and donor_domain != acceptor_domain:
            d_res, a_res = int(donor.resid), int(acceptor.resid)
            if (DBD_END - BOUNDARY_WINDOW + 1 <= d_res <= LCD_START + BOUNDARY_WINDOW - 1
                    and DBD_END - BOUNDARY_WINDOW + 1 <= a_res <= LCD_START + BOUNDARY_WINDOW - 1):
                n_boundary_excluded += 1
                continue

        records.append({
            "frame": frame,
            "time_ns": frame_to_time[frame],
            "category": category,
            "donor_domain": donor_domain,
            "donor_resid": int(donor.resid),
            "donor_resname": str(donor.resname),
            "donor_atom": str(donor.name),
            "hydrogen_name": str(hydrogen.name),
            "acceptor_domain": acceptor_domain,
            "acceptor_resid": int(acceptor.resid),
            "acceptor_resname": str(acceptor.resname),
            "acceptor_atom": str(acceptor.name),
            "DA_distance_A": float(row[4]),
            "DHA_angle_deg": float(row[5])
        })

    print(f"Interdomain junction pairs excluded: {n_boundary_excluded}")

    observations = pd.DataFrame(records)
    if observations.empty:
        raise RuntimeError("No protein-protein H-bonds remained after filtering.")

    observations.to_csv(
        os.path.join(OUT_DIR, "Intramolecular_HBond_Observations.csv"),
        index=False
    )
    print(f"\nProtein-protein H-bond observations: {len(observations)}")

    # --------------------------------------------------------
    # Per-frame counts (vectorised; frames with 0 H-bonds kept as 0)
    # --------------------------------------------------------
    categories = ["DBD-DBD", "LCD-LCD", "DBD-LCD", "LCD-DBD"]
    counts = (
        observations.groupby(["frame", "category"]).size()
        .unstack(fill_value=0)
        .reindex(index=selected_frames, columns=categories, fill_value=0)
    )

    frame_df = counts.copy()
    frame_df.insert(0, "time_ns", selected_times_ns)
    frame_df.index.name = "frame"
    frame_df = frame_df.reset_index()
    frame_df["Interdomain_Total"] = frame_df["DBD-LCD"] + frame_df["LCD-DBD"]
    frame_df["Total_HBonds"] = (
        frame_df["DBD-DBD"] + frame_df["LCD-LCD"] + frame_df["Interdomain_Total"]
    )
    frame_df.to_csv(os.path.join(OUT_DIR, "HBond_Count_Per_Frame.csv"), index=False)

    # --------------------------------------------------------
    # XVG OUTPUT (the four requested analyses)
    # --------------------------------------------------------
    print("\nWriting .xvg files:")
    t = frame_df["time_ns"].to_numpy()

    write_xvg(
        os.path.join(OUT_DIR, "hbond_DBD-DBD.xvg"),
        "Intramolecular H-bonds: DBD-DBD (res 1-276)",
        t, [frame_df["DBD-DBD"].to_numpy()], ["DBD-DBD"]
    )

    write_xvg(
        os.path.join(OUT_DIR, "hbond_LCD-LCD.xvg"),
        "Intramolecular H-bonds: LCD-LCD (res 277-836)",
        t, [frame_df["LCD-LCD"].to_numpy()], ["LCD-LCD"]
    )

    # Interdomain: total first, then the two directions
    write_xvg(
        os.path.join(OUT_DIR, "hbond_Interdomain.xvg"),
        "Interdomain H-bonds: DBD-LCD",
        t,
        [frame_df["Interdomain_Total"].to_numpy(),
         frame_df["DBD-LCD"].to_numpy(),
         frame_df["LCD-DBD"].to_numpy()],
        ["Interdomain total", "DBD(donor)->LCD(acceptor)",
         "LCD(donor)->DBD(acceptor)"]
    )

    write_xvg(
        os.path.join(OUT_DIR, "hbond_Full_Protein.xvg"),
        "Total intramolecular H-bonds: full protein",
        t, [frame_df["Total_HBonds"].to_numpy()],
        ["DBD-DBD + LCD-LCD + Interdomain"]
    )

    # --------------------------------------------------------
    # Summary statistics
    # --------------------------------------------------------
    summary_records = []
    for category in ["DBD-DBD", "LCD-LCD", "Interdomain_Total", "Total_HBonds"]:
        values = frame_df[category].to_numpy(dtype=float)
        summary_records.append({
            "Category": category,
            "Mean_HBonds": float(np.mean(values)),
            "SD_HBonds": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            "Median_HBonds": float(np.median(values)),
            "Minimum": int(np.min(values)),
            "Maximum": int(np.max(values)),
            "Frames_With_At_Least_One_HBond": int(np.sum(values > 0)),
            "Total_Frames": int(len(values)),
            "Frame_Occupancy_Percent": float(100.0 * np.mean(values > 0))
        })
    summary_df = pd.DataFrame(summary_records)
    summary_df.to_csv(os.path.join(OUT_DIR, "HBond_Summary_Statistics.csv"), index=False)

    # --------------------------------------------------------
    # Residue-pair occupancy
    # --------------------------------------------------------
    pair_cols = ["category", "donor_resid", "donor_resname",
                 "acceptor_resid", "acceptor_resname"]
    pair_records = []
    for identity, group in observations.groupby(pair_cols, sort=False):
        category, d_res, d_name, a_res, a_name = identity
        present = group["frame"].nunique()
        pair_records.append({
            "Category": category,
            "Donor_Residue": d_res, "Donor_Resname": d_name,
            "Acceptor_Residue": a_res, "Acceptor_Resname": a_name,
            "Present_Frames": int(present),
            "Total_Frames": int(len(selected_frames)),
            "Occupancy_Percent": 100.0 * present / len(selected_frames),
            "Mean_DA_Distance_A": float(group["DA_distance_A"].mean()),
            "Mean_DHA_Angle_deg": float(group["DHA_angle_deg"].mean())
        })
    pair_df = pd.DataFrame(pair_records).sort_values(
        ["Category", "Occupancy_Percent"], ascending=[True, False]
    )
    pair_df.to_csv(os.path.join(OUT_DIR, "HBond_ResiduePair_Occupancy.csv"), index=False)

    # --------------------------------------------------------
    # Print summary
    # --------------------------------------------------------
    print("\n" + "=" * 72)
    print("INTRAMOLECULAR P3F HYDROGEN-BOND ANALYSIS COMPLETED")
    print("=" * 72)
    print("\nMean H-bonds per analyzed frame:")
    print(summary_df[["Category", "Mean_HBonds", "SD_HBonds",
                      "Frame_Occupancy_Percent"]].to_string(index=False))
    print("\nTop 10 residue pairs by occupancy:")
    print(pair_df.head(10).to_string(index=False))
    print("\nOutput directory:", OUT_DIR)
    for filename in sorted(os.listdir(OUT_DIR)):
        print(os.path.join(OUT_DIR, filename))


if __name__ == "__main__":
    run_analysis()
#%%
import os
import warnings
import datetime
import numpy as np
import pandas as pd
import MDAnalysis as mda

from MDAnalysis.lib.distances import calc_angles
from MDAnalysis.analysis.hydrogenbonds.hbond_analysis import HydrogenBondAnalysis


# ============================================================
# USER SETTINGS
# ============================================================

BASE_DIR = (
    "/home/debarati.mazumder/.cache/Gromacs_Analysis_500_1000ns/"
    "PAX3-FOXO1-DNA-SET1"
)

TPR_FILE = os.path.join(BASE_DIR, "P3F_DNA_only.tpr")
XTC_FILE = os.path.join(BASE_DIR, "dna_set1_0_1000ns_fit.xtc")

OUT_DIR = os.path.join(BASE_DIR, "Intermolecular_HBond_Analysis")

BEGIN_NS = 500.0
END_NS = 1000.0

DBD_START, DBD_END = 1, 276
LCD_START, LCD_END = 277, 836

DA_CUTOFF_A = 3.5
DHA_ANGLE_CUTOFF = 150.0

FRAME_STEP = 1

APPLY_GMX_ANGLE_FILTER = True
GMX_HDA_ANGLE_MAX = 30.0


# ============================================================
# DONOR / HYDROGEN / ACCEPTOR SELECTIONS
# ============================================================

# Protein donors
PROTEIN_DONORS = (
    "protein and "
    "(name N NE NH1 NH2 NZ ND1 ND2 NE1 NE2 OG OG1 OH)"
)

# DNA donors: base nitrogens capable of carrying hydrogen.
# Actual donor-H connectivity is determined from the topology.
DNA_DONORS = (
    "nucleic and name N1 N2 N3 N4 N6"
)

DONORS_SEL = f"({PROTEIN_DONORS}) or ({DNA_DONORS})"

# All protein and DNA hydrogens
HYDROGENS_SEL = "(protein or nucleic) and name H*"

# Protein acceptors
PROTEIN_ACCEPTORS = (
    "protein and (name O* or name ND1 NE2)"
)

# DNA acceptors:
# Phosphate oxygens and base acceptor atoms.
# Both common phosphate naming conventions are included.
DNA_ACCEPTORS = (
    "nucleic and "
    "name OP1 OP2 O1P O2P O2 O4 O6 N1 N3 N7"
)

ACCEPTORS_SEL = (
    f"({PROTEIN_ACCEPTORS}) or ({DNA_ACCEPTORS})"
)


# ============================================================
# XVG WRITER
# ============================================================

def write_xvg(path, title, time_ns, values, legend):

    with open(path, "w") as f:

        f.write(
            "# Intermolecular protein-DNA hydrogen-bond analysis\n"
        )

        f.write(
            f"# Created: {datetime.datetime.now()}\n"
        )

        f.write(
            f"# D-A cutoff: {DA_CUTOFF_A:.2f} Angstrom\n"
        )

        f.write(
            f"# D-H-A angle >= {DHA_ANGLE_CUTOFF:.0f} degrees\n"
        )

        f.write(
            f"# H-D-A angle <= {GMX_HDA_ANGLE_MAX:.0f} degrees\n"
        )

        f.write(
            f"# Analysis window: {BEGIN_NS}-{END_NS} ns\n"
        )

        f.write(f'@ title "{title}"\n')
        f.write('@ xaxis label "Time (ns)"\n')
        f.write('@ yaxis label "Number of H-bonds"\n')
        f.write("@TYPE xy\n")
        f.write("@ legend on\n")
        f.write(f'@ s0 legend "{legend}"\n')

        for t, v in zip(time_ns, values):
            f.write(f"{t:12.4f} {int(v):10d}\n")

    print("Written:", path)


# ============================================================
# DOMAIN CLASSIFICATION
# ============================================================

def domain_of(resid):

    if DBD_START <= resid <= DBD_END:
        return "DBD"

    if LCD_START <= resid <= LCD_END:
        return "LCD"

    return None


# ============================================================
# MAIN ANALYSIS
# ============================================================

def run_analysis():

    os.makedirs(OUT_DIR, exist_ok=True)

    # --------------------------------------------------------
    # LOAD SYSTEM
    # --------------------------------------------------------

    print("\nLoading TPR and XTC...")

    for path in (TPR_FILE, XTC_FILE):
        if not os.path.isfile(path):
            raise FileNotFoundError(path)

    u = mda.Universe(TPR_FILE, XTC_FILE)

    print("TPR atoms:", len(u.atoms))
    print("XTC atoms:", u.trajectory.n_atoms)

    if len(u.atoms) != u.trajectory.n_atoms:
        raise ValueError("TPR/XTC atom-count mismatch.")

    protein = u.select_atoms("protein")
    dna = u.select_atoms("nucleic")

    print("Protein atoms:", len(protein))
    print("DNA atoms:", len(dna))

    if len(protein) == 0 or len(dna) == 0:
        raise RuntimeError(
            "Protein or DNA selection is empty. Check the topology."
        )

    print(
        "Protein residue range:",
        protein.resids.min(),
        "-",
        protein.resids.max()
    )

    print("DNA residue numbers:", np.unique(dna.resids))

    # --------------------------------------------------------
    # DIAGNOSTICS
    # --------------------------------------------------------

    hyd = u.select_atoms(HYDROGENS_SEL)
    don = u.select_atoms(DONORS_SEL)
    acc = u.select_atoms(ACCEPTORS_SEL)

    print("\nSelection diagnostics")
    print("---------------------")

    print("Hydrogens:", len(hyd))
    print("Donors:", len(don))
    print("Acceptors:", len(acc))

    print(
        "DNA donor atoms:",
        len(u.select_atoms(DNA_DONORS))
    )

    print(
        "DNA acceptor atoms:",
        len(u.select_atoms(DNA_ACCEPTORS))
    )

    print("DNA atom names:", np.unique(dna.names))

    if len(hyd) == 0 or len(don) == 0 or len(acc) == 0:
        raise RuntimeError("Empty donor, hydrogen or acceptor selection.")

    # --------------------------------------------------------
    # SELECT FRAMES
    # --------------------------------------------------------

    selected_frames = []
    selected_times_ns = []

    for ts in u.trajectory:

        time_ns = ts.time / 1000.0

        if BEGIN_NS <= time_ns <= END_NS:

            selected_frames.append(ts.frame)
            selected_times_ns.append(time_ns)

    selected_frames = np.asarray(selected_frames, dtype=int)
    selected_times_ns = np.asarray(selected_times_ns, dtype=float)

    if len(selected_frames) == 0:
        raise ValueError("No frames found in selected time window.")

    selected_frames = selected_frames[::FRAME_STEP]
    selected_times_ns = selected_times_ns[::FRAME_STEP]

    frame_to_time = {
        int(f): float(t)
        for f, t in zip(selected_frames, selected_times_ns)
    }

    print("\nAnalysis window")
    print("----------------")

    print("First time:", selected_times_ns[0])
    print("Last time:", selected_times_ns[-1])
    print("Frames:", len(selected_frames))

    # --------------------------------------------------------
    # HYDROGEN BOND ANALYSIS
    # --------------------------------------------------------

    print("\nRunning intermolecular H-bond analysis...")

    hba = HydrogenBondAnalysis(
        universe=u,
        donors_sel=DONORS_SEL,
        hydrogens_sel=HYDROGENS_SEL,
        acceptors_sel=ACCEPTORS_SEL,
        d_a_cutoff=DA_CUTOFF_A,
        d_h_a_angle_cutoff=DHA_ANGLE_CUTOFF
    )

    hba.run(
        start=int(selected_frames[0]),
        stop=int(selected_frames[-1]) + 1,
        step=FRAME_STEP,
        verbose=True
    )

    hbonds = np.asarray(hba.results.hbonds)

    if hbonds.size == 0:
        raise RuntimeError("No hydrogen bonds detected.")

    hbonds = hbonds.reshape((-1, 6))

    print("Raw H-bond observations:", len(hbonds))

    # --------------------------------------------------------
    # GROMACS-STYLE H-D-A ANGLE FILTER
    # --------------------------------------------------------

    if APPLY_GMX_ANGLE_FILTER:

        print("\nApplying H-D-A angle filter...")

        keep = np.zeros(len(hbonds), dtype=bool)

        frames_col = hbonds[:, 0].astype(int)

        for frame in np.unique(frames_col):

            idx = np.where(frames_col == frame)[0]

            ts = u.trajectory[int(frame)]
            box = ts.dimensions

            d = hbonds[idx, 1].astype(int)
            h = hbonds[idx, 2].astype(int)
            a = hbonds[idx, 3].astype(int)

            angles = np.degrees(
                calc_angles(
                    u.atoms.positions[h],
                    u.atoms.positions[d],
                    u.atoms.positions[a],
                    box=box
                )
            )

            keep[idx] = angles <= GMX_HDA_ANGLE_MAX

        hbonds = hbonds[keep]

        print("After angle filter:", len(hbonds))

    if len(hbonds) == 0:
        raise RuntimeError("No H-bonds after angle filtering.")

    # --------------------------------------------------------
    # PROTEIN / DNA ATOM INDICES
    # --------------------------------------------------------

    protein_indices = set(map(int, protein.indices))
    dna_indices = set(map(int, dna.indices))

    # --------------------------------------------------------
    # CLASSIFY INTERMOLECULAR H-BONDS
    # --------------------------------------------------------

    records = []

    for row in hbonds:

        frame = int(row[0])

        if frame not in frame_to_time:
            continue

        donor_idx = int(row[1])
        hydrogen_idx = int(row[2])
        acceptor_idx = int(row[3])

        # Identify intermolecular pairs only
        donor_is_protein = donor_idx in protein_indices
        donor_is_dna = donor_idx in dna_indices

        acceptor_is_protein = acceptor_idx in protein_indices
        acceptor_is_dna = acceptor_idx in dna_indices

        # Protein donor -> DNA acceptor
        if donor_is_protein and acceptor_is_dna:

            protein_atom = u.atoms[donor_idx]
            dna_atom = u.atoms[acceptor_idx]

            direction = "Protein_to_DNA"

        # DNA donor -> Protein acceptor
        elif donor_is_dna and acceptor_is_protein:

            protein_atom = u.atoms[acceptor_idx]
            dna_atom = u.atoms[donor_idx]

            direction = "DNA_to_Protein"

        else:
            continue

        protein_resid = int(protein_atom.resid)
        protein_domain = domain_of(protein_resid)

        if protein_domain is None:
            continue

        # ----------------------------------------------------
        # STORE THREE ANALYSIS CATEGORIES
        # ----------------------------------------------------

        categories = [
            "Full_Protein_DNA",
            f"{protein_domain}_DNA"
        ]

        for category in categories:

            records.append({

                "frame": frame,
                "time_ns": frame_to_time[frame],

                "Category": category,
                "Protein_Domain": protein_domain,

                "Direction": direction,

                "Protein_Residue": protein_resid,
                "Protein_Resname": str(protein_atom.resname),
                "Protein_Atom": str(protein_atom.name),

                "DNA_Residue": int(dna_atom.resid),
                "DNA_Resname": str(dna_atom.resname),
                "DNA_Atom": str(dna_atom.name),

                "Donor_Atom": str(u.atoms[donor_idx].name),
                "Hydrogen_Atom": str(u.atoms[hydrogen_idx].name),
                "Acceptor_Atom": str(u.atoms[acceptor_idx].name),

                "DA_Distance_A": float(row[4]),
                "DHA_Angle_deg": float(row[5])
            })

    # --------------------------------------------------------
    # SAVE OBSERVATIONS
    # --------------------------------------------------------

    observations = pd.DataFrame(records)

    if observations.empty:
        raise RuntimeError(
            "No intermolecular protein-DNA H-bonds remained. "
            "Check DNA atom selections and topology bonds."
        )

    observations.to_csv(
        os.path.join(
            OUT_DIR,
            "Intermolecular_HBond_Observations.csv"
        ),
        index=False
    )

    print("\nIntermolecular observations:", len(observations))

    # --------------------------------------------------------
    # PER-FRAME COUNTS
    # --------------------------------------------------------

    categories = [
        "Full_Protein_DNA",
        "DBD_DNA",
        "LCD_DNA"
    ]

    counts = (

        observations.groupby(["frame", "Category"])
        .size()
        .unstack(fill_value=0)

        .reindex(
            index=selected_frames,
            columns=categories,
            fill_value=0
        )
    )

    frame_df = counts.copy()

    frame_df.insert(0, "time_ns", selected_times_ns)

    frame_df.index.name = "frame"

    frame_df = frame_df.reset_index()

    frame_df.to_csv(
        os.path.join(
            OUT_DIR,
            "HBond_Count_Per_Frame.csv"
        ),
        index=False
    )

    # --------------------------------------------------------
    # XVG OUTPUT
    # --------------------------------------------------------

    t = frame_df["time_ns"].to_numpy()

    print("\nWriting XVG files...")

    write_xvg(
        os.path.join(OUT_DIR, "hbond_Full_Protein_DNA.xvg"),
        "Intermolecular H-bonds: Full Protein-DNA",
        t,
        frame_df["Full_Protein_DNA"].to_numpy(),
        "Full Protein-DNA"
    )

    write_xvg(
        os.path.join(OUT_DIR, "hbond_DBD_DNA.xvg"),
        "Intermolecular H-bonds: DBD-DNA",
        t,
        frame_df["DBD_DNA"].to_numpy(),
        "DBD-DNA"
    )

    write_xvg(
        os.path.join(OUT_DIR, "hbond_LCD_DNA.xvg"),
        "Intermolecular H-bonds: LCD-DNA",
        t,
        frame_df["LCD_DNA"].to_numpy(),
        "LCD-DNA"
    )

    # --------------------------------------------------------
    # SUMMARY STATISTICS
    # --------------------------------------------------------

    summary_records = []

    for category in categories:

        values = frame_df[category].to_numpy(dtype=float)

        summary_records.append({

            "Category": category,

            "Mean_HBonds": np.mean(values),

            "SD_HBonds": (
                np.std(values, ddof=1)
                if len(values) > 1 else 0.0
            ),

            "Median_HBonds": np.median(values),

            "Minimum": int(np.min(values)),

            "Maximum": int(np.max(values)),

            "Frames_With_HBonds": int(np.sum(values > 0)),

            "Total_Frames": len(values),

            "Frame_Occupancy_Percent":
                100.0 * np.mean(values > 0)
        })

    summary_df = pd.DataFrame(summary_records)

    summary_df.to_csv(
        os.path.join(
            OUT_DIR,
            "HBond_Summary_Statistics.csv"
        ),
        index=False
    )

    # --------------------------------------------------------
    # RESIDUE-PAIR OCCUPANCY
    # --------------------------------------------------------

    pair_cols = [
        "Category",
        "Direction",
        "Protein_Residue",
        "Protein_Resname",
        "DNA_Residue",
        "DNA_Resname",
        "Protein_Atom",
        "DNA_Atom"
    ]

    pair_records = []

    for identity, group in observations.groupby(
        pair_cols, sort=False
    ):

        (
            category,
            direction,
            p_res,
            p_name,
            d_res,
            d_name,
            p_atom,
            d_atom
        ) = identity

        present = group["frame"].nunique()

        pair_records.append({

            "Category": category,
            "Direction": direction,

            "Protein_Residue": p_res,
            "Protein_Resname": p_name,

            "DNA_Residue": d_res,
            "DNA_Resname": d_name,

            "Protein_Atom": p_atom,
            "DNA_Atom": d_atom,

            "Present_Frames": present,

            "Total_Frames": len(selected_frames),

            "Occupancy_Percent":
                100.0 * present / len(selected_frames),

            "Mean_DA_Distance_A":
                group["DA_Distance_A"].mean(),

            "Mean_DHA_Angle_deg":
                group["DHA_Angle_deg"].mean()
        })

    pair_df = pd.DataFrame(pair_records)

    pair_df = pair_df.sort_values(
        ["Category", "Occupancy_Percent"],
        ascending=[True, False]
    )

    pair_df.to_csv(
        os.path.join(
            OUT_DIR,
            "HBond_ResiduePair_Occupancy.csv"
        ),
        index=False
    )

    # --------------------------------------------------------
    # FINAL REPORT
    # --------------------------------------------------------

    print("\n" + "=" * 70)

    print("INTERMOLECULAR PROTEIN-DNA H-BOND ANALYSIS COMPLETED")

    print("=" * 70)

    print("\nMean H-bonds per frame:")

    print(
        summary_df[
            [
                "Category",
                "Mean_HBonds",
                "SD_HBonds",
                "Frame_Occupancy_Percent"
            ]
        ].to_string(index=False)
    )

    print("\nTop 10 residue pairs:")

    print(pair_df.head(10).to_string(index=False))

    print("\nOutput directory:")

    print(OUT_DIR)

    print("\nGenerated files:")

    for filename in sorted(os.listdir(OUT_DIR)):
        print(filename)


if __name__ == "__main__":
    run_analysis()
