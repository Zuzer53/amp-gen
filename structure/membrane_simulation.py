"""Membrane-interaction simulation module (recommended in place of docking --
see project architecture review) and an optional, non-executing molecular
dynamics (MD) input-file generator.

DESIGN DECISION: docking is intentionally NOT implemented as a default step.
Classical small-molecule-style docking assumes a well-defined receptor
pocket; most cationic amphipathic AMPs act via direct membrane disruption
(carpet / toroidal-pore / barrel-stave mechanisms), not receptor binding. See
`docking_advisory()` below, which the UI must display whenever a user tries
to enable docking.

This module does NOT execute GROMACS/MARTINI itself (no bundled MD engine in
this environment) -- it prepares and exports the input files needed to run a
coarse-grained membrane simulation or an all-atom MD run externally, exactly
as requested ("do not automatically execute MD; provide export functionality").
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from utils.logging_config import get_logger
from utils.sequence_utils import clean_sequence

logger = get_logger(__name__)


def docking_advisory() -> str:
    return (
        "Molecular docking is disabled by default for this platform. Most "
        "antimicrobial/antifungal peptides act through direct lipid bilayer "
        "disruption (carpet, toroidal-pore, or barrel-stave mechanisms) rather "
        "than binding a defined protein pocket, so a docking score here would "
        "not reflect the actual proposed mechanism of action. Use the membrane "
        "interaction simulation export below instead, which models peptide-lipid "
        "interaction with a fungal-membrane-representative (ergosterol-containing) "
        "bilayer. Enable docking only if you have specific evidence this candidate "
        "acts through a defined receptor/target protein."
    )


def generate_martini_cg_input(sequence: str, out_dir: str,
                               lipid_composition: str = "ergosterol:POPC:POPE 40:40:20") -> dict:
    """Writes a minimal MARTINI coarse-grained input skeleton (topology stub +
    a run-parameters note) for an external GROMACS/MARTINI run. This does NOT
    run any simulation -- it only prepares files for the user/lab to execute.
    """
    seq = clean_sequence(sequence)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    topology_stub = out_path / "peptide_martini_topology.itp"
    topology_stub.write_text(
        f"; MARTINI coarse-grained topology STUB for peptide: {seq}\n"
        f"; Generate the full .itp using the martinize2 tool against a PDB\n"
        f"; structure of this sequence (see structure/esmfold_predictor.py for\n"
        f"; the corresponding all-atom structure to coarse-grain).\n"
        f"; Suggested membrane composition (fungal-representative, ergosterol-based):\n"
        f";   {lipid_composition}\n"
        f"; This file is a placeholder for the platform's export functionality --\n"
        f"; run martinize2 externally to produce a real topology before use.\n"
    )

    run_notes = out_path / "README_MEMBRANE_SIMULATION.md"
    run_notes.write_text(
        "# Membrane Interaction Simulation -- Export Package\n\n"
        f"Peptide sequence: {seq}\n\n"
        "This directory contains a topology STUB, not a runnable simulation. "
        "To actually run the coarse-grained membrane simulation:\n\n"
        "1. Predict/obtain an all-atom structure for this sequence "
        "(structure/esmfold_predictor.py).\n"
        "2. Run `martinize2` on that structure to produce a real MARTINI "
        "topology (replaces peptide_martini_topology.itp).\n"
        f"3. Build a bilayer with composition: {lipid_composition} "
        "(ergosterol substituted for cholesterol, matching fungal membrane "
        "biology rather than mammalian/plant membranes).\n"
        "4. Run GROMACS with the MARTINI force field, extracting: peptide "
        "insertion depth, membrane thinning/curvature, peptide-lipid contact "
        "time as the key mechanistic readouts.\n\n"
        "This step is recommended ONLY for the top 3-5 ranked candidates, not "
        "the full candidate pool, due to compute cost.\n"
    )

    logger.info("Wrote membrane simulation export package to %s", out_path)
    return {"topology_stub": str(topology_stub), "readme": str(run_notes)}


def generate_gromacs_md_input(sequence: str, out_dir: str) -> dict:
    """Writes GROMACS .mdp parameter stubs for an OPTIONAL short MD run on a
    top-ranked candidate. Does not execute MD. See structure module docstring
    and the project MD-placement recommendation (top-N only, never per-candidate).
    """
    seq = clean_sequence(sequence)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    mdp_stub = out_path / "md_short_run.mdp"
    mdp_stub.write_text(
        "; GROMACS .mdp STUB for an OPTIONAL short (10-100 ns) MD run\n"
        f"; Peptide: {seq}\n"
        "; This is a starting-point parameter file, not a validated production\n"
        "; protocol -- review and adjust for your specific system before running.\n\n"
        "integrator      = md\n"
        "nsteps          = 5000000   ; ~10 ns at 2 fs steps; extend as needed\n"
        "dt              = 0.002\n"
        "coulombtype     = PME\n"
        "tcoupl          = V-rescale\n"
        "pcoupl          = Parrinello-Rahman\n"
        "; NOTE: run this against a fungal-membrane-representative (ergosterol-\n"
        "; containing) bilayer system, not a generic POPC bilayer, or the result\n"
        "; cannot be described as relevant to antifungal mechanism.\n"
    )
    readme = out_path / "README_MD.md"
    readme.write_text(
        "# Optional Molecular Dynamics -- Export Package (NOT executed)\n\n"
        f"Peptide: {seq}\n\n"
        "This platform does not run MD itself. Use this .mdp stub as a starting "
        "point with GROMACS after building a solvated, fungal-membrane-"
        "representative system. Recommended only for the top-ranked candidates "
        "after safety, novelty, ranking, and structure prediction -- never as a "
        "per-candidate screening step (too expensive at generation scale), and "
        "never as a substitute for actual antifungal activity data: a stable MD "
        "trajectory is evidence of plausible membrane engagement, not evidence of "
        "antifungal potency.\n"
    )
    logger.info("Wrote MD export package to %s", out_path)
    return {"mdp_stub": str(mdp_stub), "readme": str(readme)}
