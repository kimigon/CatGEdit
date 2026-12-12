"""Helper utilities for CatFlow data processing."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from ase import Atoms
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.io.ase import AseAtomsAdaptor

adaptor = AseAtomsAdaptor()


def calculate_rmsd_pymatgen(
    struct1: Atoms,
    struct2: Atoms,
    ltol: float = 0.2,
    stol: float = 0.3,
    angle_tol: float = 5,
    primitive_cell: bool = False,
) -> Tuple[Optional[float], Optional[float]]:
    """Calculate RMSD between two ASE structures using pymatgen."""
    try:
        pmg_struct1 = adaptor.get_structure(struct1)
        pmg_struct2 = adaptor.get_structure(struct2)
    except Exception:
        return None, None

    matcher = StructureMatcher(
        ltol=ltol,
        stol=stol,
        angle_tol=angle_tol,
        primitive_cell=primitive_cell,
    )

    try:
        if matcher.fit(pmg_struct1, pmg_struct2):
            rms = matcher.get_rms_dist(pmg_struct1, pmg_struct2)
            if rms is not None:
                return rms[0], rms[1]
        return None, None
    except Exception:
        return None, None


def find_vacuum_axis_ase(atoms: Atoms, threshold: float = 5.0) -> Optional[int]:
    """Return the axis with the largest vacuum gap, if it exceeds threshold."""
    best_axis = None
    best_gap = 0.0

    frac_coords = atoms.get_scaled_positions()
    cell_lengths = np.linalg.norm(atoms.cell[:], axis=1)

    for axis in range(3):
        coords = np.sort(frac_coords[:, axis])
        if len(coords) < 2:
            continue
        gaps = np.diff(coords)
        gaps = np.append(gaps, 1.0 - coords[-1] + coords[0])
        max_gap = np.max(gaps) * cell_lengths[axis]
        if max_gap > best_gap:
            best_gap = max_gap
            best_axis = axis

    if best_gap >= threshold:
        return best_axis
    return None


def unwrap_adsorbate_fractional(
    atoms: Atoms,
    ads_indices: list[int],
    vacuum_axis: int = 2,
) -> np.ndarray:
    """Unwrap adsorbate coordinates if they cross a periodic boundary."""
    if len(ads_indices) == 0:
        return np.zeros((0, 3), dtype=np.float64)

    frac = atoms.get_scaled_positions()
    ads_frac = frac[ads_indices].copy()

    ref = ads_frac[0, vacuum_axis]
    for i in range(1, len(ads_frac)):
        diff = ads_frac[i, vacuum_axis] - ref
        if diff > 0.5:
            ads_frac[i, vacuum_axis] -= 1.0
        elif diff < -0.5:
            ads_frac[i, vacuum_axis] += 1.0

    return ads_frac @ atoms.cell[:]
