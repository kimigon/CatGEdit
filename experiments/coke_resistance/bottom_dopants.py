"""Atoms an edit left under the slab bottom (no model).

bottom_atoms_layer(atoms, masked) -> (indices, distorted) is the rule used by coke_recheck.py (Fig. 5 strip), experiments/segregation.py and
candidates.py; masked = edit_indices(cif), the CatEdit edit mask of that structure. Library only, no CLI.
"""
import json
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
ADS = {"C", "H", "O"}                                     # adsorbate elements (no slab here holds C, H or O)
GAP = 0.5
WIN, BASE_MIN, CLEAN_MIN, BELOW = 0.6, 6, 7, 1.0


def unwrap_z(atoms):
    """heights along c, measured from the bottom of the slab (the largest vacuum gap is the cut)"""
    c = atoms.cell[2, 2]
    z = atoms.get_scaled_positions(wrap=True)[:, 2] * c
    o = np.sort(z)
    g = np.argmax(np.diff(np.r_[o, o[0] + c]))
    return (z - o[(g + 1) % len(o)]) % c


def edit_indices(cif):
    """edit mask of <dir>/[relaxed/]<name>_edited_<k>.cif (edit_mask.json of the result dir, the batch holding k)"""
    k = int(re.search(r"_edited_(\d+)\.cif$", cif).group(1))
    m = json.load(open(os.path.join(os.path.dirname(os.path.dirname(cif)), "edit_mask.json")))
    b = next(b for b in m["batch_masks"] if b["edit_start"] <= k < b["edit_start"] + b["batch_size"])
    return set(b["edit_indices"])


def bottom_atoms(atoms, masked):
    """masked slab atoms more than GAP below the lowest unmasked slab atom"""
    s, z = atoms.get_chemical_symbols(), unwrap_z(atoms)
    slab = [i for i in range(len(atoms)) if s[i] not in ADS]
    z0 = min(z[i] for i in slab if i not in masked)
    return [i for i in slab if i in masked and z[i] < z0 - GAP]


def bottom_atoms_layer(atoms, masked):
    """(slab atoms under the slab bottom, distorted).
    Bottom = the lowest 0.6 A window of heights holding >= 6 unmasked atoms; every slab atom (masked or not) more than 1.0 A under
    its mean is returned, so unmasked atoms the edit pushed down are caught too. A slab without one clean layer (>= 7 unmasked atoms
    in 0.6 A) is distorted throughout: bottom_atoms' rule is used and distorted = True."""
    s, z = atoms.get_chemical_symbols(), unwrap_z(atoms)
    slab = [i for i in range(len(atoms)) if s[i] not in ADS]
    hu = np.sort([z[i] for i in slab if i not in masked])
    count = lambda h0: int(((hu >= h0) & (hu <= h0 + WIN)).sum())
    if max(count(h) for h in hu) < CLEAN_MIN:
        return sorted(int(i) for i in bottom_atoms(atoms, masked)), True
    h0 = next(h for h in hu if count(h) >= BASE_MIN)
    base = hu[(hu >= h0) & (hu <= h0 + WIN)].mean()
    return sorted(i for i in slab if z[i] < base - BELOW), False
