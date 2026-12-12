"""n_vac refit for edit inputs whose free_all relax thickened the slab (imported by scripts/edit_chain.sh).

catgedit/cif_utils._factorize_slab_entry puts the slab into a tight cell of height c_perp * n_slab / (n_slab + n_vac) and requires
0.1 A to spare. n_slab / n_vac are measured on the unrelaxed input; a free_all relax can thicken soft slabs (alkali metals, Ga / In / Bi)
beyond that height and the edit would drop the input. n_slab is the physical layer count and stays; n_vac is lowered instead.
"""
import numpy as np
from ase.io import read

TIGHT_CLEARANCE, MARGIN = 0.1, 0.25        # cif_utils clearance + margin so a small move does not put the slab back on the edge


def fit_n_vac(adslab_cif, n_slab, n_vac, ads=("O", "H")):
    """(n_vac that lets the relaxed slab fit the tight cell, slab span, old tight height, new tight height); n_vac unchanged if it fits.
    ads = adsorbate elements left out of the slab span."""
    at = read(adslab_cif)
    slab = at[[i for i, e in enumerate(at.get_chemical_symbols()) if e not in ads]]
    cell = np.asarray(slab.get_cell())
    normal = np.cross(cell[0], cell[1])
    normal = normal / np.linalg.norm(normal)
    c_perp = float(abs(np.dot(cell[2], normal)))
    h = slab.get_positions() @ normal
    span = float(h.max() - h.min())
    need = span + TIGHT_CLEARANCE + MARGIN
    old = c_perp * n_slab / (n_slab + n_vac)
    if old > need:
        return n_vac, span, old, old
    new_vac = max(0, min(n_vac, int(np.floor(n_slab * c_perp / need)) - n_slab))
    return new_vac, span, old, c_perp * n_slab / (n_slab + new_vac)
