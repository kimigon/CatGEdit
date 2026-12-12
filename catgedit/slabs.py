"""Ideal fcc(111) slab + adsorbate CIFs (called by catgedit/fcc111_inputs.py).

Builds the Ni(111) 3x3x6 inputs of Fig. 2 (O*, OH*, CH3*) and Fig. 5 (C*) at a given site.
The cell height is exactly (n_slab + n_vac) x layer spacing, so the tight factorization used by
catgedit/edit.py strips the vacuum exactly; tags (0/1 slab, 2 adsorbate) are kept in the CIF.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.build import add_adsorbate, fcc111

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

from catgedit.cif_utils import write_cif_with_tags  # noqa: E402

# Initial height (A) of the binding atom above the top layer.
DEFAULT_HEIGHTS = {
    ("O", "top"): 1.8, ("O", "bridge"): 1.4, ("O", "fcc"): 1.3, ("O", "hcp"): 1.3,
    ("OH", "top"): 1.8, ("OH", "bridge"): 1.6, ("OH", "fcc"): 1.5, ("OH", "hcp"): 1.5,
    ("CH3", "top"): 2.0, ("CH3", "bridge"): 1.6, ("CH3", "fcc"): 1.5, ("CH3", "hcp"): 1.5,
    ("C", "top"): 1.7, ("C", "bridge"): 1.3, ("C", "fcc"): 1.1, ("C", "hcp"): 1.1,
}
ASE_SITE_NAMES = {"top": "ontop", "fcc": "fcc", "hcp": "hcp", "bridge": "bridge"}


def make_oh_molecule() -> Atoms:
    return Atoms("OH", positions=[[0, 0, 0], [0, 0, 0.97]])


def make_ch3_molecule() -> Atoms:
    """*CH3: C first, three H in an umbrella tilted 70 deg from +z (C-H 1.09 A)."""
    r, theta = 1.09, np.deg2rad(70.0)
    pos = [[0, 0, 0]] + [
        [r * np.sin(theta) * np.cos(phi), r * np.sin(theta) * np.sin(phi), r * np.cos(theta)]
        for phi in np.deg2rad([0.0, 120.0, 240.0])
    ]
    return Atoms("CH3", positions=pos)


# Binding atom at index 0, oriented along +z; anything else is placed as a single atom.
MOLECULES = {"OH": make_oh_molecule, "CH3": make_ch3_molecule}


def tag_surface_atoms(slab: Atoms) -> Atoms:
    """Tag 1 = atoms within 2 A of the top layer, 0 = the rest (OC20 convention)."""
    slab = slab.copy()
    height = np.linalg.norm(slab.cell[2])
    frac_z = slab.get_scaled_positions()[:, 2]
    threshold = frac_z.max() - 2.0 / height
    slab.set_tags([0 if z < threshold else 1 for z in frac_z])
    return slab


def parse_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def measure_layer_spacing(slab: Atoms, tol: float = 1e-3) -> float:
    """Interlayer spacing from the z-coordinates of an ideal slab."""
    z = np.sort(slab.positions[:, 2])
    layer_z = [z[0]]
    for value in z[1:]:
        if value - layer_z[-1] > tol:
            layer_z.append(value)
    diffs = np.diff(layer_z)
    if len(diffs) == 0 or np.max(diffs) - np.min(diffs) > tol:
        raise ValueError(f"Need >= 2 uniformly spaced layers, got spacings {diffs}")
    return float(np.mean(diffs))


def build_slab_with_adsorbate(metal, size, n_vac, lattice_constant, adsorbate, site, height):
    if n_vac < 1:
        raise ValueError(f"--n_vac must be >= 1, got {n_vac}")
    kwargs = {"size": size, "vacuum": 10.0}
    if lattice_constant is not None:
        kwargs["a"] = lattice_constant
    slab = fcc111(metal, **kwargs)

    n_slab = size[2]
    d = measure_layer_spacing(slab)
    cell = slab.get_cell()
    cell[2] = [0.0, 0.0, (n_slab + n_vac) * d]
    slab.set_cell(cell)
    slab.center(axis=2)

    tagged = tag_surface_atoms(slab)
    slab_tags = list(tagged.get_tags())
    mol = MOLECULES[adsorbate]() if adsorbate in MOLECULES else adsorbate
    add_adsorbate(tagged, mol, height, position=site)
    n_ads = len(mol) if isinstance(mol, Atoms) else 1
    tagged.set_tags(np.array(slab_tags + [2] * n_ads, dtype=int))
    meta = {
        "n_slab": n_slab,
        "n_vac": n_vac,
        "layer_spacing": d,
        "cell_height": (n_slab + n_vac) * d,
        "scaling_factor": (n_slab + n_vac) / n_slab,
    }
    return tagged, meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--metal", default="Ni")
    ap.add_argument("--size", default="3,3,6", help="slab size x,y,z")
    ap.add_argument("--n_vac", type=int, default=8, help="vacuum thickness in layer spacings")
    ap.add_argument("--lattice_constant", type=float, default=None)
    ap.add_argument("--adsorbates", default="O,OH,CH3")
    ap.add_argument("--sites", default="top,bridge,fcc,hcp")
    ap.add_argument("--prefix", default=None)
    args = ap.parse_args()

    size = tuple(int(x) for x in parse_csv(args.size))
    prefix = args.prefix or f"{args.metal}111"
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for ads in parse_csv(args.adsorbates):
        for site in parse_csv(args.sites):
            atoms, meta = build_slab_with_adsorbate(args.metal, size, args.n_vac, args.lattice_constant,
                                                    ads, ASE_SITE_NAMES[site], DEFAULT_HEIGHTS[(ads, site)])
            path = out / f"{prefix}_{ads}_{site}.cif"
            write_cif_with_tags(atoms, path)
            with open(out / f"{path.stem}.meta.json", "w") as f:
                json.dump(meta, f, indent=2)
            print(f"[OK] {path.name}: {len(atoms)} atoms, scaling={meta['scaling_factor']:.3f}")


if __name__ == "__main__":
    main()
