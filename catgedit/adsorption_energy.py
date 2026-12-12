"""UMA adsorption energies of adslab CIFs, plus the shared relaxation helpers.

E_ads = E(adslab) - E(slab) - sum of gas-phase per-atom references, with the
slab derived from the relaxed adslab. UMA uma-s-1p1 (task oc20), LBFGS, all
atoms free, cell fixed. evaluate_edits.py imports the helpers below.

Usage:
    python -m catgedit.adsorption_energy --cif_dir <dir> --ads_elements O,H --save_relaxed
"""

import json
import os
import sys
import warnings
import argparse
import contextlib
import io
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from ase import Atoms
from ase.optimize import LBFGS
from ase.build import molecule

warnings.filterwarnings("ignore")

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

from catgedit.cif_utils import _split_slab_adsorbate, read_cif_with_tags, write_cif_with_tags
from scripts.sampling.assemble import tag_surface_atoms


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        return super().default(obj)


def get_calculator(model_name: str = "uma-s-1p1", device: str = "cuda"):
    """FAIRChem UMA calculator with the OC20 (catalysis) task head."""
    from fairchem.core import pretrained_mlip, FAIRChemCalculator

    predictor = pretrained_mlip.get_predict_unit(model_name, device=device)
    return FAIRChemCalculator(predictor, task_name="oc20")


def compute_gas_reference_energies(
    calc,
    fmax: float = 0.05,
    max_steps: int = 500,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Compute per-atom chemical potentials from gas-phase reference molecules.

      H = 0.5 * E(H2)
      O = E(H2O) - E(H2)
      C = E(CO) - E(H2O) + E(H2)
      N = 0.5 * E(N2)

    Returns:
        (per_atom_energies, molecule_energies)
    """
    ref_molecules = ["H2", "H2O", "CO", "N2"]
    mol_energies = {}

    for mol_name in ref_molecules:
        mol = molecule(mol_name)
        mol.center(vacuum=15)
        mol.calc = calc
        opt = LBFGS(mol, logfile=None)
        with contextlib.redirect_stdout(io.StringIO()):
            opt.run(fmax=fmax, steps=max_steps)
        mol_energies[mol_name] = float(mol.get_potential_energy())
        print(f"  {mol_name}: {mol_energies[mol_name]:.6f} eV")

    per_atom = {
        "H": 0.5 * mol_energies["H2"],
        "O": mol_energies["H2O"] - mol_energies["H2"],
        "C": mol_energies["CO"] - mol_energies["H2O"] + mol_energies["H2"],
        "N": 0.5 * mol_energies["N2"],
    }

    return per_atom, mol_energies


def prepare_systems_from_cif(
    cif_path: str,
    ads_elements: Optional[List[str]] = None,
    ads_atom_indices: Optional[List[int]] = None,
) -> Tuple[Atoms, Atoms, Atoms]:
    """Read a CIF and split it into (adslab, slab, adsorbate) with OC20 tags.

    No constraints are set: every atom relaxes and only the cell stays fixed.
    """
    atoms = read_cif_with_tags(cif_path)
    if len(atoms) == 0:
        raise ValueError(f"No atoms found in CIF: {cif_path}")

    slab_mask, ads_mask = _split_slab_adsorbate(atoms, ads_atom_indices, ads_elements=ads_elements)

    slab_atoms = atoms[slab_mask].copy()
    slab_atoms.set_cell(atoms.cell)
    slab_atoms.set_pbc(True)

    adsorbate_atoms = atoms[ads_mask].copy()

    tagged_slab = tag_surface_atoms(slab_atoms)
    slab_tags = tagged_slab.get_tags()

    adslab = tagged_slab.copy()
    ads_copy = adsorbate_atoms.copy()
    ads_tags = np.full(len(ads_copy), 2, dtype=int)
    adslab += ads_copy
    all_tags = np.concatenate([slab_tags, ads_tags])
    adslab.set_tags(all_tags)
    adslab.set_cell(atoms.cell)
    adslab.set_pbc(True)

    slab_system = tagged_slab.copy()
    slab_system.set_pbc(True)

    return adslab, slab_system, adsorbate_atoms


def slab_from_relaxed_adslab(adslab: Atoms) -> Atoms:
    """Derive a clean slab from a relaxed adslab by removing adsorbate atoms (tag==2).

    Slab atoms keep their adslab-relaxed positions as the starting geometry; all
    atoms are free, matching prepare_systems_from_cif.
    """
    slab = adslab.copy()
    slab.set_constraint()
    slab.calc = None
    ads_indices = [i for i, t in enumerate(slab.get_tags()) if t == 2]
    del slab[ads_indices]
    slab.set_pbc(True)
    return slab


UMA_MAX_Z = 100
UMA_RANGE_ERROR = "element outside the UMA range (Z >= 100)"


def relax_system(
    atoms: Atoms,
    calc,
    fmax: float = 0.05,
    max_steps: int = 500,
) -> Tuple[float, bool, int]:
    """Relax an Atoms object and return (energy, converged, n_steps)."""
    # UMA embeds Z = 0..99 only, while CatEdit's element vocabulary reaches Z = 100.
    # On the GPU such an index raises a device-side assert that poisons the process,
    # so refuse the structure before it reaches the model.
    bad = sorted({a.symbol for a in atoms if a.number >= UMA_MAX_Z})
    if bad:
        raise ValueError(f"{UMA_RANGE_ERROR}: {','.join(bad)}")
    atoms.calc = calc
    opt = LBFGS(atoms, logfile=None)
    with contextlib.redirect_stdout(io.StringIO()):
        converged = opt.run(fmax=fmax, steps=max_steps)
    n_steps = opt.get_number_of_steps()
    energy = float(atoms.get_potential_energy())
    return energy, bool(converged), n_steps


def compute_adsorbate_reference_energy(
    adsorbate: Atoms,
    gas_ref_energies: Dict[str, float],
) -> float:
    """Sum per-atom reference energies for the adsorbate."""
    total = 0.0
    for symbol in adsorbate.get_chemical_symbols():
        if symbol not in gas_ref_energies:
            raise ValueError(
                f"Element '{symbol}' not in gas reference table. "
                f"Available: {list(gas_ref_energies.keys())}"
            )
        total += gas_ref_energies[symbol]
    return total


def process_single_cif(
    cif_path: str,
    calc,
    gas_ref_energies: Dict[str, float],
    ads_elements: Optional[List[str]] = None,
    ads_atom_indices: Optional[List[int]] = None,
    fmax: float = 0.05,
    max_steps: int = 500,
    save_relaxed: bool = False,
    output_dir: Optional[Path] = None,
) -> Dict:
    """Process one CIF file end-to-end."""
    cif_name = Path(cif_path).name
    result = {
        "cif_file": cif_name,
        "adsorbate_formula": None,
        "e_adslab": None,
        "e_slab": None,
        "e_adsorbate_ref": None,
        "e_ads": None,
        "converged_adslab": False,
        "converged_slab": False,
        "steps_adslab": 0,
        "steps_slab": 0,
        "n_atoms_total": 0,
        "n_atoms_slab": 0,
        "n_atoms_adsorbate": 0,
        "error": None,
    }

    try:
        adslab, _, adsorbate = prepare_systems_from_cif(
            cif_path,
            ads_elements=ads_elements,
            ads_atom_indices=ads_atom_indices,
        )

        result["n_atoms_total"] = len(adslab)
        result["n_atoms_adsorbate"] = len(adsorbate)
        result["adsorbate_formula"] = adsorbate.get_chemical_formula("hill")

        print(f"  Relaxing adslab ({len(adslab)} atoms)...")
        t0 = time.time()
        e_adslab, conv_adslab, steps_adslab = relax_system(adslab, calc, fmax, max_steps)
        t_adslab = time.time() - t0
        print(f"    E_adslab = {e_adslab:.4f} eV, converged={conv_adslab}, steps={steps_adslab}, time={t_adslab:.1f}s")

        slab = slab_from_relaxed_adslab(adslab)
        result["n_atoms_slab"] = len(slab)
        print(f"  Relaxing slab ({len(slab)} atoms)...")
        t0 = time.time()
        e_slab, conv_slab, steps_slab = relax_system(slab, calc, fmax, max_steps)
        t_slab = time.time() - t0
        print(f"    E_slab = {e_slab:.4f} eV, converged={conv_slab}, steps={steps_slab}, time={t_slab:.1f}s")

        e_ads_ref = compute_adsorbate_reference_energy(adsorbate, gas_ref_energies)
        e_ads = e_adslab - e_slab - e_ads_ref
        print(f"    E_adsorbate_ref = {e_ads_ref:.4f} eV")
        print(f"    ΔE_ads = {e_ads:.4f} eV")

        result.update({
            "e_adslab": e_adslab,
            "e_slab": e_slab,
            "e_adsorbate_ref": e_ads_ref,
            "e_ads": e_ads,
            "converged_adslab": conv_adslab,
            "converged_slab": conv_slab,
            "steps_adslab": steps_adslab,
            "steps_slab": steps_slab,
        })

        if save_relaxed and output_dir is not None:
            relaxed_dir = output_dir / "relaxed_structures"
            adslab_dir = relaxed_dir / "adslab"
            slab_dir = relaxed_dir / "slab"
            adslab_dir.mkdir(parents=True, exist_ok=True)
            slab_dir.mkdir(parents=True, exist_ok=True)
            stem = Path(cif_path).stem

            adslab.calc = None
            write_cif_with_tags(adslab, adslab_dir / f"{stem}_adslab.cif")

            slab.calc = None
            write_cif_with_tags(slab, slab_dir / f"{stem}_slab.cif")

    except Exception as e:
        result["error"] = str(e)
        print(f"  [ERROR] {e}")

    return result


def parse_elements(value: str) -> List[str]:
    return [s.strip() for s in value.split(",") if s.strip()]


def parse_indices(value: str) -> List[int]:
    return [int(s.strip()) for s in value.split(",") if s.strip()]


def infer_output_group(cif_files: List[Path]) -> str:
    """Infer a stable result folder name from input CIF file stems."""
    stems = [path.stem for path in cif_files]
    if not stems:
        return "cif_results"
    prefix = os.path.commonprefix(stems).rstrip("._-")
    return prefix or stems[0]


def main():
    parser = argparse.ArgumentParser(
        description="Compute adsorption energies from CIF files using UMA (FairchemCalculator)."
    )

    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--cif_path", type=str, help="Path to a single CIF file")
    input_group.add_argument("--cif_dir", type=str, help="Directory containing CIF files")

    parser.add_argument(
        "--ads_elements", type=str, default=None,
        help='Comma-separated adsorbate element symbols, e.g. "H" or "H,O"'
    )
    parser.add_argument(
        "--ads_atom_indices", type=str, default=None,
        help="Comma-separated atom indices of adsorbate atoms in the CIF"
    )

    parser.add_argument("--fmax", type=float, default=0.05, help="Force convergence (eV/A)")
    parser.add_argument("--max_steps", type=int, default=500, help="Max LBFGS steps")
    parser.add_argument("--model", type=str, default="uma-s-1p1", help="UMA model name")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--output_dir", type=str, default="relaxed")
    parser.add_argument(
        "--output_group", type=str, default=None,
        help="Subdirectory under output_dir for this CIF set. Defaults to the common CIF filename prefix."
    )
    parser.add_argument(
        "--no_output_group", action="store_true",
        help="Write directly to output_dir without adding a CIF-prefix subdirectory."
    )
    parser.add_argument("--save_relaxed", action="store_true", help="Save relaxed structures as .cif")

    args = parser.parse_args()

    ads_elements = parse_elements(args.ads_elements) if args.ads_elements else None
    ads_atom_indices = parse_indices(args.ads_atom_indices) if args.ads_atom_indices else None

    print(f"[INFO] Initializing calculator: model={args.model}, task=oc20, device={args.device}")
    calc = get_calculator(args.model, args.device)

    print("[INFO] Computing gas-phase reference energies from molecules...")
    gas_ref, mol_energies = compute_gas_reference_energies(calc, args.fmax, args.max_steps)
    print("[INFO] Per-atom chemical potentials:")
    for elem, e in gas_ref.items():
        print(f"  {elem}: {e:.6f} eV")

    if args.cif_path:
        cif_files = [Path(args.cif_path)]
    else:
        cif_dir = Path(args.cif_dir)
        cif_files = sorted(cif_dir.glob("*.cif"))
        if not cif_files:
            print(f"[ERROR] No CIF files found in {cif_dir}")
            return

    output_dir = Path(args.output_dir)
    if not args.no_output_group:
        output_group = args.output_group or infer_output_group(cif_files)
        if output_dir.name != output_group:
            output_dir = output_dir / output_group
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Output directory: {output_dir}")

    print(f"\n[INFO] Processing {len(cif_files)} CIF file(s)...")
    results = []
    for i, cif_path in enumerate(cif_files):
        print(f"\n[{i + 1}/{len(cif_files)}] {cif_path.name}")
        result = process_single_cif(
            str(cif_path),
            calc,
            gas_ref,
            ads_elements=ads_elements,
            ads_atom_indices=ads_atom_indices,
            fmax=args.fmax,
            max_steps=args.max_steps,
            save_relaxed=args.save_relaxed,
            output_dir=output_dir,
        )
        results.append(result)

    output_json = {
        "metadata": {
            "model": args.model,
            "task": "oc20",
            "fmax": args.fmax,
            "max_steps": args.max_steps,
            "gas_ref_energies": gas_ref,
            "gas_molecule_energies": mol_energies,
            "timestamp": datetime.now().isoformat(),
        },
        "results": results,
    }

    output_path = output_dir / "adsorption_energies.json"
    with open(output_path, "w") as f:
        json.dump(output_json, f, indent=2, cls=NumpyEncoder)

    n_total = len(results)
    n_errors = sum(1 for r in results if r["error"] is not None)
    n_converged = sum(1 for r in results if r["converged_adslab"] and r["converged_slab"])

    print(f"\n{'=' * 60}")
    print(f"[SUMMARY] {n_total} CIF(s) processed, {n_converged} fully converged, {n_errors} errors")
    print(f"[OUTPUT] {output_path}")

    if n_errors == 0:
        print("\n  {:30s} {:>12s} {:>12s} {:>12s}".format("CIF", "E_adslab", "E_slab", "ΔE_ads"))
        print("  " + "-" * 68)
        for r in results:
            print("  {:30s} {:12.4f} {:12.4f} {:12.4f}".format(
                r["cif_file"], r["e_adslab"], r["e_slab"], r["e_ads"]
            ))


if __name__ == "__main__":
    main()
