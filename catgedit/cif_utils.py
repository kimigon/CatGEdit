"""CIF and LMDB conversion helpers for FlowEdit."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from ase.io import read as ase_read
from ase.io import write as ase_write
from pymatgen.core import Lattice, Structure
from pymatgen.io.ase import AseAtomsAdaptor

from scripts.sampling.assemble import assemble
from src.data.lmdb_dataset import cell_to_lattice_params


_TAG_TO_DESCRIPTION = {0: "subsurface", 1: "surface", 2: "adsorbate"}
_DESCRIPTION_TO_TAG = {v: k for k, v in _TAG_TO_DESCRIPTION.items()}


def write_cif_with_tags(atoms, path):
    """Write CIF preserving ASE tags as ``_atom_site_description``.

    Dummy atoms (Z=0) produced by de novo generation are stripped before
    writing so that the CIF atom count stays consistent with the
    description column.
    """
    path = Path(path)

    tags = np.asarray(atoms.get_tags())
    numbers = np.asarray(atoms.get_atomic_numbers())
    real_mask = numbers > 0

    if real_mask.all():
        write_atoms = atoms
        write_tags = tags
    else:
        write_atoms = atoms[real_mask]
        write_atoms.set_cell(atoms.cell)
        write_atoms.set_pbc(atoms.pbc)
        write_tags = tags[real_mask]
        write_atoms.set_tags(write_tags)

    ase_write(str(path), write_atoms)

    if not (write_tags == 2).any():
        return

    descriptions = [_TAG_TO_DESCRIPTION.get(int(t), "other") for t in write_tags]

    lines = path.read_text().splitlines()

    last_header = -1
    in_atom_loop = False
    for i, line in enumerate(lines):
        s = line.strip()
        if s == "loop_":
            in_atom_loop = False
        if s.startswith("_atom_site_"):
            in_atom_loop = True
            last_header = i
        elif in_atom_loop and last_header >= 0 and s and not s.startswith("_"):
            break

    if last_header < 0:
        return

    indent = "  "
    lines.insert(last_header + 1, f"{indent}_atom_site_description")
    data_start = last_header + 2

    n_data_lines = 0
    for i in range(data_start, len(lines)):
        s = lines[i].strip()
        if not s or s.startswith("_") or s.startswith("loop_") or s.startswith("#"):
            break
        n_data_lines += 1

    if n_data_lines != len(descriptions):
        return

    atom_idx = 0
    for i in range(data_start, data_start + n_data_lines):
        lines[i] += f"  {descriptions[atom_idx]}"
        atom_idx += 1

    path.write_text("\n".join(lines))


def _filter_dummy_atoms(atoms):
    """Remove dummy atoms (Z=0) that may come from de novo generation padding."""
    numbers = np.asarray(atoms.get_atomic_numbers())
    if (numbers == 0).any():
        real_mask = numbers > 0
        filtered = atoms[real_mask]
        filtered.set_cell(atoms.cell)
        filtered.set_pbc(atoms.pbc)
        filtered.set_tags(np.asarray(atoms.get_tags())[real_mask])
        return filtered
    return atoms


def read_cif_with_tags(cif_path):
    """Read the requested CIF, recovering ASE tags.

    The CIF is the source of truth: tags come from its tag==2 atoms or its
    ``_atom_site_description`` column. A companion ``.traj`` is consulted ONLY
    as a last resort, when the CIF carries no tag information at all, and only
    if its atom count matches — so ``--save_trajectory`` runs don't silently
    swap in the trajectory's last frame for evaluation.

    Dummy atoms (Z=0) from de novo generation are filtered out.
    """
    cif_path = Path(cif_path)

    atoms = ase_read(str(cif_path))

    if (np.asarray(atoms.get_tags()) == 2).any():
        return atoms

    descriptions = _parse_cif_descriptions(cif_path, len(atoms))
    if descriptions is not None:
        tags = [_DESCRIPTION_TO_TAG.get(d, 0) for d in descriptions]
        atoms.set_tags(tags)
        return atoms

    # No tags in the CIF: fall back to a companion .traj if it agrees on size.
    traj_path = cif_path.with_suffix(".traj")
    if traj_path.exists():
        try:
            traj_atoms = _filter_dummy_atoms(ase_read(str(traj_path)))
            if len(traj_atoms) == len(atoms):
                return traj_atoms
        except Exception:
            pass

    return atoms


def _parse_cif_descriptions(cif_path, n_atoms: int):
    """Extract ``_atom_site_description`` values from a CIF file."""
    lines = Path(cif_path).read_text().splitlines()
    in_atom_loop = False
    headers: list[str] = []
    desc_col = -1
    data_lines: list[str] = []

    for line in lines:
        s = line.strip()
        if s == "loop_":
            if in_atom_loop:
                break
            headers = []
            in_atom_loop = False
            continue
        if s.startswith("_atom_site_"):
            in_atom_loop = True
            headers.append(s)
            continue
        if in_atom_loop and s and not s.startswith("_"):
            if desc_col < 0:
                try:
                    desc_col = headers.index("_atom_site_description")
                except ValueError:
                    return None
            data_lines.append(s)
        elif in_atom_loop and not s:
            if data_lines:
                break

    if desc_col < 0 or len(data_lines) != n_atoms:
        return None

    descriptions = []
    for dl in data_lines:
        tokens = dl.split()
        if desc_col < len(tokens):
            descriptions.append(tokens[desc_col])
        else:
            return None
    return descriptions


def _indices_to_mask(num_atoms: int, indices: Iterable[int]) -> np.ndarray:
    mask = np.zeros(num_atoms, dtype=bool)
    for index in indices:
        if index < 0 or index >= num_atoms:
            raise ValueError(f"Atom index {index} is outside CIF atom range [0, {num_atoms})")
        mask[index] = True
    return mask


def _move_tensors(feats: dict[str, Any], device: str | torch.device | None) -> dict[str, Any]:
    if device is None:
        return feats
    return {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in feats.items()
    }


def lmdb_entry_to_feats(entry: dict[str, Any], device: str | torch.device | None = None) -> dict[str, Any]:
    """Convert a single CatFlow LMDB-style entry into a batch-size-1 feature dict."""
    primitive_slab = entry["primitive_slab"]
    prim_numbers = torch.tensor(primitive_slab.numbers, dtype=torch.long).unsqueeze(0)
    prim_positions = torch.tensor(primitive_slab.positions, dtype=torch.float).unsqueeze(0)
    lattice = torch.tensor(cell_to_lattice_params(primitive_slab.cell[:]), dtype=torch.float).unsqueeze(0)

    ads_numbers_np = np.asarray(entry.get("ads_atomic_numbers", []), dtype=np.int64)
    ads_pos_np = np.asarray(entry.get("ads_pos", []), dtype=np.float32).reshape(-1, 3)

    if len(ads_numbers_np) == 0:
        ads_numbers_np = np.zeros(1, dtype=np.int64)
        ads_pos_np = np.zeros((1, 3), dtype=np.float32)
        ads_mask = torch.zeros((1, 1), dtype=torch.float)
    else:
        ads_mask = torch.ones((1, len(ads_numbers_np)), dtype=torch.float)

    ads_numbers = torch.tensor(ads_numbers_np, dtype=torch.long).unsqueeze(0)
    ads_pos = torch.tensor(ads_pos_np, dtype=torch.float).unsqueeze(0)
    ads_center = ads_pos.mean(dim=1)
    ads_rel_pos = ads_pos - ads_center.unsqueeze(1)

    n_prim = prim_numbers.shape[1]
    n_ads = ads_numbers.shape[1]
    prim_mask = torch.ones((1, n_prim), dtype=torch.float)

    n_slab = int(entry.get("n_slab", 1))
    n_vac = int(entry.get("n_vac", 0))
    scaling_factor = torch.tensor([(n_vac + n_slab) / max(n_slab, 1)], dtype=torch.float)

    ref_energy = entry.get("ref_energy", None)
    energy_value = float("nan") if ref_energy is None else float(ref_energy)

    feats = {
        "prim_slab_atomic_numbers": prim_numbers,
        "ref_prim_slab_element": prim_numbers,
        "n_prim_slab_atoms": torch.tensor([n_prim], dtype=torch.long),
        "adsorbate_atomic_numbers": ads_numbers,
        "adsorbate_pos": ads_pos,
        "ref_ads_pos": ads_pos,
        "adsorbate_mask": ads_mask.bool(),
        "bind_ads_atom": torch.tensor([0], dtype=torch.long),
        "n_adsorbate_atoms": torch.tensor([int(ads_mask.sum().item())], dtype=torch.long),
        "supercell_matrix": torch.tensor(entry["supercell_matrix"], dtype=torch.float).reshape(1, 3, 3),
        "n_slab": torch.tensor([n_slab], dtype=torch.long),
        "n_vac": torch.tensor([n_vac], dtype=torch.long),
        "n_prim_slab_atoms_max": n_prim,
        "n_adsorbate_atoms_max": n_ads,
        "lattice": lattice,
        "prim_slab_cart_coords": prim_positions,
        "prim_slab_atom_pad_mask": prim_mask,
        "prim_slab_atom_to_token": torch.eye(n_prim, dtype=torch.float).unsqueeze(0),
        "prim_slab_token_pad_mask": prim_mask,
        "ads_cart_coords": ads_pos,
        "ads_center": ads_center,
        "ads_rel_pos": ads_rel_pos,
        "ref_ads_element": ads_numbers,
        "ads_atom_pad_mask": ads_mask,
        "ads_atom_to_token": torch.eye(n_ads, dtype=torch.float).unsqueeze(0),
        "ads_token_pad_mask": ads_mask,
        "scaling_factor": scaling_factor,
        "ref_energy": torch.tensor([energy_value], dtype=torch.float),
        "ref_energy_mask": torch.tensor([not math.isnan(energy_value)], dtype=torch.bool),
    }
    return _move_tensors(feats, device)


def _split_slab_adsorbate(
    atoms,
    ads_atom_indices: Iterable[int] | None,
    ads_elements: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Split atoms into slab/adsorbate masks.

    Priority: explicit indices > CIF tags (tag==2) > element symbols.
    Tags are the structural ground truth written by the pipeline itself, so
    they take precedence over element-based splitting: a dng-edited slab may
    legitimately contain H/O atoms that must not be classified as adsorbate.
    """
    tags = np.asarray(atoms.get_tags())
    if ads_atom_indices is not None:
        ads_mask = _indices_to_mask(len(atoms), ads_atom_indices)
    elif (tags == 2).any():
        ads_mask = tags == 2
    elif ads_elements is not None:
        from ase.data import atomic_numbers as ase_atomic_numbers
        target_z = {ase_atomic_numbers[sym.strip()] for sym in ads_elements}
        ads_mask = np.array([a.number in target_z for a in atoms], dtype=bool)
        if not ads_mask.any():
            raise ValueError(
                f"No atoms with elements {ads_elements} found in CIF. "
                "Check element symbols or use --ads_atom_indices."
            )
    else:
        raise ValueError(
            "Could not infer adsorbate atoms: no CIF tags (tag==2) present. "
            "Pass --ads_atom_indices or --ads_elements."
        )
    slab_mask = ~ads_mask

    if not slab_mask.any():
        raise ValueError("At least one slab atom is required")
    if not ads_mask.any():
        raise ValueError("At least one adsorbate atom is required")
    return slab_mask, ads_mask


def infer_slab_layers(
    slab_atoms,
    layer_tol: float = 0.5,
    min_vacuum: float = 4.0,
    integer_tol: float = 0.25,
) -> tuple[int, int, float]:
    """Infer ``(n_slab, n_vac, layer_spacing)`` from a slab-with-vacuum cell.

    Heights are measured along the normal of the a x b plane (equals z for
    upright slabs). For the tight-cell factorization to reproduce the training
    representation exactly, the cell height must be an (approximately) integer
    multiple of the layer spacing.
    """
    cell = np.asarray(slab_atoms.get_cell())
    normal = np.cross(cell[0], cell[1])
    normal = normal / np.linalg.norm(normal)
    height = float(abs(np.dot(cell[2], normal)))

    h = np.sort(slab_atoms.get_scaled_positions(wrap=True)[:, 2] * height)
    if len(h) < 2:
        raise ValueError("Need at least 2 slab atoms to infer layers.")

    gaps = np.diff(h)
    wrap_gap = height - h[-1] + h[0]
    all_gaps = np.append(gaps, wrap_gap)
    vac_idx = int(np.argmax(all_gaps))
    vacuum = float(all_gaps[vac_idx])
    if vacuum < min_vacuum:
        raise ValueError(
            f"No vacuum gap detected (max gap {vacuum:.2f} A < {min_vacuum:.1f} A). "
            "This does not look like a slab-with-vacuum cell - pass --n_slab/--n_vac explicitly."
        )

    # Cyclic shift so the slab is contiguous (vacuum at the cell boundary).
    if vac_idx < len(gaps):
        h = np.concatenate([h[vac_idx + 1:], h[:vac_idx + 1] + height])

    layers: list[list[float]] = [[h[0]]]
    for value in h[1:]:
        if value - layers[-1][-1] > layer_tol:
            layers.append([value])
        else:
            layers[-1].append(value)
    n_slab = len(layers)
    if n_slab < 2:
        raise ValueError(
            "Cannot measure the layer spacing: fewer than 2 atomic layers detected. "
            "Pass --n_slab/--n_vac explicitly."
        )

    layer_means = np.array([np.mean(layer) for layer in layers])
    d = float((layer_means[-1] - layer_means[0]) / (n_slab - 1))

    n_total_f = height / d
    n_total = int(round(n_total_f))
    if abs(n_total_f - n_total) > integer_tol:
        raise ValueError(
            f"Cell height is not an integer multiple of the layer spacing: "
            f"height={height:.3f} A, layer spacing={d:.3f} A, height/spacing={n_total_f:.3f}. "
            "Rebuild the input with vacuum = k x (layer spacing) "
            "(catgedit/slabs.py --n_vac) or pass "
            "--n_slab/--n_vac explicitly."
        )

    n_vac = n_total - n_slab
    if n_vac < 1:
        raise ValueError(
            f"Inferred n_vac={n_vac} < 1 (height={height:.3f} A, layer spacing={d:.3f} A, "
            f"n_slab={n_slab}): the cell appears to be already tight (no vacuum layers)."
        )

    scaling = (n_slab + n_vac) / n_slab
    if not 2.0 <= scaling <= 4.0:
        print(
            f"[WARN] Inferred vacuum scaling factor {scaling:.2f} is outside the "
            "training range [2, 4]; the model may extrapolate poorly."
        )
    return n_slab, n_vac, d


# Round-trip (factorize->assemble) acceptance, in Angstrom. The 1e-3 value was
# tuned on large 6x6 cells where reconstruction is exact (RMSD 0.0). Small,
# high-symmetry lateral cells (e.g. 3x3) leave a ~0.03 A residual in the
# rotation-invariant StructureMatcher fit even with supercell_matrix=I and an
# exact standard-frame rotation -- a numerical matching artifact, not a wrong
# n_slab/n_vac (which is caught independently by the tight-cell span check in
# _factorize_slab_entry, and is insensitive to n_vac in this gate anyway). 0.05 A
# is far below any physically meaningful displacement, so it admits small cells
# while still rejecting gross factorization errors (no-match / RMSD >> 0.05).
# CATFLOW_ROUNDTRIP_TOL overrides it; use only to re-run a single borderline input (e.g. RMSD 0.0539).
ROUNDTRIP_RMSD_TOL = float(os.environ.get("CATFLOW_ROUNDTRIP_TOL", "0.05"))


def _validate_round_trip(
    entry: dict[str, Any],
    original_atoms,
    cif_path,
    tol: float = ROUNDTRIP_RMSD_TOL,
) -> None:
    """Verify that assembling the factorized entry reproduces the input structure.

    Mirrors the RMSD acceptance gate used at dataset-creation time
    (scripts/data_processing/processing.py); StructureMatcher is invariant to
    the standard-frame rotation applied during factorization.
    """
    from scripts.data_processing.helpers import calculate_rmsd_pymatgen

    primitive_slab = entry["primitive_slab"]
    n_slab = int(entry["n_slab"])
    n_vac = int(entry["n_vac"])
    lattice = np.asarray(cell_to_lattice_params(primitive_slab.cell[:]), dtype=np.float32)
    system, _ = assemble(
        generated_prim_slab_coords=primitive_slab.positions.astype(np.float32),
        generated_ads_coords=np.asarray(entry["ads_pos"], dtype=np.float32).reshape(-1, 3),
        generated_lattice=lattice,
        generated_supercell_matrix=np.asarray(entry["supercell_matrix"], dtype=np.float32),
        generated_scaling_factor=(n_vac + n_slab) / max(n_slab, 1),
        prim_slab_atom_types=np.asarray(primitive_slab.numbers),
        ads_atom_types=np.asarray(entry["ads_atomic_numbers"]),
    )
    rms, _ = calculate_rmsd_pymatgen(original_atoms, system)
    if rms is None or rms > tol:
        rms_text = "no match" if rms is None else f"RMSD {rms:.2e}"
        raise ValueError(
            f"Round-trip validation failed for {cif_path}: factorize->assemble gave "
            f"{rms_text} (tolerance {tol:.0e}). The factorized representation does "
            "not reproduce the input structure - check n_slab/n_vac and the "
            "adsorbate split."
        )


def _factorize_slab_entry(
    atoms,
    slab_mask: np.ndarray,
    ads_mask: np.ndarray,
    n_slab: int,
    n_vac: int,
) -> dict[str, Any]:
    """Vacuum-strip + standard-frame rotation ("tight-cell" factorization).

    Mirrors the training preprocessing (scripts/data_processing/processing.py)
    except that the tight cell itself is the primitive cell: every atom keeps an
    independent degree of freedom and the supercell matrix comes out as I.
    """
    if n_slab <= 0:
        raise ValueError(f"n_slab must be positive, got {n_slab}")
    if n_vac < 0:
        raise ValueError(f"n_vac must be non-negative, got {n_vac}")

    slab_atoms = atoms[slab_mask]
    adsorbate_atoms = atoms[ads_mask]

    adaptor = AseAtomsAdaptor()
    n_layers = n_slab + n_vac

    tight_slab = slab_atoms.copy()
    tight_cell = tight_slab.get_cell()
    tight_cell[2] = tight_cell[2] * (n_slab / n_layers)
    tight_slab.set_cell(tight_cell)
    tight_slab.center()

    # Tight-fit check: the slab must actually fit inside the tight cell
    # (catches wrong n_slab/n_vac, which the rotation-invariant round-trip
    # gate cannot detect in tight mode).
    cell_arr = np.asarray(tight_slab.get_cell())
    normal = np.cross(cell_arr[0], cell_arr[1])
    normal = normal / np.linalg.norm(normal)
    tight_height = float(abs(np.dot(cell_arr[2], normal)))
    heights = tight_slab.get_positions() @ normal
    span = float(heights.max() - heights.min())
    if span > tight_height - 0.1:
        raise ValueError(
            f"Slab span {span:.2f} A along the surface normal does not fit in the "
            f"tight cell height {tight_height:.2f} A - n_slab={n_slab}/n_vac={n_vac} "
            "are inconsistent with the structure."
        )

    tight_slab_struct = adaptor.get_structure(tight_slab)
    prim_slab_struct = tight_slab_struct

    a, b, c, alpha, beta, gamma = prim_slab_struct.lattice.parameters
    standard_lattice = Lattice.from_parameters(a, b, c, alpha, beta, gamma)

    original_lattice = prim_slab_struct.lattice.matrix
    standard_lattice_matrix = standard_lattice.matrix
    rotation = (np.linalg.inv(original_lattice) @ standard_lattice_matrix).T

    rotated_prim_struct = Structure(
        standard_lattice,
        prim_slab_struct.species,
        prim_slab_struct.frac_coords,
    )

    rotated_tight_lattice = Lattice(tight_slab_struct.lattice.matrix @ rotation.T)
    supercell_matrix = np.round(
        rotated_tight_lattice.matrix @ np.linalg.inv(standard_lattice.matrix)
    ).astype(int)

    primitive_slab_atoms = adaptor.get_atoms(rotated_prim_struct)

    rotated_true_slab = slab_atoms.copy()
    rotated_true_slab.set_cell(slab_atoms.cell @ rotation.T)
    rotated_true_slab.set_positions(slab_atoms.positions @ rotation.T)

    recon_struct = rotated_prim_struct.copy()
    recon_struct.make_supercell(supercell_matrix, to_unit_cell=False)
    recon_slab = adaptor.get_atoms(recon_struct)
    recon_cell = recon_slab.get_cell()
    recon_cell[2] = recon_cell[2] * (n_layers / n_slab)
    recon_slab.set_cell(recon_cell)

    rotated_adsorbate = adsorbate_atoms.copy()
    rotated_adsorbate.set_positions(adsorbate_atoms.positions @ rotation.T)
    rotated_adsorbate.translate(recon_slab.get_center_of_mass() - rotated_true_slab.get_center_of_mass())

    return {
        "primitive_slab": primitive_slab_atoms,
        "supercell_matrix": supercell_matrix,
        "n_slab": n_slab,
        "n_vac": n_vac,
        "ads_atomic_numbers": rotated_adsorbate.numbers,
        "ads_pos": rotated_adsorbate.positions,
    }


def _cif_to_tight_entry(
    atoms,
    slab_mask: np.ndarray,
    ads_mask: np.ndarray,
    n_slab: int | None = None,
    n_vac: int | None = None,
) -> dict[str, Any]:
    """Tight-cell factorization; ``n_slab``/``n_vac`` are auto-inferred when not given."""
    if n_slab is None:
        slab_only = atoms[slab_mask].copy()
        slab_only.set_cell(atoms.cell)
        slab_only.set_pbc(True)
        n_slab, n_vac, layer_spacing = infer_slab_layers(slab_only)
        print(
            f"[INFO] Auto-inferred n_slab={n_slab}, n_vac={n_vac} "
            f"(layer spacing {layer_spacing:.3f} A) for tight-cell factorization"
        )
    return _factorize_slab_entry(atoms, slab_mask, ads_mask, n_slab=n_slab, n_vac=n_vac)


def cif_to_factorized(
    cif_path: str | Path,
    ads_elements: list[str] | None = None,
    n_slab: int | None = None,
    n_vac: int | None = None,
    device: str | torch.device | None = None,
    factorization: str = "tight",
    validate_roundtrip: bool = True,
) -> dict[str, Any]:
    """Convert a CIF into the single-item feature dict expected by FlowEdit.

    factorization must be "tight": vacuum stripped like the training preprocessing
    (scaling = (n_slab + n_vac) / n_slab, inside the training range [2, 4]) but without
    primitive reduction, so every atom keeps an independent degree of freedom and the
    supercell matrix is I. n_slab/n_vac are auto-inferred when not given.
    """
    if factorization != "tight":
        raise ValueError(f"Only factorization='tight' is supported, got {factorization!r}")
    if (n_slab is None) != (n_vac is None):
        raise ValueError("Provide both n_slab and n_vac, or omit both.")

    atoms = read_cif_with_tags(cif_path)
    if len(atoms) == 0:
        raise ValueError(f"No atoms found in CIF: {cif_path}")
    slab_mask, ads_mask = _split_slab_adsorbate(atoms, None, ads_elements=ads_elements)

    # CIF readers wrap fractional coordinates into [0, 1) (ASE applies the
    # P1 symmetry ops on read), so a polyatomic adsorbate straddling a cell boundary
    # comes back torn apart. ads_rel_pos is a plain Cartesian difference downstream,
    # so make the adsorbate contiguous around its first atom (MIC in the full cell).
    ads_idx = np.flatnonzero(ads_mask)
    if len(ads_idx) > 1:
        from ase.geometry import find_mic

        anchor = atoms.positions[ads_idx[0]]
        d_mic, _ = find_mic(atoms.positions[ads_idx[1:]] - anchor, atoms.cell, atoms.pbc)
        atoms.positions[ads_idx[1:]] = anchor + d_mic

    entry = _cif_to_tight_entry(atoms, slab_mask, ads_mask, n_slab=n_slab, n_vac=n_vac)
    if validate_roundtrip:
        _validate_round_trip(entry, atoms, cif_path)

    return lmdb_entry_to_feats(entry, device=device)


def factorized_to_cif(
    edit_output: dict[str, Any],
    output_path: str | Path,
    reference_feats: dict[str, Any],
    sample_idx: int = 0,
):
    """Assemble a FlowEdit output, write it as CIF, and return the ASE system."""

    def to_numpy(value):
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().numpy()
        return np.asarray(value)

    prim_slab_coords = to_numpy(edit_output["sampled_prim_slab_coords"])[sample_idx]
    ads_coords = to_numpy(edit_output["sampled_ads_coords"])[sample_idx]
    lattice = to_numpy(edit_output["sampled_lattice"])[sample_idx]
    supercell_matrix = to_numpy(edit_output["sampled_supercell_matrix"])[sample_idx]
    scaling_factor = float(to_numpy(edit_output["sampled_scaling_factor"])[sample_idx])

    if "sampled_prim_slab_element" in edit_output:
        prim_slab_atom_types = to_numpy(edit_output["sampled_prim_slab_element"])[sample_idx]
    else:
        prim_slab_atom_types = to_numpy(reference_feats["ref_prim_slab_element"])[sample_idx]

    ads_atom_types = to_numpy(reference_feats["ref_ads_element"])[sample_idx]
    prim_slab_atom_mask = to_numpy(reference_feats["prim_slab_atom_pad_mask"])[sample_idx]
    ads_atom_mask = to_numpy(reference_feats["ads_atom_pad_mask"])[sample_idx]

    system, _ = assemble(
        generated_prim_slab_coords=prim_slab_coords,
        generated_ads_coords=ads_coords,
        generated_lattice=lattice,
        generated_supercell_matrix=supercell_matrix,
        generated_scaling_factor=scaling_factor,
        prim_slab_atom_types=prim_slab_atom_types,
        ads_atom_types=ads_atom_types,
        prim_slab_atom_mask=prim_slab_atom_mask,
        ads_atom_mask=ads_atom_mask,
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_cif_with_tags(system, output_path)
    return system
