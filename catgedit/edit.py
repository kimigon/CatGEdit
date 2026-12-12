"""FlowEdit CLI: edit the top slab layers of an adsorbate+slab CIF toward a target adsorption energy.

One input (--cif_path) or many under one checkpoint load (--cif_manifest, as scripts/edit_sweep.sh
runs it). Writes <output_dir>/<stem>_<i>.cif, edit_mask.json (edit sites per batch) and flow_repair_manifest.json
(CIFs whose buried adsorbate was fixed by a retry re-edit). Defaults = the paper editing settings.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

from scripts.sampling.assemble import assemble
from catgedit.cif_utils import cif_to_factorized, factorized_to_cif
from src.models.loss.validation import _structural_validity
from src.module.effcat_module import EffCatModule

_torch_load = torch.load


def _torch_load_full(*args, **kwargs):
    # the checkpoint pickles OmegaConf hparams; torch >= 2.6 defaults to weights_only=True
    kwargs["weights_only"] = False
    return _torch_load(*args, **kwargs)


torch.load = _torch_load_full


def parse_element_list(value: str | None) -> list[str] | None:
    """'H,O,C' -> ['H', 'O', 'C']."""
    if value is None or value.strip() == "":
        return None
    return [s.strip() for s in value.split(",") if s.strip()]


def resolve_elem_bias_allowed(spec: str | None) -> torch.Tensor | None:
    """Comma-separated element symbols -> (100,) bool mask (class i <-> Z = i + 1)."""
    symbols = parse_element_list(spec)
    if symbols is None:
        return None
    from ase.data import atomic_numbers as ase_atomic_numbers
    mask = torch.zeros(100, dtype=torch.bool)
    for sym in symbols:
        z = ase_atomic_numbers.get(sym)
        if z is None or not 1 <= z <= 100:
            raise ValueError(f"Unknown element symbol in --elem_bias_set: '{sym}'")
        mask[z - 1] = True
    return mask


def expand_feats(feats: dict, n: int) -> dict:
    """Repeat batch-size-1 features along dim 0 to create a batch of size *n*."""
    if n == 1:
        return feats
    return {
        key: value.repeat_interleave(n, dim=0) if isinstance(value, torch.Tensor) else value
        for key, value in feats.items()
    }


def prim_cell(feats: dict) -> np.ndarray:
    """Lattice vectors of the primitive slab in the frame its coordinates live in: pymatgen's
    Lattice.from_parameters (c along z), the frame cif_utils, processing.py and assemble.py build.
    Not ASE's cellpar_to_cell (a along x): with that cell, or with z taken as the height, a cell whose
    c is tilted off the surface normal gets the wrong periodic images and a tilted 'top' cut."""
    from pymatgen.core import Lattice
    return Lattice.from_parameters(*map(float, feats["lattice"][0].detach().cpu().numpy())).matrix


def build_atom_edit_mask(
    feats: dict,
    mask_layers: str | None = None,
    mask_layers_mode: str = "cluster",
) -> torch.Tensor:
    """(1, N) bool mask of the primitive-slab atoms to edit (all atoms if mask_layers is empty).

    mask_layers "top:N" | "bottom:N" | "top:1/3": layers by height along the surface normal; a fraction counts
    layers clustered at 0.5 A gaps (mask_layers_mode "cluster", rounded up, >= 1 layer) or cuts that fraction of
    the slab thickness ("span", robust on stepped surfaces whose heights are continuous).
    """
    valid_mask = feats["prim_slab_atom_pad_mask"].detach().cpu().bool()
    edit_mask = torch.zeros_like(valid_mask)

    if mask_layers:
        side, _, count = mask_layers.partition(":")
        side = side.strip().lower()
        frac: float | None = None
        try:
            n_layers = int(count)
        except ValueError:
            n_layers = 0
            num, sep, den = count.partition("/")
            if sep:
                try:
                    frac = float(num) / float(den)
                except (ValueError, ZeroDivisionError):
                    frac = None
        bad_int = frac is None and n_layers < 1
        bad_frac = frac is not None and not 0.0 < frac <= 1.0
        if side not in ("top", "bottom") or bad_int or bad_frac:
            raise ValueError(
                f"mask_layers must be 'top:N', 'bottom:N', or a fraction like 'top:1/3', "
                f"got {mask_layers!r}"
            )
        # height along the surface normal a x b (not z: z is the c direction in this frame)
        cell = prim_cell(feats)
        normal = np.cross(cell[0], cell[1])
        normal *= np.sign(normal @ cell[2]) / np.linalg.norm(normal)        # pointing to the vacuum side (+c)
        z = feats["prim_slab_cart_coords"][0].detach().cpu().numpy() @ normal
        z_valid = z[valid_mask[0].numpy()]
        reps: list[float] = []  # layer heights (ascending); assumes in-layer corrugation < 0.5 A < layer spacing
        for v in np.sort(z_valid):
            if not reps or v - reps[-1] > 0.5:
                reps.append(float(v))
            else:
                reps[-1] = float(v)

        if frac is not None and mask_layers_mode == "span":
            lo, hi = float(z_valid.min()), float(z_valid.max())
            span = hi - lo
            cut = (hi - frac * span) if side == "top" else (lo + frac * span)
            layer_mask = torch.tensor(
                (z >= cut - 1e-9) if side == "top" else (z <= cut + 1e-9), dtype=torch.bool
            )
            edit_mask[0, : layer_mask.shape[0]] |= layer_mask
            n_sel = int((layer_mask & valid_mask[0, : layer_mask.shape[0]]).sum())
            print(f"[INFO] mask_layers={mask_layers} (span): thickness {span:.2f} A, "
                  f"cut at z={cut:.2f}, {n_sel}/{int(valid_mask[0].sum())} atoms "
                  f"({len(reps)} layers by 0.5 A clustering, for reference)")
        else:
            if frac is not None:
                n_layers = max(1, int(np.ceil(len(reps) * frac)))
            if n_layers > len(reps):
                print(f"[WARN] mask_layers={mask_layers}: only {len(reps)} layers found; selecting all.")
                n_layers = len(reps)
            if frac is not None and len(reps) == 1 and int(valid_mask[0].sum()) > 4:
                print(f"[WARN] mask_layers={mask_layers}: layer clustering collapsed to ONE layer "
                      f"({int(valid_mask[0].sum())} atoms) — the whole slab will be edited. "
                      f"Use --mask_layers_mode span to cut by thickness instead.")
            selected = set(range(len(reps) - n_layers, len(reps)) if side == "top" else range(n_layers))
            layer_of = np.abs(z[:, None] - np.array(reps)[None, :]).argmin(axis=1)
            layer_mask = torch.tensor(np.isin(layer_of, list(selected)), dtype=torch.bool)
            edit_mask[0, : layer_mask.shape[0]] |= layer_mask
            print(f"[INFO] mask_layers={mask_layers}: {len(reps)} layers detected, "
                  f"selected layer z={[round(reps[i], 2) for i in sorted(selected)]}")

    edit_mask &= valid_mask
    if not edit_mask.any():
        edit_mask = valid_mask.clone()
        print("[INFO] No edit mask specified; editing all primitive slab atoms.")

    n_edit = int(edit_mask[0].sum().item())
    n_total = int(valid_mask[0].sum().item())
    print(f"[INFO] Editing {n_edit}/{n_total} primitive slab atoms")
    return edit_mask


def output_path_for_index(output_dir: Path, output_name: str, edit_idx: int, num_edits: int) -> Path:
    path = output_dir / output_name
    if num_edits <= 1:
        return path
    suffix = path.suffix or ".cif"
    stem = path.stem if path.suffix else path.name
    return path.with_name(f"{stem}_{edit_idx}{suffix}")


def _np(value):
    return value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)


def _ads_site_ok(out: dict, feats: dict, idx: int) -> bool:
    """True if sample idx's adsorbate is NOT buried (passes the ads-site check).

    Falls back to True on assembly failure so a degenerate cell is left for the
    normal structural-validity stage rather than triggering a pointless repair."""
    try:
        system, _ = assemble(
            generated_prim_slab_coords=_np(out["sampled_prim_slab_coords"])[idx],
            generated_ads_coords=_np(out["sampled_ads_coords"])[idx],
            generated_lattice=_np(out["sampled_lattice"])[idx],
            generated_supercell_matrix=_np(out["sampled_supercell_matrix"])[idx],
            generated_scaling_factor=float(_np(out["sampled_scaling_factor"])[idx]),
            prim_slab_atom_types=_np(out["sampled_prim_slab_element"])[idx],
            ads_atom_types=_np(feats["ref_ads_element"])[idx],
            prim_slab_atom_mask=_np(feats["prim_slab_atom_pad_mask"])[idx],
            ads_atom_mask=_np(feats["ads_atom_pad_mask"])[idx],
        )
        _, details = _structural_validity(system, return_details=True, check_ads_site=True)
        return bool(details.get("ads_site_ok", True))
    except Exception:
        return True


def _subset_feats(feats: dict, idx: torch.Tensor, batch: int) -> dict:
    """Row-select a feats dict for the given batch-local sample indices."""
    return {
        key: value.index_select(0, idx.to(value.device))
        if isinstance(value, torch.Tensor) and value.ndim >= 1 and value.shape[0] == batch
        else value
        for key, value in feats.items()
    }


def retry_repair_adsorbate(edit, out, feats, batch_mask, batch_energy, source_energy, current_batch, args):
    """Fully re-edit buried (ads-site failing) samples with fresh noise, up to --ads_retry_max attempts.
    A sample is replaced only when its re-edit is no longer buried; the rest keep the original output (and
    fall to the ads-site filter downstream). Returns (out, batch-local indices that were fixed)."""
    try:
        buried = [i for i in range(current_batch) if not _ads_site_ok(out, feats, i)]
        if not buried:
            return out, set()
        n_buried_initial = len(buried)
        swap_keys = [
            key for key, value in out.items()
            if isinstance(value, torch.Tensor) and (key.startswith("sampled_") or key == "elem_edit_mask")
        ]
        out = {**out, **{key: out[key].clone() for key in swap_keys}}
        fixed_set = set()
        attempts_used = 0
        for attempt in range(1, args.ads_retry_max + 1):
            attempts_used = attempt
            idx = torch.tensor(buried, dtype=torch.long)
            sub_feats = _subset_feats(feats, idx, current_batch)
            rep = edit(
                feats=sub_feats,
                atom_edit_mask=batch_mask.index_select(0, idx.to(batch_mask.device)),
                target_energy=batch_energy.index_select(0, idx.to(batch_energy.device)),
                source_energy=(None if source_energy is None
                               else source_energy.index_select(0, idx.to(source_energy.device))),
            )
            still_buried = []
            for j, i in enumerate(buried):
                if _ads_site_ok(rep, sub_feats, j):
                    for key in swap_keys:
                        out[key][i] = rep[key][j]
                    fixed_set.add(i)
                else:
                    still_buried.append(i)
            buried = still_buried
            if not buried:
                break
        print(f"[INFO] retry-repair: {n_buried_initial} buried, re-edited over {attempts_used} "
              f"attempt(s), fixed {len(fixed_set)}, {len(buried)} left buried "
              f"(max attempts {args.ads_retry_max})")
        return out, fixed_set
    except Exception as e:
        print(f"[WARNING] retry-repair skipped (fell back to unrepaired output): {e}")
        return out, set()


def main():
    parser = argparse.ArgumentParser(description="Run FlowEdit with a conditional CatGEdit checkpoint.")
    parser.add_argument("--checkpoint", required=True, type=str, help="CatGEdit Lightning checkpoint")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--cif_path", type=str, help="Input CIF (adsorbate atoms tagged 2, or see --ads_elements)")
    input_group.add_argument("--cif_manifest", type=str,
                             help="JSON list of per-input argument overrides (cif_path, target_energy, source_energy, "
                                  "guidance_scale, t0, num_steps, output_dir, output_name, n_slab, n_vac, ...), edited "
                                  "under one checkpoint load; per-entry status goes to <manifest>.result.json.")
    parser.add_argument("--ads_elements", type=str, default=None,
                        help='Adsorbate element symbols, e.g. "O,H", used when the CIF has no tag-2 atoms')
    parser.add_argument("--n_slab", type=int, default=None, help="Slab layers (default: inferred)")
    parser.add_argument("--n_vac", type=int, default=None, help="Vacuum layers (default: inferred)")

    parser.add_argument("--mask_layers", type=str, default="top:1/3",
                        help="Edited slab atoms: 'top:N', 'bottom:N' or a fraction like 'top:1/3'")
    parser.add_argument("--mask_layers_mode", choices=["cluster", "span"], default="cluster",
                        help="Fractional --mask_layers: 'cluster' counts layers (0.5 A gaps), 'span' cuts by thickness")

    parser.add_argument("--target_energy", type=float, default=None,
                        help="Target adsorption energy in eV (required unless every manifest entry has one)")
    parser.add_argument("--source_energy", type=float, default=None,
                        help="Adsorption energy of the input in eV (source condition)")
    parser.add_argument("--t0", type=float, default=0.6, help="Edit start time in [0, 1) (1 = clean input)")
    parser.add_argument("--num_steps", type=int, default=120, help="Euler steps from t0 to 1")
    parser.add_argument("--seed", type=int, default=None,
                        help="Each batch is seeded with seed + batch_number; exact reproduction also needs the same "
                             "num_edits/batch_size split, checkpoint and device")
    parser.add_argument("--guidance_scale", type=float, default=10.0, help="Element-channel CFG scale, target pass")
    parser.add_argument("--source_guidance_scale", type=float, default=1.0, help="Element-channel CFG scale, source pass")
    parser.add_argument("--geom_guidance_scale", type=float, default=1.0,
                        help="CFG scale of the continuous channels (coords, adsorbate, cell) on both passes")
    parser.add_argument("--elem_source_contrast_w", type=float, default=3.0,
                        help="Element source contrast w: logits l_cfg - w (l_src - l_u); 0 = off")
    parser.add_argument("--elem_restrict", action="store_true",
                        help="Sample edited elements only from --elem_bias_set (others get probability 0)")
    parser.add_argument("--elem_bias_set", type=str, default=None, help='Allowed elements, e.g. "Pt,Ni,Cu"')
    parser.add_argument("--pg_alpha", type=float, default=30.0,
                        help="Particle-guidance strength across the batch (0 = off); keep batch_size = num_edits")
    parser.add_argument("--pg_sigma", type=float, default=1.0, help="PG kernel width (composition units)")
    parser.add_argument("--pg_feature", choices=["count", "presence"], default="presence",
                        help="PG feature: dopant stoichiometry (count) or which dopant species appear (presence)")
    parser.add_argument("--ads_retry_max", type=int, default=3,
                        help="Re-edit attempts for samples whose adsorbate ends up buried")
    parser.add_argument("--num_edits", type=int, default=100, help="Edited structures per input")
    parser.add_argument("--batch_size", type=int, default=None, help="Edits per batch (default: num_edits)")
    parser.add_argument("--output_dir", type=str, default="edited")
    parser.add_argument("--output_name", type=str, default="edited.cif")

    args = parser.parse_args()

    device = torch.device("cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    model = EffCatModule.load_from_checkpoint(args.checkpoint, map_location="cpu")
    model.eval()
    model.to(device)

    if args.cif_manifest:
        _run_manifest(model, device, args)
        return
    if args.target_energy is None:
        raise ValueError("--target_energy is required unless --cif_manifest is used")
    _edit_single_input(model, device, args)


def _run_manifest(model, device, args):
    """Edit every manifest entry under one checkpoint load.

    Per-entry RNG matches a standalone run with the same --seed (batch seeding restarts at each entry).
    A failing entry is recorded in <manifest>.result.json and skipped; a successful one gets an immediate
    <output_dir>/.edit_done resume marker.
    """
    entries = json.loads(Path(args.cif_manifest).read_text())
    results = []
    for k, entry in enumerate(entries):
        eargs = copy.copy(args)
        eargs.cif_manifest = None
        for key, value in entry.items():
            setattr(eargs, key, value)
        print(f"\n[MANIFEST {k + 1}/{len(entries)}] {entry.get('cif_path')} -> {entry.get('output_dir')}", flush=True)
        try:
            if eargs.target_energy is None:
                raise ValueError("manifest entry missing target_energy")
            _edit_single_input(model, device, eargs)
            results.append({**entry, "ok": True})
            if entry.get("output_dir"):
                Path(entry["output_dir"]).mkdir(parents=True, exist_ok=True)
                (Path(entry["output_dir"]) / ".edit_done").touch()
        except Exception as exc:
            traceback.print_exc()
            results.append({**entry, "ok": False, "error": str(exc)})
        finally:
            if device.type == "cuda":
                torch.cuda.empty_cache()
    result_path = Path(args.cif_manifest).with_suffix(".result.json")
    result_path.write_text(json.dumps(results, indent=1))
    n_ok = sum(1 for r in results if r["ok"])
    print(f"\n[MANIFEST] {n_ok}/{len(results)} entries ok -> {result_path}", flush=True)


def _edit_single_input(model, device, args):
    if args.num_edits < 1:
        raise ValueError("--num_edits must be at least 1")
    if args.elem_restrict and not args.elem_bias_set:
        raise ValueError("--elem_restrict needs --elem_bias_set")
    print(f"[FlowEdit] t0={args.t0}, num_steps={args.num_steps} (dt={(1.0 - args.t0) / max(args.num_steps, 1):.4g}), "
          f"gs={args.guidance_scale}, gs_src={args.source_guidance_scale}, geom_gs={args.geom_guidance_scale}, "
          f"contrast_w={args.elem_source_contrast_w}, pg alpha={args.pg_alpha} sigma={args.pg_sigma} "
          f"feature={args.pg_feature}")

    feats = cif_to_factorized(
        args.cif_path,
        ads_elements=parse_element_list(args.ads_elements),
        n_slab=args.n_slab,
        n_vac=args.n_vac,
        device=device,
    )
    elem_bias_allowed = resolve_elem_bias_allowed(args.elem_bias_set) if args.elem_restrict else None
    if elem_bias_allowed is not None:
        print(f"[INFO] element restriction: '{args.elem_bias_set}' ({int(elem_bias_allowed.sum())} elements)")

    feats_cpu = {key: value.detach().cpu() if isinstance(value, torch.Tensor) else value for key, value in feats.items()}
    atom_edit_mask = build_atom_edit_mask(
        feats_cpu, mask_layers=args.mask_layers, mask_layers_mode=args.mask_layers_mode,
    ).to(device)
    target_energy = torch.tensor([args.target_energy], dtype=torch.float, device=device)
    source_energy = (torch.tensor([args.source_energy], dtype=torch.float, device=device)
                     if args.source_energy is not None else None)

    def edit(**inputs):
        return model.structure_module.edit(
            **inputs,
            t_0=args.t0,
            num_sampling_steps=args.num_steps,
            guidance_scale=args.guidance_scale,
            source_guidance_scale=args.source_guidance_scale,
            geom_guidance_scale=args.geom_guidance_scale,
            elem_source_contrast_w=args.elem_source_contrast_w,
            elem_restrict=args.elem_restrict,
            elem_bias_allowed=elem_bias_allowed,
            pg_alpha=args.pg_alpha,
            pg_sigma=args.pg_sigma,
            pg_feature=args.pg_feature,
        )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    edit_indices = atom_edit_mask[0].detach().cpu().nonzero().flatten().tolist()
    mask_record = {
        "seed": args.seed,
        "t0": args.t0,
        "num_steps": args.num_steps,
        "mask_layers": args.mask_layers,
        "mask_layers_mode": args.mask_layers_mode,
        "source_energy": args.source_energy,
        "target_energy": args.target_energy,
        "elem_source_contrast_w": args.elem_source_contrast_w,
        "source_guidance_scale": args.source_guidance_scale,
        "geom_guidance_scale": args.geom_guidance_scale,
        "pg_alpha": args.pg_alpha,
        "pg_sigma": args.pg_sigma,
        "pg_feature": args.pg_feature,
        "elem_bias_set": args.elem_bias_set,
        "elem_bias_n_allowed": int(elem_bias_allowed.sum()) if elem_bias_allowed is not None else None,
        "elem_restrict": bool(args.elem_restrict),
        "n_total_valid": int(feats_cpu["prim_slab_atom_pad_mask"][0].sum().item()),
        "edit_indices": edit_indices,
        "n_edit": len(edit_indices),
        "batch_masks": [],
    }

    batch_size = args.batch_size if args.batch_size else args.num_edits
    edit_start_time = time.perf_counter()
    repaired = {}  # CIF name -> True for structures un-buried by the retry repair
    for batch_start in range(0, args.num_edits, batch_size):
        current_batch = min(batch_size, args.num_edits - batch_start)
        batch_number = batch_start // batch_size
        batch_feats = expand_feats(feats, current_batch)
        batch_mask = atom_edit_mask.expand(current_batch, -1).contiguous()
        batch_energy = target_energy.expand(current_batch).contiguous()
        batch_source_energy = source_energy.expand(current_batch).contiguous() if source_energy is not None else None

        if args.seed is not None:
            torch.manual_seed(args.seed + batch_number)   # covers prior noise, re-masking, unmasking, element draws, retries
        out = edit(feats=batch_feats, atom_edit_mask=batch_mask, target_energy=batch_energy,
                   source_energy=batch_source_energy)
        out, repaired_local = retry_repair_adsorbate(
            edit, out, batch_feats, batch_mask, batch_energy, batch_source_energy, current_batch, args
        )

        mask_record["batch_masks"].append({
            "batch_index": batch_number,
            "edit_start": batch_start,
            "batch_size": current_batch,
                "edit_indices": edit_indices,
            "n_edit": len(edit_indices),
            # realised re-masked sites per sample (the t0-weighted subset of edit_indices)
            "elem_edit_indices": [row.nonzero().flatten().tolist() for row in out["elem_edit_mask"].detach().cpu()],
        })
        with open(output_dir / "edit_mask.json", "w") as f:
            json.dump(mask_record, f, indent=2)

        for i in range(current_batch):
            edit_idx = batch_start + i
            output_path = output_path_for_index(output_dir, args.output_name, edit_idx, args.num_edits)
            try:
                system = factorized_to_cif(out, output_path, reference_feats=batch_feats, sample_idx=i)
            except Exception as e:
                print(f"[WARNING] Skipping edit {edit_idx}: {e}")
                continue
            if i in repaired_local:
                repaired[output_path.name] = True
            print(f"[INFO] Saved edited CIF: {output_path} ({len(system)} atoms)")
        print(f"[INFO] Batch {batch_number + 1}: {current_batch} edits done")

    if repaired:
        # read by catgedit/validate.py to split with/without-repair results
        manifest_path = output_dir / "flow_repair_manifest.json"
        existing = {}
        if manifest_path.exists():
            try:
                existing = json.loads(manifest_path.read_text())
            except Exception:
                existing = {}
        existing.update(repaired)
        manifest_path.write_text(json.dumps(existing, indent=2))
        print(f"[INFO] flow-repair manifest: {len(repaired)} repaired CIF(s) -> {manifest_path}")
    print(f"[TIMER] FlowEdit generation completed in {time.perf_counter() - edit_start_time:.1f}s")


if __name__ == "__main__":
    main()
