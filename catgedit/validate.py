"""Structural validation of edited CIFs (stage 1 of the evaluation chain).

Runs the seven structural checks of src.models.loss.validation on every CIF under
a sweep directory and writes structural_validity.json (summary tree) and
structural_validity_results.json (per file) at the first diverging directory level.

Usage:
    python -m catgedit.validate edited/<sweep> --num_workers 8 --check_ads_site
"""

from __future__ import annotations

import argparse
import functools
import json
import sys
from pathlib import Path

import numpy as np

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

from src.models.loss.validation import (
    _structural_validity,
    _surface_normal_and_height,
)
from catgedit.cif_utils import read_cif_with_tags
from catgedit.json_io import atomic_write_json, PRESERVED_FIELDS

OUTPUT_NAME = "structural_validity.json"
RESULTS_NAME = "structural_validity_results.json"


def find_first_diverging_level(root: Path, paths: list[Path]) -> int:
    """Return the depth (relative to *root*) at which paths first diverge."""
    rel_parts = [p.relative_to(root).parts for p in paths]
    if len(rel_parts) <= 1:
        return 0
    max_common = min(len(parts) for parts in rel_parts)
    for depth in range(max_common):
        if len({parts[depth] for parts in rel_parts}) > 1:
            return depth
    return max_common


def _json_value(value):
    """Convert numpy scalar details without flattening numeric diagnostics to bool."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


_FLOW_REPAIR_MANIFEST_CACHE: dict = {}


def _flow_repaired(cif_path: Path) -> bool:
    """True if catgedit/edit.py re-generated this CIF to un-bury the adsorbate
    (listed in the flow_repair_manifest.json of its output directory)."""
    d = cif_path.parent
    if d not in _FLOW_REPAIR_MANIFEST_CACHE:
        mpath = d / "flow_repair_manifest.json"
        try:
            _FLOW_REPAIR_MANIFEST_CACHE[d] = json.loads(mpath.read_text()) if mpath.exists() else {}
        except Exception:
            _FLOW_REPAIR_MANIFEST_CACHE[d] = {}
    return bool(_FLOW_REPAIR_MANIFEST_CACHE[d].get(cif_path.name))


def validate_cif(cif_path: Path, check_ads_site: bool = False) -> dict:
    """Run structural validity checks on a single CIF file."""
    try:
        # Tag-aware read: the slab connectivity/thickness checks rely on
        # tags==2 to exclude the adsorbate.
        atoms = read_cif_with_tags(cif_path)
        is_valid, details = _structural_validity(
            atoms, return_details=True, check_ads_site=check_ads_site
        )

        # A flow-repaired CIF is already un-buried; record that it needed repair.
        repair_fields = {}
        if check_ads_site and _flow_repaired(cif_path):
            repair_fields = {
                "ads_site_repaired": True,
                "ads_site_ok_before_repair": False,
                "is_valid_before_ads_site_repair": False,
            }

        vol = float(atoms.get_volume())

        if len(atoms) > 1:
            dists = atoms.get_all_distances(mic=True)
            # Off-diagonal min (keeps exact 0.0 A overlaps, which np.nonzero drops).
            min_dist = float(np.min(dists[np.triu_indices(len(atoms), k=1)]))
        else:
            min_dist = float("inf")

        _, cell_height = _surface_normal_and_height(atoms)

        return {
            "file": cif_path.name,
            "is_valid": is_valid,
            "n_atoms": len(atoms),
            "volume": round(vol, 2),
            "min_dist": round(min_dist, 4),
            "cell_height": round(cell_height, 2),
            **{k: _json_value(v) for k, v in details.items()},
            **repair_fields,
        }
    except Exception as e:
        return {
            "file": cif_path.name,
            "is_valid": False,
            "error": str(e),
        }


# Boolean check keys emitted by validation._structural_validity. ads_site_ok is
# present only with --check_ads_site; _compute_stats reports keys that appear.
CHECK_KEYS = ["vol_ok", "dist_ok", "height_ok", "slab_max_nn_ok", "slab_connected_ok", "slab_thickness_ok", "ads_site_ok"]


def _compute_stats(results: list[dict]) -> dict:
    """Compute validity statistics for a list of per-file results."""
    n_total = len(results)
    n_valid = sum(1 for r in results if r.get("is_valid", False))
    # Only report checks that were run (absent != failed).
    present_keys = [k for k in CHECK_KEYS if any(k in r for r in results)]
    return {
        "total": n_total,
        "valid": n_valid,
        "validity_rate": round(n_valid / n_total, 4) if n_total else 0.0,
        "per_check_pass_rate": {
            k: round(sum(1 for r in results if r.get(k, False)) / n_total, 4)
            if n_total
            else 0.0
            for k in present_keys
        },
    }


def _build_tree(path_result_pairs: list[tuple[tuple[str, ...], dict]]) -> dict:
    """Recursively build a nested metadata tree (stats only, no per-file results)."""
    all_results = [r for _, r in path_result_pairs]
    node = _compute_stats(all_results)

    children: dict[str, list[tuple[tuple[str, ...], dict]]] = {}
    for parts, result in path_result_pairs:
        if len(parts) == 0:
            children.setdefault("", []).append((parts, result))
        else:
            children.setdefault(parts[0], []).append((parts[1:], result))

    has_subgroups = any(k != "" for k in children)
    if has_subgroups:
        node["subgroups"] = {}
        for key in sorted(children):
            if key == "":
                continue
            node["subgroups"][key] = _build_tree(children[key])

    return node


def _merge_preserved_fields(results_path: Path, new_results: list[dict]) -> None:
    """Carry E_ads fields from an existing results JSON into *new_results*.

    Mutates *new_results* in place. Entries that are no longer valid get the
    preserved fields set to null so stale energies don't linger.
    """
    if not results_path.exists():
        return
    try:
        with open(results_path) as f:
            old_results = json.load(f)
    except Exception:
        return  # corrupt/partial prior file: just rewrite cleanly
    old_by_path = {r.get("path"): r for r in old_results if isinstance(r, dict)}
    for entry in new_results:
        old = old_by_path.get(entry.get("path"))
        if old is None:
            continue
        for key in PRESERVED_FIELDS:
            if key not in old:
                continue
            entry[key] = old[key] if entry.get("is_valid", False) else None


def build_summary(group_key: str, group_root: Path, cif_paths: list[Path],
                  results: list[dict]) -> tuple[dict, list[dict]]:
    """Return (metadata, results) as separate objects.

    *group_root* is the actual directory the group lives in (the full prefix up
    to and including the divergence segment), so paths under a deep divergence
    level resolve correctly.
    """
    path_result_pairs = []
    results_with_path = []
    for cif_path, result in zip(cif_paths, results):
        rel = cif_path.relative_to(group_root)
        path_result_pairs.append((rel.parent.parts, result))
        result_entry = {"path": str(rel), **result}
        results_with_path.append(result_entry)

    metadata = _build_tree(path_result_pairs)
    metadata["group"] = group_key
    return metadata, results_with_path


def main():
    parser = argparse.ArgumentParser(
        description="Structural validation for FlowEdit sweep results.",
    )
    parser.add_argument("sweep_dir", type=str, help="Root sweep output directory")
    parser.add_argument(
        "--num_workers",
        type=int,
        default=1,
        help="Number of parallel workers (default: 1)",
    )
    parser.add_argument(
        "--check_ads_site",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Flag buried/anomalous adsorbate sites (slab atoms bonded above the "
             "adsorbate) as invalid so they are excluded before E_ads relaxation "
             "(default: on; use --no-check_ads_site to disable)",
    )
    args = parser.parse_args()

    sweep_dir = Path(args.sweep_dir)
    if not sweep_dir.is_dir():
        print(f"[ERROR] Directory not found: {sweep_dir}", file=sys.stderr)
        sys.exit(1)

    # Skip invalid-sample directories written by de novo sampling and the copy
    # directories of the energy stage (edited/relaxed/converged; success in the
    # published trees), so re-runs do not validate and relax duplicates again.
    skip_dirs = {
        "vol_invalid", "dist_invalid", "height_invalid", "far_invalid",
        "connectivity_invalid", "slab_thickness_invalid", "assemble_failed",
        "edited", "relaxed", "converged", "success",
    }
    cif_files = sorted(
        c
        for c in sweep_dir.rglob("*.cif")
        if not (skip_dirs & set(c.relative_to(sweep_dir).parts))
    )
    if not cif_files:
        print(f"[ERROR] No CIF files found under {sweep_dir}", file=sys.stderr)
        sys.exit(1)

    print(f"Found {len(cif_files)} CIF files under {sweep_dir}")

    diverge_level = find_first_diverging_level(sweep_dir, cif_files)
    # Never group at the filename level: when every CIF shares one leaf directory
    # (e.g. a single-(adsorbate, target) baseline sweep), divergence lands on the
    # filename and out_dir would resolve to a file. Cap so the prefix always stops
    # at the containing directory.
    min_depth = min(len(c.relative_to(sweep_dir).parts) for c in cif_files)
    diverge_level = max(0, min(diverge_level, min_depth - 2))

    # Group by the FULL prefix up to and including the divergence segment, not
    # just the single segment at that level: when divergence is deeper than
    # level 0 the segment is not a direct child of sweep_dir, so
    # `sweep_dir / segment` would not exist and relative_to() would raise.
    groups: dict[tuple[str, ...], list[Path]] = {}
    for cif in cif_files:
        rel = cif.relative_to(sweep_dir)
        prefix = rel.parts[: diverge_level + 1] if len(rel.parts) > diverge_level else (".",)
        groups.setdefault(prefix, []).append(cif)

    print(f"Divergence at level {diverge_level}: {sorted('/'.join(p) for p in groups)}")

    for prefix in sorted(groups):
        group_cifs = groups[prefix]
        group_key = "/".join(prefix)
        out_dir = sweep_dir.joinpath(*prefix) if prefix != (".",) else sweep_dir
        print(f"\n[{group_key}] Validating {len(group_cifs)} structures...")

        _validate = functools.partial(validate_cif, check_ads_site=args.check_ads_site)
        if args.num_workers > 1:
            from concurrent.futures import ProcessPoolExecutor

            with ProcessPoolExecutor(max_workers=args.num_workers) as pool:
                results = list(pool.map(_validate, group_cifs))
        else:
            results = [_validate(cif) for cif in group_cifs]

        metadata, results_with_path = build_summary(group_key, out_dir, group_cifs, results)

        out_dir.mkdir(parents=True, exist_ok=True)

        results_path = out_dir / RESULTS_NAME

        # Idempotent re-run: keep the E_ads fields evaluate_edits added,
        # keyed by "path". A structure that flipped valid -> invalid has those
        # fields reset to null (stale energies must not survive).
        _merge_preserved_fields(results_path, results_with_path)

        meta_path = out_dir / OUTPUT_NAME
        atomic_write_json(meta_path, metadata)
        atomic_write_json(results_path, results_with_path)

        print(f"  Valid: {metadata['valid']}/{metadata['total']} ({metadata['validity_rate']:.2%})")
        for k, v in metadata["per_check_pass_rate"].items():
            print(f"  {k}: {v:.2%}")
        print(f"  Saved: {meta_path}")
        print(f"  Saved: {results_path}")


if __name__ == "__main__":
    main()
