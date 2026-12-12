"""UMA adsorption energies of edited structures (stage 2 of the evaluation chain).

For every structural_validity_results.json under a sweep directory, relaxes the
valid structures with UMA (all atoms free, cell fixed), writes E_ads and success
into the results JSON and a summary tree into e_ads.json. Invalid structures get null.
The target energy is parsed from the E_<value> path segment (E_n0p5 = -0.5 eV).

Usage:
    python -m catgedit.evaluate_edits edited/<sweep> --ads_elements O,H
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

from catgedit.adsorption_energy import (
    NumpyEncoder,
    get_calculator,
    compute_gas_reference_energies,
    prepare_systems_from_cif,
    slab_from_relaxed_adslab,
    relax_system,
    compute_adsorbate_reference_energy,
)
from catgedit.cif_utils import write_cif_with_tags
from catgedit.json_io import atomic_write_json

# E_ads protocol: relax the adslab, derive the slab from the relaxed adslab
# (remove adsorbate), relax that, then e_ads = e_adslab - e_slab - e_ref. Both
# legs share the same relaxation basin. Stored per entry as provenance.
EADS_PROTOCOL = "slab_from_relaxed_adslab"

# Reported success thresholds (eV). Convergence is always required on top.
SUCCESS_TAUS = (0.05, 0.1, 0.2, 0.3, 0.5)

# How often to flush results to disk during a group (crash/OOM resilience).
SAVE_EVERY = 10


def _parse_target_energy(path_str: str) -> float | None:
    """Extract target energy from path component like E_1p0 or E_n0p5."""
    for part in Path(path_str).parts:
        if not part.startswith("E_"):
            continue
        label = part[2:]
        if label.startswith("n"):
            label = "-" + label[1:]
        label = label.replace("p", ".")
        try:
            return float(label)
        except ValueError:
            continue
    return None


def _is_computed(result: dict) -> bool:
    """True if this entry already has a finished E_ads result (for skip-on-rerun)."""
    return result.get("e_ads") is not None and result.get("energy_error") is None


def _entry_success(result: dict, tol: float) -> bool | None:
    """Success requires convergence of both relaxations AND |e_ads - target| <= tol.

    Returns None (unknown) when target or e_ads is missing.
    """
    e_ads = result.get("e_ads")
    target = result.get("target_energy")
    if e_ads is None or target is None:
        return None
    converged = bool(result.get("converged_adslab")) and bool(result.get("converged_slab"))
    return converged and abs(e_ads - target) <= tol


def _compute_energy_stats(results: list[dict]) -> dict:
    """Compute e_ads statistics for a list of per-file results."""
    energies = [r["e_ads"] for r in results if r.get("e_ads") is not None]
    abs_errors = [
        abs(r["e_ads"] - r["target_energy"])
        for r in results
        if r.get("e_ads") is not None and r.get("target_energy") is not None
    ]
    n_total = len(results)
    n_computed = len(energies)
    # success is tri-state (True/False/None); count only explicit True.
    n_success = sum(1 for r in results if r.get("success") is True)
    n_judged = sum(1 for r in results if r.get("success") is not None and r.get("e_ads") is not None)
    node: dict = {
        "total": n_total,
        "computed": n_computed,
        "n_success": n_success,
        # denominator is entries with a known target (judgeable), not all computed
        "success_rate": round(n_success / n_judged, 4) if n_judged > 0 else None,
    }
    if n_computed > 0:
        node["mean_e_ads"] = round(sum(energies) / n_computed, 4)
        node["min_e_ads"] = round(min(energies), 4)
        node["max_e_ads"] = round(max(energies), 4)
    else:
        node["mean_e_ads"] = None
        node["min_e_ads"] = None
        node["max_e_ads"] = None
    if abs_errors:
        srt = sorted(abs_errors)
        mid = len(srt) // 2
        median = srt[mid] if len(srt) % 2 else 0.5 * (srt[mid - 1] + srt[mid])
        node["mae"] = round(sum(abs_errors) / len(abs_errors), 4)
        node["median_ae"] = round(median, 4)
        # success@tau also requires convergence (matches _entry_success).
        node["success_at"] = {
            f"{tau:g}": round(
                sum(
                    1
                    for r in results
                    if r.get("e_ads") is not None
                    and r.get("target_energy") is not None
                    and bool(r.get("converged_adslab")) and bool(r.get("converged_slab"))
                    and abs(r["e_ads"] - r["target_energy"]) <= tau
                )
                / len(abs_errors),
                4,
            )
            for tau in SUCCESS_TAUS
        }
    else:
        node["mae"] = None
        node["median_ae"] = None
        node["success_at"] = None
    return node


def _build_energy_tree(
    path_result_pairs: list[tuple[tuple[str, ...], dict]],
) -> dict:
    """Recursively build a nested e_ads summary tree."""
    all_results = [r for _, r in path_result_pairs]
    node = _compute_energy_stats(all_results)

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
            node["subgroups"][key] = _build_energy_tree(children[key])
    else:
        node["results"] = [
            {
                "file": r["file"],
                "e_ads": r.get("e_ads"),
                "target_energy": r.get("target_energy"),
                "success": r.get("success", False),
            }
            for r in all_results
        ]

    return node


def _save_energy_json(
    results: list[dict], group_key: str, output_path: Path,
) -> None:
    """Build the hierarchical e_ads tree from per-entry results and save.

    target_energy/success are already stored on each result by
    process_results_file; this only reshapes them into the tree.
    """
    path_result_pairs = [(Path(r["path"]).parent.parts, r) for r in results]

    tree = _build_energy_tree(path_result_pairs)
    tree["group"] = group_key

    atomic_write_json(output_path, tree, cls=NumpyEncoder)


def process_results_file(
    results_path: Path,
    sweep_dir: Path,
    calc,
    gas_ref_energies: dict[str, float],
    ads_elements: list[str] | None,
    fmax: float,
    max_steps: int,
    tolerance: float = 0.1,
    recompute: bool = False,
) -> None:
    """Process one structural_validity_results.json: compute E_ads for valid structures."""
    group_root = results_path.parent
    # Absolute path, so target parsing also sees E_ segments above sweep_dir
    # (e.g. when sweep_dir is a single structure directory of a larger tree).
    group_rel = group_root.resolve()

    with open(results_path) as f:
        results = json.load(f)

    n_total = len(results)
    n_valid = sum(1 for r in results if r.get("is_valid", False))
    print(f"  {n_total} structures ({n_valid} valid, {n_total - n_valid} invalid -> null)")

    def flush() -> None:
        atomic_write_json(results_path, results, cls=NumpyEncoder)

    n_skipped = 0
    for i, result in enumerate(results):
        # target_energy from the full path (group dir + entry path).
        full_rel = str(group_rel / result.get("path", ""))
        target = _parse_target_energy(full_rel)
        result["target_energy"] = target
        result["eads_protocol"] = EADS_PROTOCOL
        if target is None:
            print(f"    [WARN] no E_ segment in path '{full_rel}'; success left unknown (null)")

        if not result.get("is_valid", False):
            # Distinguish the buried-adsorbate filter so it is visible in the
            # results JSON; otherwise it reads as a generic geometry failure.
            skip_reason = (
                "skipped (buried/anomalous adsorbate)"
                if result.get("ads_site_ok") is False
                else "skipped (invalid structure)"
            )
            result.update({
                "e_adslab": None,
                "e_slab": None,
                "e_adsorbate_ref": None,
                "e_ads": None,
                "converged_adslab": None,
                "converged_slab": None,
                "steps_adslab": None,
                "steps_slab": None,
                "energy_error": skip_reason,
                "success": None,
            })
            continue

        # Resume: skip entries already computed unless --recompute.
        if not recompute and _is_computed(result):
            result["success"] = _entry_success(result, tolerance)
            n_skipped += 1
            continue

        cif_path = group_root / result["path"]
        if not cif_path.exists():
            result.update({"e_ads": None, "energy_error": f"CIF not found: {cif_path}", "success": None})
            continue

        print(f"  [{i + 1}/{n_total}] {result['path']}")

        try:
            adslab, _, adsorbate = prepare_systems_from_cif(str(cif_path), ads_elements=ads_elements)
            e_adslab, conv_adslab, steps_adslab = relax_system(adslab, calc, fmax, max_steps)
            slab = slab_from_relaxed_adslab(adslab)
            e_slab, conv_slab, steps_slab = relax_system(slab, calc, fmax, max_steps)
            e_ads_ref = compute_adsorbate_reference_energy(adsorbate, gas_ref_energies)
            e_ads = e_adslab - e_slab - e_ads_ref

            result.update({
                "fix_protocol": "free_all",
                "e_adslab": e_adslab,
                "e_slab": e_slab,
                "e_adsorbate_ref": e_ads_ref,
                "e_ads": e_ads,
                "converged_adslab": conv_adslab,
                "converged_slab": conv_slab,
                "steps_adslab": steps_adslab,
                "steps_slab": steps_slab,
                "energy_error": None,
            })
            result["success"] = _entry_success(result, tolerance)

            edited_subdir = cif_path.parent / "edited"
            relaxed_subdir = cif_path.parent / "relaxed"
            edited_subdir.mkdir(parents=True, exist_ok=True)
            relaxed_subdir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(cif_path, edited_subdir / cif_path.name)
            adslab_save = adslab.copy()
            adslab_save.calc = None
            write_cif_with_tags(adslab_save, relaxed_subdir / cif_path.name)

            if conv_adslab and conv_slab:
                converged_subdir = cif_path.parent / "converged"
                converged_subdir.mkdir(parents=True, exist_ok=True)
                write_cif_with_tags(adslab_save, converged_subdir / cif_path.name)

            print(f"    E_ads = {e_ads:.4f} eV "
                  f"(adslab={e_adslab:.4f}, slab={e_slab:.4f}, ref={e_ads_ref:.4f})")

        except Exception as e:
            result.update({"e_ads": None, "energy_error": str(e), "success": None})
            print(f"    [ERROR] {e}")

        # Incremental flush: a mid-group OOM/timeout loses at most SAVE_EVERY
        # relaxations, and a re-run resumes from here.
        if (i + 1) % SAVE_EVERY == 0:
            flush()

    if n_skipped:
        print(f"  Skipped {n_skipped} already-computed structures (use --recompute to redo)")

    flush()

    try:
        group_key = str(group_root.relative_to(sweep_dir))
    except ValueError:
        group_key = group_root.name
    eads_path = group_root / "e_ads.json"
    _save_energy_json(results, group_key, eads_path)
    print(f"  Saved: {eads_path}")

    valid_energies = [r["e_ads"] for r in results if r.get("e_ads") is not None]
    if valid_energies:
        mean_e = sum(valid_energies) / len(valid_energies)
        print(f"  E_ads stats: mean={mean_e:.4f}, "
              f"min={min(valid_energies):.4f}, max={max(valid_energies):.4f} "
              f"({len(valid_energies)} structures)")


def main():
    parser = argparse.ArgumentParser(
        description="Compute adsorption energies for edited structures from FlowEdit sweep.",
    )
    parser.add_argument("sweep_dir", type=str, help="Root sweep output directory")
    parser.add_argument(
        "--ads_elements", type=str, default=None,
        help='Comma-separated adsorbate element symbols, e.g. "H,O"',
    )
    parser.add_argument("--fmax", type=float, default=0.05, help="Force convergence (eV/A)")
    parser.add_argument("--max_steps", type=int, default=500, help="Max LBFGS steps")
    parser.add_argument("--model", type=str, default="uma-s-1p1", help="UMA model name")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    parser.add_argument(
        "--tolerance", type=float, default=0.1,
        help="E_ads tolerance for success: |e_ads - target| <= tol AND both relaxations "
             "converged (default: 0.1 eV). e_ads.json also reports success@{0.05,0.1,0.2,0.3,0.5}.",
    )
    parser.add_argument(
        "--recompute", action="store_true",
        help="Recompute E_ads even for entries that already have a result "
             "(default: skip already-computed structures so re-runs resume).",
    )
    args = parser.parse_args()

    sweep_dir = Path(args.sweep_dir)
    if not sweep_dir.is_dir():
        print(f"[ERROR] Directory not found: {sweep_dir}", file=sys.stderr)
        sys.exit(1)

    results_files = sorted(sweep_dir.rglob("structural_validity_results.json"))
    if not results_files:
        print(f"[ERROR] No structural_validity_results.json found under {sweep_dir}", file=sys.stderr)
        sys.exit(1)

    print(f"Found {len(results_files)} results file(s) under {sweep_dir}")
    for rf in results_files:
        print(f"  {rf.relative_to(sweep_dir)}")

    ads_elements = [s.strip() for s in args.ads_elements.split(",")] if args.ads_elements else None

    print(f"\n[INFO] Initializing calculator: model={args.model}, task=oc20, device={args.device}")
    calc = get_calculator(args.model, args.device)

    print("[INFO] Computing gas-phase reference energies from molecules...")
    gas_ref, _ = compute_gas_reference_energies(calc, args.fmax, args.max_steps)
    print("[INFO] Per-atom chemical potentials:")
    for elem, e in gas_ref.items():
        print(f"  {elem}: {e:.6f} eV")

    for results_path in results_files:
        print(f"\n{'=' * 60}")
        print(f"Processing: {results_path}")
        t0 = time.time()
        process_results_file(
            results_path, sweep_dir, calc, gas_ref, ads_elements,
            args.fmax, args.max_steps, args.tolerance, args.recompute,
        )
        elapsed = time.time() - t0
        print(f"  Done in {elapsed:.1f}s. Updated: {results_path}")

    print(f"\n{'=' * 60}")
    print(f"All energy calculations completed at: {datetime.now().isoformat()}")


if __name__ == "__main__":
    main()
