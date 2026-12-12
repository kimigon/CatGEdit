"""Fig. 4 edit inputs from the ORR host screen (called by experiments/build_edit_inputs.py --stage orr).

For every surface_id of --candidates, the strongest-binding config of step4 (<pipeline>/results/step3_<ads><tag>_results_with_adsorption.json,
argmin E_ads, first wins on ties) is written as a tag-preserving CIF (0/1 slab, 2 adsorbate; the unrelaxed step2 frame), with the n_slab /
n_vac of the tight factorization in inputs_manifest.json. Slabs whose layer spacing cannot be measured (no 0.5 A gap between atomic
heights, or no vacuum) are left out and written to excluded.extxyz.

    python screening/export_edit_inputs.py --candidates <csv> --pipeline_dir screening --out <dir> --ads O OH --tag _orr_set1
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from ase.io import read, write

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from catgedit.cif_utils import infer_slab_layers, write_cif_with_tags  # noqa: E402


def best_configs(results, ads, cands):
    best = {}
    for r in results:
        sid = Path(r["source_traj"]).stem
        if sid.endswith(f"_{ads}"):
            sid = sid[: -len(ads) - 1]
        if sid not in cands:
            continue
        if sid not in best or r["adsorption_energy"] < best[sid]["adsorption_energy"]:
            best[sid] = r
    return best


def layers_for(atoms):
    slab = atoms[atoms.get_tags() != 2]
    slab.set_cell(atoms.cell)
    slab.set_pbc(True)
    try:
        ns, nv, _ = infer_slab_layers(slab)
        return ns, nv, "strict"
    except ValueError:
        # ponytail: pymatgen slabs have a vacuum that is no integer multiple of the layer spacing -> nearest integer; the tight
        # factorization only uses the (n_slab + n_vac) / n_slab scale, so the approximation is enough
        ns, nv, _ = infer_slab_layers(slab, integer_tol=1e9)
        return ns, nv, "fallback"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--candidates", required=True)
    p.add_argument("--pipeline_dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--ads", nargs="+", default=["O", "OH"])
    p.add_argument("--tag", default="", help="results/step3_<ads><tag>_results_with_adsorption.json + <ads>_generated_adslabs<tag>")
    a = p.parse_args()

    cands = {r["surface_id"] for r in csv.DictReader(open(a.candidates))}
    pd_ = Path(a.pipeline_dir)
    for ads in a.ads:
        res = json.load(open(pd_ / "results" / f"step3_{ads}{a.tag}_results_with_adsorption.json"))["results"]
        best = best_configs(res, ads, cands)
        missing = sorted(cands - set(best))
        assert not missing, f"{ads}: no config for {missing}"
        outdir = Path(a.out) / ads
        outdir.mkdir(parents=True, exist_ok=True)
        manifest, n_fb, excluded = {}, 0, []
        for sid, r in sorted(best.items()):
            at = read(pd_ / f"{ads}_generated_adslabs{a.tag}" / r["source_traj"], index=r["config_idx"])
            tags = np.asarray(at.get_tags())
            ads_sym = sorted(np.array(at.get_chemical_symbols())[tags == 2].tolist())
            assert ads_sym == sorted(list(ads)), f"{sid}: adsorbate atoms {ads_sym} != {list(ads)}"
            try:
                ns, nv, how = layers_for(at)
            except ValueError as e:              # e.g. fewer than two atomic layers: left out, kept for inspection
                at.info.update(surface_id=sid, reason=str(e).split(". ")[0], source_traj=r["source_traj"],
                               config_idx=r["config_idx"], step3_adsorption_energy=r["adsorption_energy"])
                excluded.append(at)
                continue
            n_fb += how == "fallback"
            stem = f"{sid}_{ads}"
            write_cif_with_tags(at, outdir / f"{stem}.cif")
            manifest[stem] = {"n_slab": ns, "n_vac": nv, "layers_mode": how, "source_traj": r["source_traj"],
                              "config_idx": r["config_idx"], "step3_adsorption_energy": r["adsorption_energy"], "n_atoms": len(at)}
        json.dump(manifest, open(outdir / "inputs_manifest.json", "w"), indent=1)
        if excluded:
            # one frame per write: ASE extxyz builds every frame's move_mask from images[0] (IndexError for other atom counts)
            with open(outdir / "excluded.extxyz", "w") as f:
                for x in excluded:
                    write(f, x, format="extxyz")
        n_at = [m["n_atoms"] for m in manifest.values()]
        print(f"[{ads}] wrote {len(manifest)} CIFs -> {outdir}  (layer fallback: {n_fb}, n_atoms {min(n_at)}..{max(n_at)}, "
              f"mean {np.mean(n_at):.1f}, excluded {len(excluded)}: {' '.join(x.info['surface_id'] for x in excluded)})")


if __name__ == "__main__":
    main()
