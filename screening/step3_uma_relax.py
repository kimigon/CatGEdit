#!/usr/bin/env python
"""Step 3 of the ORR host screen (Fig. 4a): UMA relaxation of every step2 adsorbate configuration (called by experiments/orr_catalysts/submit_set.sh).

For each <stem>.json / <stem>.traj pair in --base_dir (traj frame index = config_idx):
  1) bare slab = the config minus its adsorbate atoms (indices from the json), single point (cached per identical slab)
  2) adslab relaxed with LBFGS (every atom tagged 1, full pbc, no constraint added); its final energy is stored
step4 turns the two energies into E_ads. Results go to one --output_json, written atomically every --save_every configs; an existing
--output_json is resumed ((source_json, config_idx) already present are skipped).

    python step3_uma_relax.py --base_dir O_generated_adslabs_orr_set1 --ads_symbol O --model uma-s-1p1 --task_name oc20 --device cuda \
        --fmax 0.03 --max_steps 200 --output_json results/step3_O_orr_set1_results.json --save_relaxed results/step3_O_orr_set1_relaxed
"""
import argparse
import glob
import hashlib
import json
import os
import time

import numpy as np
from ase.io import read, write
from ase.optimize import LBFGS


def to_jsonable(obj):
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    return obj


def slab_fingerprint(atoms) -> str:
    """key from symbols, positions and cell: the same bare slab gives the same key"""
    h = hashlib.md5()
    h.update(str(atoms.symbols).encode())
    h.update(np.round(atoms.get_positions(), 6).tobytes())
    h.update(np.round(np.asarray(atoms.cell), 6).tobytes())
    return h.hexdigest()


def build_calculator(model: str, device: str, task_name: str):
    """--model = a local checkpoint file or a pretrained fairchem name (uma-s-1p1)"""
    from fairchem.core import FAIRChemCalculator, pretrained_mlip
    from fairchem.core.units.mlip_unit import load_predict_unit
    predictor = (load_predict_unit(path=model, device=device) if os.path.isfile(model)
                 else pretrained_mlip.get_predict_unit(model, device=device))
    return FAIRChemCalculator(predictor, task_name=task_name)


def single_point(atoms, calculator) -> float:
    a = atoms.copy()
    a.set_pbc([True, True, True])
    a.calc = calculator
    return float(a.get_potential_energy())


def relax_adslab(adslab_atoms, calculator, fmax: float, max_steps: int):
    """(relaxed Atoms, steps, energy); the energy of the last LBFGS geometry is reused from the ASE cache"""
    atoms = adslab_atoms.copy()
    atoms.calc = calculator
    atoms.set_tags(np.ones(len(atoms), dtype=int))
    atoms.set_pbc([True, True, True])
    dyn = LBFGS(atoms, logfile=None)
    dyn.run(fmax=fmax, steps=max_steps)
    return atoms.copy(), int(dyn.nsteps), float(atoms.get_potential_energy())


def adsorbate_indices(cfg, ads_symbol):
    """adsorbate atom indices of one config (O and H for OH)"""
    syms = ["O", "H"] if ads_symbol == "OH" else [ads_symbol]
    return [int(site["index"]) for s in syms for site in cfg.get("adsorbate", {}).get(s, [])]


def save_results(path, meta, results):
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"metadata": meta, "results": results}, f, indent=2)
    os.replace(tmp, path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base_dir", required=True, help="directory of <stem>.json / <stem>.traj from step2")
    p.add_argument("--model", required=True, help="local checkpoint or pretrained name (uma-s-1p1)")
    p.add_argument("--task_name", default="oc20")
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--ads_symbol", default="O", help="O or OH")
    p.add_argument("--fmax", type=float, default=0.03)
    p.add_argument("--max_steps", type=int, default=200)
    p.add_argument("--output_json", required=True, help="resumed if it exists")
    p.add_argument("--save_relaxed", default=None, help="write relaxed adslabs to <dir>/<stem>/cfg_<idx>.extxyz")
    p.add_argument("--save_every", type=int, default=50)
    a = p.parse_args()

    calc = build_calculator(a.model, a.device, a.task_name)
    meta = {"script": "step3_uma_relax.py", "base_dir": os.path.abspath(a.base_dir), "ads_symbol": a.ads_symbol, "model": a.model,
            "uq": False, "fmax": a.fmax, "max_steps": a.max_steps,
            "save_relaxed": os.path.abspath(a.save_relaxed) if a.save_relaxed else None}
    results = json.load(open(a.output_json))["results"] if os.path.isfile(a.output_json) else []
    done = {(r["source_json"], r["config_idx"]) for r in results}
    n0, slab_e = len(results), {}
    for json_path in sorted(glob.glob(os.path.join(a.base_dir, "*.json"))):
        stem = os.path.splitext(os.path.basename(json_path))[0]
        traj_path = os.path.join(a.base_dir, stem + ".traj")
        if not os.path.exists(traj_path):
            print(f"[WARN] no {traj_path}, skip")
            continue
        data = json.load(open(json_path))
        frames = read(traj_path, index=":")
        for cfg in data["configurations"]:
            k = cfg["config_idx"]
            if not 0 <= k < len(frames) or (os.path.relpath(json_path, a.base_dir), k) in done:
                continue
            ads = set(adsorbate_indices(cfg, a.ads_symbol))
            slab = frames[k][[i for i in range(len(frames[k])) if i not in ads]]
            key = slab_fingerprint(slab)
            if key not in slab_e:
                slab_e[key] = single_point(slab, calc)
            t0 = time.time()
            relaxed, steps, e_adslab = relax_adslab(frames[k], calc, a.fmax, a.max_steps)
            if a.save_relaxed:   # one small file per config: idempotent across resumes
                d = os.path.join(a.save_relaxed, stem)
                os.makedirs(d, exist_ok=True)
                relaxed.info["config_idx"] = k
                write(os.path.join(d, f"cfg_{k}.extxyz"), relaxed)
            # key names uma_* are what step4 reads
            results.append(to_jsonable({
                "source_json": os.path.relpath(json_path, a.base_dir), "source_traj": os.path.relpath(traj_path, a.base_dir),
                "bulk_id": data.get("bulk_id"), "bulk_idx": data.get("bulk_idx"), "miller": data.get("miller"),
                "shift": data.get("shift"), "top": data.get("top"), "config_idx": k, "formula": str(data.get("formula", "")),
                "ads_symbol": a.ads_symbol, "relax_steps": steps, "relax_time": float(time.time() - t0),
                "uma_slab_energy": slab_e[key], "uma_adslab_energy": e_adslab}))
            print(f"[INFO] {stem} cfg={k}: steps={steps} E={e_adslab:.6f} eV", flush=True)
            if (len(results) - n0) % a.save_every == 0:
                save_results(a.output_json, meta, results)
    save_results(a.output_json, meta, results)
    print(f"[INFO] {len(results)} records -> {a.output_json}")


if __name__ == "__main__":
    main()
