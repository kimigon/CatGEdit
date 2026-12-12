#!/usr/bin/env python
"""Hit scoring of CatGEdit runs (Figs. 2-5): one scoring series per (run, config, input, target) of runs/edited/<run>/.

Series = ads_<A>/E_<target>/<input>/ inside the config's gs_<SUN_GS>__t0_<t0> folders; the hit window uses each record's own
target_energy. Key: <host>_<ads>|<run>|<config>|<input>|<E dir>, condition |t0<t0>.
    python experiments/score_runs.py intpos <run> [<run> ...]       # -> runs/reports/sun_intpos_<runs>[_<configs>].json
  env: SUN_CFGS="ni111_O cu111_OH" (only these configs), SUN_T0="0.6 0.8" (code t0 groups; default 0.6), SUN_GS (default 10p0)
"""
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
HOST = {"ni111": "Ni", "nicu111": "NiCu", "nipt111": "NiPt", "cu111": "Cu"}
GS = os.environ.get("SUN_GS", "10p0")
T0S = os.environ.get("SUN_T0", "").split()
CONDS = [[float(t), f"gs_{GS}__t0_" + t.replace(".", "p")] for t in (T0S or ["0.6"])]   # code t0 0.6 = paper 0.4
ONLY = os.environ.get("SUN_CFGS", "").split()


def e_dir_value(e_dir: str) -> float:
    return float(e_dir[2:].replace("n", "-").replace("p", "."))


# Fig. 3 configs are named <ads>_s<seed> over many OC20 inputs: host = the input slab's element set
OC20_HOST = {Path(r["cif_file"]).stem: "".join(sorted(set(re.findall(r"[A-Z][a-z]?", r["slab_formula"]))))
             for f in (ROOT / "data" / "transfer").glob("*/adsorption_energies.json")
             for r in json.loads(f.read_text())["results"]}


def configs(base: Path):
    """config dirs of one run: <run>/<config>/, or <run>/<shard>/<tree>/ for sharded runs"""
    for p in sorted(x for x in base.iterdir() if x.is_dir()):
        yield from (sorted(q for q in p.iterdir() if q.is_dir()) if p.name.isdigit() else [p])


def series(exps) -> dict:
    out = {}
    for e in exps:
        base = ROOT / "runs" / "edited" / e
        for cfg in configs(base):
            if ONLY and cfg.name not in ONLY:
                continue
            label = str(cfg.relative_to(base))
            for ads, e_dir, stem in sorted({(d.parts[-3][len("ads_"):], d.parts[-2], d.parts[-1])
                                            for _, g in CONDS for d in cfg.glob(f"{g}/ads_*/E_*/*")
                                            if d.is_dir() and d.name not in ("edited", "relaxed", "converged")}):
                host = (HOST.get(cfg.name.split("_")[0]) or OC20_HOST.get(stem)
                        or HOST[stem.split("_")[0].lower()])
                out[f"{host}_{ads}|{e}|{label}|{stem}|{e_dir}"] = [
                    str(cfg.relative_to(ROOT)), host, e_dir_value(e_dir), ads, f"ads_{ads}/{e_dir}/{stem}/"]
    return out


def main():
    mode, exps = sys.argv[1], sys.argv[2:]
    assert mode == "intpos" and exps, __doc__
    tag = "_" + "_".join(e.replace("paper_", "") for e in exps)
    full = tag + ("_" + "_".join(ONLY) if ONLY else "")
    tag = full if len(full) <= 200 else tag + f"_{len(ONLY)}cfgs"     # file-name length limit
    tag += ("_t0" + "_".join(t.replace(".", "p") for t in T0S)) if T0S else ""
    out = ROOT / "runs" / "reports" / f"sun_{mode}{tag}.json"
    os.chdir(ROOT)                                  # series dirs are repo-relative
    runs = series(exps)
    print(f"[score_runs] {len(runs)} series x {len(CONDS)} t0 -> {out}", flush=True)
    from catgedit import scoring as SG
    SG.score(runs, CONDS, out)


if __name__ == "__main__":
    main()
