#!/usr/bin/env python
"""Edit inputs of the two application screens (Fig. 4 ORR, Fig. 5 coke). No model; CPU only.

Layout read by the edit chain (scripts/edit_chain.sh, EXP=coke_ni111 | orr_set<k>):
  data/coke | data/orr/set<k>/<shard> / <ads>/relaxed_structures/adslab/*.cif + adsorption_energies.json (E0, n_slab/n_vac), or
  before the chain's relax: data/.../<ads>/<sid>_<ads>.cif + inputs_manifest.json (n_slab/n_vac).

--stage
  orr    Fig. 4: per surface, the strongest-binding step4 E_ads of O* and OH* (step3_<ads><pipe_tag>_results_per_surface_best_ads.csv in
         $PIPE_DIR, default screening); hosts with |E_O - 1.67| <= 2 and |E_OH - 0.51| <= 2 eV (raw E_ads;
         --include_hits also keeps hosts already within 0.3 eV of both) -> screening/export_edit_inputs.py -> one shard per host
         element system (<= 50 surfaces) + shards.json. Called by experiments/orr_catalysts/submit_set.sh.
  coke   Fig. 5: Ni(111) 3x3x6 inputs, C* at its most stable site (hcp; built by catgedit/fcc111_inputs.py --systems Ni:C
         --base data/coke/_build) and CH3* fcc (data/benchmark/mono/ni111_CH3; lowest of the 4 sites in the UMA site scan:
         fcc -2.107, hcp -2.075, bridge -1.967, top -1.933 eV).
  check  open every input with the same tight factorization + round-trip as FlowEdit (a structure that fails is skipped silently by
         the edit sweep, so it is reported here); --root DIR limits it to one directory (the chain checks each shard after relax).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

BASE = ROOT / "data"
ADS_EL = {"O": ["O"], "OH": ["O", "H"], "C": ["C"], "CH3": ["C", "H"]}
PIPE = Path(os.environ.get("PIPE_DIR", ROOT / "screening"))
WINDOW, MIN_DELTA, SHARD_SIZE = 2.0, 0.3, 50
TARGET = {"O": 1.67, "OH": 0.51}


def stem(r: dict) -> str:
    return Path(r["cif_file"]).stem


def stage_coke() -> None:
    build = json.loads((BASE / "coke" / "_build" / "all" / "adsorption_energies.json").read_text())
    (c,) = [r for r in build["results"] if r["adsorbate"] == "C"]
    mono = BASE / "benchmark" / "mono" / "ni111_CH3"
    (ch3,) = [r for r in json.loads((mono / "adsorption_energies.json").read_text())["results"] if stem(r) == "Ni111_CH3_fcc"]
    for a, r, src in (("C", c, BASE / "coke" / "_build" / "all" / c["cif_file"]), ("CH3", ch3, mono / ch3["cif_file"])):
        name = f"Ni111_{a}_{r['site']}.cif"
        d = BASE / "coke" / a
        if d.exists():
            shutil.rmtree(d)
        (d / "relaxed_structures" / "adslab").mkdir(parents=True)
        shutil.copyfile(src, d / "relaxed_structures" / "adslab" / name)
        e = dict(r, cif_file=name, source_cif=str(src.relative_to(ROOT)))
        assert (e["n_slab"], e["n_vac"]) == (6, 8), e
        (d / "adsorption_energies.json").write_text(json.dumps(
            {"metadata": {"note": "Fig. 5 coke input: Ni(111) 3x3x6, most stable site, UMA free_all E0"}, "results": [e]}, indent=1))
        print(f"[coke] {a}: {name}  E0 = {e['e_ads']:.4f} eV  (site {e.get('site', 'fcc')})")


def stage_orr(out_name: str, bulk_ids: Path | None, include_hits: bool, tag: str = "_orr") -> None:
    from ase.io import read

    best = {a: {r["surface_id"]: float(r["adsorption_energy"])
                for r in csv.DictReader(open(PIPE / "results" / f"step3_{a}{tag}_results_per_surface_best_ads.csv"))}
            for a in TARGET}
    sids = sorted(set(best["O"]) & set(best["OH"]))
    if bulk_ids:
        keep = set(bulk_ids.read_text().split())
        sids = [s for s in sids if s.rsplit("_", 1)[0] in keep]
    d = {s: max(abs(best[a][s] - TARGET[a]) for a in TARGET) for s in sids}           # box = the larger of the two distances
    hits = [s for s in sids if d[s] <= MIN_DELTA]
    cands = [s for s in sids if d[s] <= WINDOW and (include_hits or d[s] > MIN_DELTA)]
    print(f"[orr] {len(sids)} surfaces: both-window hit {len(hits)}, candidates {len(cands)} (hits included: {include_hits}), "
          f"outside box {len([s for s in sids if d[s] > WINDOW])}")
    out = BASE / out_name
    if out.exists():
        shutil.rmtree(out)
    exp = out / "_export"
    exp.mkdir(parents=True)
    with open(exp / "candidates_all.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["surface_id", "E_O", "E_OH"])
        w.writerows([s, best["O"][s], best["OH"][s]] for s in cands)
    subprocess.run([sys.executable, str(ROOT / "screening/export_edit_inputs.py"), "--candidates", str(exp / "candidates_all.csv"),
                    "--pipeline_dir", str(PIPE), "--out", str(exp), "--ads", "O", "OH", "--tag", tag], check=True)
    man = {a: json.loads((exp / a / "inputs_manifest.json").read_text()) for a in TARGET}
    dropped = [s for s in cands if not all(f"{s}_{a}" in man[a] for a in TARGET)]
    cands = [s for s in cands if s not in dropped]
    print(f"[orr] excluded {len(dropped)} (layer spacing not measurable in O or OH input), edited {len(cands)}")
    sysof = {s: "-".join(sorted(set(read(exp / "O" / f"{s}_O.cif").get_chemical_symbols()) - {"O", "H"})) for s in cands}
    shard, k = {}, 0
    for sy in sorted(set(sysof.values())):
        grp = [s for s in cands if sysof[s] == sy]
        for j in range(0, len(grp), SHARD_SIZE):
            k += 1
            shard.update({s: k for s in grp[j:j + SHARD_SIZE]})
    (out / "shards.json").write_text(json.dumps(
        {str(i): {"system": sysof[next(s for s in cands if shard[s] == i)], "surfaces": [s for s in cands if shard[s] == i]}
         for i in range(1, k + 1)}, indent=1))
    for name, rows in (("candidates.csv", cands), ("screening_hits.csv", hits), ("excluded.csv", dropped)):
        with open(out / name, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["surface_id", "E_O", "E_OH", "shard"])
            w.writerows([s, best["O"][s], best["OH"][s], shard.get(s, "")] for s in rows)
    for i in range(1, k + 1):
        for a in TARGET:
            dd = out / str(i) / a
            dd.mkdir(parents=True)
            sub = {f"{s}_{a}": man[a][f"{s}_{a}"] for s in cands if shard[s] == i}
            for st in sub:
                shutil.copy2(exp / a / f"{st}.cif", dd / f"{st}.cif")
            (dd / "inputs_manifest.json").write_text(json.dumps(sub, indent=1))
    print(f"[orr] {k} shards ({len(set(sysof.values()))} host systems) -> {out}")


def check(exp: str | None, root: Path | None = None) -> int:
    """relaxed CIF + adsorption_energies.json n_slab/n_vac when the relax output exists, else the raw CIF + inputs_manifest.json"""
    from catgedit.cif_utils import cif_to_factorized

    root = root or BASE / exp
    dirs = sorted({p.parent for n in ("adsorption_energies.json", "inputs_manifest.json")
                   for p in root.rglob(n) if not {"_build", "_export"} & set(p.parts)})
    n, bad = 0, []
    for d in dirs:
        ads = d.name
        if (d / "adsorption_energies.json").exists():
            items = [(stem(r), r.get("n_slab"), r.get("n_vac"), r.get("error"),
                      [d / "relaxed_structures" / "adslab" / f"{stem(r)}{s}.cif" for s in ("_adslab", "")])
                     for r in json.loads((d / "adsorption_energies.json").read_text())["results"]]
        else:
            items = [(k, v.get("n_slab"), v.get("n_vac"), None, [d / f"{k}.cif"])
                     for k, v in json.loads((d / "inputs_manifest.json").read_text()).items()]
        for k, ns, nv, err, cands in items:
            if err is not None or ns is None:
                bad.append((str(d.relative_to(BASE)), k, f"error={err} n_slab={ns}"))
                continue
            cif = next((p for p in cands if p.exists()), None)
            try:
                if cif is None:
                    raise FileNotFoundError(cands[0])
                cif_to_factorized(cif, ads_elements=ADS_EL[ads], n_slab=int(ns), n_vac=int(nv),
                                  device="cpu", factorization="tight", validate_roundtrip=True)
                n += 1
            except Exception as e:  # noqa: BLE001
                bad.append((str(d.relative_to(BASE)), k, f"{type(e).__name__}: {e}"))
    for b in bad:
        print("[check FAIL]", *b)
    print(f"[check {os.path.relpath(root, ROOT)}] {n} ok, {len(bad)} failed")
    return len(bad)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["orr", "coke", "check"], required=True)
    ap.add_argument("--exp", choices=["coke"], help="check: data/<exp>")
    ap.add_argument("--root", type=Path, default=None, help="check: only this directory")
    ap.add_argument("--out", default=None, help="orr: data/<out> (orr/set<k>)")
    ap.add_argument("--bulk_ids", type=Path, default=None, help="orr: only surfaces of these bulks")
    ap.add_argument("--include_hits", action="store_true", help="orr: also edit hosts already in both windows")
    ap.add_argument("--pipe_tag", default="_orr", help="orr: step3_<ads><tag> results / <ads>_generated_adslabs<tag>")
    a = ap.parse_args()
    if a.stage == "check":
        sys.exit(1 if check(a.exp, a.root and a.root.resolve()) else 0)
    if a.stage == "orr":
        stage_orr(a.out, a.bulk_ids, a.include_hits, a.pipe_tag)
        check(None, BASE / a.out)        # before relax: the chain refits n_vac after relax and checks again, so warn only
    else:
        stage_coke()
        sys.exit(1 if check("coke") else 0)


if __name__ == "__main__":
    main()
