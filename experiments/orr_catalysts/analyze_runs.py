#!/usr/bin/env python
"""Fig. 4 edit runs -> per-host rows (runs/reports/stab_runs_summary.json, read by export_application_tables.py and candidates.py).

Runs orr_set1..6 (experiments/orr_catalysts/submit_set.sh): every host within 2 eV of both targets of the 700 precious hull bulks,
100 edits per arm (O*, OH*) with the loose substituent set + host elements; every valid edit re-evaluated with the counterpart
adsorbate (swap twin). Per host (surface id):
  E_O / E_OH     strongest-binding screening E_ads (step4), E_O0 / E_OH0 = the input relaxed with the edit protocol (free_all, E0)
  native_E0      both E0 within 0.3 eV of the targets (T_O 1.67, T_OH 0.51 eV; raw UMA E_ads) = "unedited on target"
  pairs / hits   every valid edit with a valid twin (E_O, E_OH, substituents = edited slab elements - host elements); hit = the edit
                 and its twin both within 0.3 eV of their targets
The 0.9 V dissolution filter of hosts and substituents is applied downstream (export_application_tables.py).

    python experiments/orr_catalysts/analyze_runs.py [--root <dir holding data/, runs/ and screening/>] [--out <json>]
"""
import argparse
import csv
import glob
import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOL, T = 0.3, {"O": 1.67, "OH": 0.51}
TWIN = {"O": "OH", "OH": "O"}
els = lambda f: set(re.findall(r"[A-Z][a-z]?", f or ""))


def n_generated(tree):
    """{surface_id: number of generated edits} (every record of structural_validity_results.json, valid or not)"""
    out = defaultdict(int)
    for f in glob.glob(str(tree / "gs_*" / "ads_*" / "E_*" / "*" / "structural_validity_results.json")):
        for r in json.load(open(f)):
            out[re.search(r"(mp-\d+_[\d-]+)_", r["path"]).group(1)] += 1
    return out


def records(tree):
    """{(surface_id, k): record} of the valid structures with E_ads in one tree"""
    out = {}
    for f in glob.glob(str(tree / "gs_*" / "ads_*" / "E_*" / "*" / "structural_validity_results.json")):
        for r in json.load(open(f)):
            if not r.get("is_valid") or r.get("e_ads") is None:
                continue
            m = re.search(r"(mp-\d+_[\d-]+)_[A-Z][A-Za-z]*_adslab(?:_from[A-Z]+)?_edited_(\d+)", r["path"])
            out[m.group(1), int(m.group(2))] = r
    return out


def e0(d):
    """{surface_id: E0} of an input directory (the chain's free_all relax of the unedited input)"""
    f = Path(d) / "adsorption_energies.json"
    if not f.exists():
        return {}
    return {re.match(r"(mp-\d+_[\d-]+)_", r["cif_file"]).group(1): r["e_ads"] for r in json.load(open(f))["results"]
            if r.get("e_ads") is not None}


def orr(root):
    ED, INP, PIPE = root / "runs" / "edited", root / "data" / "orr", root / "screening"
    rows = {}
    for k in range(1, 7):
        exp, inp = f"orr_set{k}", INP / f"set{k}"
        best = {a: {r["surface_id"]: float(r["adsorption_energy"]) for r in
                    csv.DictReader(open(PIPE / "results" / f"step3_{a}_orr_set{k}_results_per_surface_best_ads.csv"))} for a in T}
        for s, v in json.load(open(inp / "shards.json")).items():
            host = set(v["system"].split("-"))
            base = {a: e0(inp / s / a) for a in T}
            own = {a: records(ED / exp / s / a) for a in T}
            ngen = {a: n_generated(ED / exp / s / a) for a in T}
            twin = {a: records(ED / exp / s / f"swap{TWIN[a]}") for a in T}
            for sid in v["surfaces"]:
                hits, pairs = [], []
                for a in T:
                    for (x, kk), r in own[a].items():
                        t = twin[a].get((x, kk))
                        if x != sid or not t:
                            continue
                        g = {a: r["e_ads"], TWIN[a]: t["e_ads"]}
                        p = dict(arm=a, k=kk, E_O=g["O"], E_OH=g["OH"], subs=sorted(els(r["slab_formula"]) - host))
                        pairs.append(p)
                        if abs(r["e_ads"] - T[a]) <= TOL and abs(t["e_ads"] - T[TWIN[a]]) <= TOL:
                            hits.append(p)
                nv = sum(1 for (x, _) in own["O"] if x == sid) + sum(1 for (x, _) in own["OH"] if x == sid)
                rows[sid] = dict(set=k, host=sorted(host), native=all(abs(best[a][sid] - T[a]) <= TOL for a in T),
                                 E_O=best["O"][sid], E_OH=best["OH"][sid], E_O0=base["O"].get(sid), E_OH0=base["OH"].get(sid),
                                 native_E0=all(base[a].get(sid) is not None and abs(base[a][sid] - T[a]) <= TOL for a in T),
                                 shard=s, n_valid=nv, hits=hits, pairs=pairs,
                                 n_gen=ngen["O"].get(sid, 0) + ngen["OH"].get(sid, 0))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "reports" / "stab_runs_summary.json")
    a = ap.parse_args()
    rows = orr(a.root)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(rows={"orr": rows}), open(a.out, "w"), indent=1)
    print(f"{len(rows)} hosts, {sum(len(r['pairs']) for r in rows.values())} pairs, {sum(len(r['hits']) for r in rows.values())} hits "
          f"-> {a.out}")
