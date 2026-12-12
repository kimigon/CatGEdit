#!/usr/bin/env python
"""Candidate list for the Fig. 4c example cards (Pd3Sn(111) Pt, PdZn(101) Au were picked from it).

Reintroduced hosts (pass the 0.9 V_RHE dissolution rule, not on target unedited) and their pair hits with
  - substituents allowed at 0.9 V (Au, Ir, Pd, Pt) and >= 1 non-host substituent in the first shell of the adsorbate O
    (metal atoms within 1.2 x (r_cov(O) + r_cov(M)) of O in the relaxed edited adslab, minimum image)
  - UMA E_seg (dilute-bulk reference, max over non-host substituents; experiments/segregation.py orr) <= +0.3 eV
  - no substituted atom below the slab bottom (bottom_dopants.bottom_atoms_layer) and no atom moved under the slab (under_slab)
Reads runs/reports/stab_runs_summary.json (analyze_runs.py) and runs/reports/eseg_sites_parent_stab_*.json.
    python experiments/orr_catalysts/candidates.py [--root DIR] [--out JSON]    -> runs/reports/orr_candidates.json
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
from ase.data import atomic_numbers, covalent_radii
from ase.geometry import get_distances
from ase.io import read

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "screening"))
sys.path.insert(0, str(ROOT / "experiments" / "coke_resistance"))
from stability_filter import PRECIOUS, U0_ACID, gn_rule  # noqa: E402
from bottom_dopants import unwrap_z  # noqa: E402

U_OP, ESEG_MAX, MULT = 0.9, 0.3, 1.2
EDIR = {"O": "E_1p67", "OH": "E_0p51"}
eta = lambda h: 1.23 - min(4.92 - (h["E_OH"] + 0.35 + 3.20), (h["E_OH"] + 0.35 + 3.20) - (h["E_O"] + 0.05),
                           (h["E_O"] + 0.05) - (h["E_OH"] + 0.35), h["E_OH"] + 0.35)


def under_slab(at, inp, win=0.6, below=1.0):
    """slab atoms of the edited adslab `at` from above the bottom layer that end more than `below` A under it; bottom layer = the atoms
    (same index) within `win` A of the lowest atom of the unedited input adslab `inp`, at its median height in `at`. Index-matched, so a
    rough host bottom is never flagged. ponytail: a bottom-layer atom pushed further down is not flagged."""
    assert len(at) == len(inp)
    slab = [i for i, s in enumerate(inp.get_chemical_symbols()) if s not in ("O", "H")]
    zi, ze = unwrap_z(inp), unwrap_z(at)
    z0 = min(zi[i] for i in slab)
    bot = {i for i in slab if zi[i] <= z0 + win}
    base = np.median([ze[i] for i in bot])
    return [i for i in slab if i not in bot and ze[i] < base - below]


def first_shell(cif, idx):
    """(non-host substituent indices in the first shell of the adsorbate O, first-shell size, symbols)"""
    at = read(cif)
    sym = at.get_chemical_symbols()
    o = next(i for i, s in enumerate(sym) if s == "O")
    metals = [i for i, s in enumerate(sym) if s not in ("O", "H")]
    _, d = get_distances(at.positions[o], at.positions[metals], cell=at.cell, pbc=True)
    cut = [MULT * (covalent_radii[8] + covalent_radii[atomic_numbers[sym[i]]]) for i in metals]
    shell = {m for m, dd, c in zip(metals, d[0], cut) if dd <= c}
    return [i for i in idx if i in shell], len(shell), sym


def main(root):
    REP = root / "runs" / "reports"
    rows = json.load(open(REP / "stab_runs_summary.json"))["rows"]["orr"]
    gn = json.load(open(root / "screening" / "input" / "stability" / "orr_gn.json"))["bulks"]
    ok = {e for e, (u0, _) in U0_ACID.items() if u0 >= U_OP and e in PRECIOUS}
    ES = {}
    for f in sorted(glob.glob(str(REP / "eseg_sites_parent_stab_*.json"))):
        ES.update(json.load(open(f)))
    res = {}
    for sid, r in rows.items():
        b = sid.rsplit("_", 1)[0]
        if not gn_rule(gn[b]["U_alloy"], gn[b]["U_pure"], U_OP) or r["native_E0"]:
            continue
        run = f"orr_set{r['set']}"
        cands = []
        for h in r["hits"]:
            if not h["subs"] or not set(h["subs"]) <= ok:
                continue
            rec = ES.get(f"cand|stab|{run}|{h['arm']}|{sid}|{h['k']}")
            if rec is None or rec.get("e_alone_B_max_nonhost") is None or rec["e_alone_B_max_nonhost"] > ESEG_MAX:
                continue
            if any(a["bottom"] for a in rec["atoms"]):
                continue
            nonhost = [a["idx"] for a in rec["atoms"] if a["nonhost"]]
            cif = (root / "runs" / "edited" / run / r["shard"] / h["arm"] / "gs_10p0__t0_0p6" / f"ads_{h['arm']}" / EDIR[h["arm"]]
                   / f"{sid}_{h['arm']}_adslab" / "converged" / f"{sid}_{h['arm']}_adslab_edited_{h['k']}.cif")
            if under_slab(read(cif), read(root / "data" / "orr" / f"set{r['set']}" / r["shard"] / h["arm"] / "relaxed_structures" / "adslab"
                                          / f"{sid}_{h['arm']}_adslab.cif")):
                continue
            fs, nshell, sym = first_shell(cif, nonhost)
            assert all(sym[a["idx"]] == a["new"] for a in rec["atoms"]), (sid, h["k"])   # idx = edited adslab order
            if not fs:
                continue
            cands.append(dict(arm=h["arm"], k=h["k"], subs=h["subs"], eta=round(eta(h), 3), eseg=round(rec["e_alone_B_max_nonhost"], 3),
                              first_shell=sorted(sym[i] for i in fs), n_shell=nshell, n_nonhost=len(nonhost)))
        if cands:
            res[sid] = dict(host=r["host"], set=r["set"], shard=r["shard"],
                            eta0=round(eta(dict(E_O=r["E_O0"], E_OH=r["E_OH0"])), 3), cands=sorted(cands, key=lambda c: c["eta"]))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "reports" / "orr_candidates.json")
    a = ap.parse_args()
    res = main(a.root)
    json.dump(res, open(a.out, "w"), indent=1)
    print(len(res), "hosts with >= 1 candidate ->", a.out)
    for sid, v in sorted(res.items(), key=lambda kv: kv[1]["cands"][0]["eta"]):
        sets = {}
        for c in v["cands"]:
            sets.setdefault("+".join(c["subs"]), c)
        two = sorted(sets.values(), key=lambda c: c["eta"])[:2]
        print(f"{sid:16s} {'-'.join(v['host']):6s} eta0 {v['eta0']:.2f} n {len(v['cands']):3d} sets {len(sets)} | " +
              " ; ".join(f"{c['arm']}#{c['k']} {'/'.join(c['subs'])} eta {c['eta']:.2f} Eseg {c['eseg']:+.2f} "
                         f"1st {','.join(c['first_shell'])}/{c['n_shell']}" for c in two))
