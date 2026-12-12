#!/usr/bin/env python
"""Hit list for experiments/segregation.py orr (Fig. 4): every pair hit of runs orr_set1..6 (the edit and its swap twin both within
0.3 eV of their targets, T_O 1.67 / T_OH 0.51 eV raw UMA E_ads), the edited arm's structure.
Columns: run, arm, surface_id, edit, source_path (edited CIF), parent (relaxed input adslab CIF), host_elements, n_changed, sites
(the index:element pairs that differ from the input = the relaxations this hit needs before caching).
    python experiments/orr_catalysts/build_eseg_hits.py [--root DIR]   -> runs/reports/eseg_stab_hits.csv
"""
import argparse
import csv
import glob
import json
import re
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE))
from catgedit.cif_utils import read_cif_with_tags  # noqa: E402

T = {"O": 1.67, "OH": 0.51}
TWIN = {"O": "OH", "OH": "O"}
TOL = 0.3


def valid(tree):
    """{(sid, k): (record, result dir)} valid with E_ads"""
    out = {}
    for f in glob.glob(str(tree / "gs_*" / "ads_*" / "E_*" / "*" / "structural_validity_results.json")):
        for r in json.load(open(f)):
            if r.get("is_valid") and r.get("e_ads") is not None:
                m = re.search(r"(mp-\d+_[\d-]+)_[A-Z][A-Za-z]*_adslab(?:_from[A-Z]+)?_edited_(\d+)", r["path"])
                out[m.group(1), int(m.group(2))] = (r, Path(f).parent)
    return out


def changed(src, parent):
    a, p = read_cif_with_tags(src), read_cif_with_tags(parent)
    return [(i, x) for i, (x, y, t) in enumerate(zip(a.get_chemical_symbols(), p.get_chemical_symbols(), p.get_tags()))
            if t != 2 and x != y]


def main(root):
    ed = root / "runs" / "edited"
    out = []
    for k in range(1, 7):
        run, inp = f"orr_set{k}", root / "data" / "orr" / f"set{k}"
        for s, v in json.load(open(inp / "shards.json")).items():
            for arm in T:
                own, twin = valid(ed / run / s / arm), valid(ed / run / s / f"swap{TWIN[arm]}")
                for (sid, kk), (r, d) in own.items():
                    t = twin.get((sid, kk))
                    if not (t and abs(r["e_ads"] - T[arm]) <= TOL and abs(t[0]["e_ads"] - T[TWIN[arm]]) <= TOL):
                        continue
                    src, parent = d / r["path"], inp / s / arm / "relaxed_structures" / "adslab" / f"{sid}_{arm}_adslab.cif"
                    ch = changed(src, parent)
                    out.append(dict(run=run, arm=arm, surface_id=sid, edit=kk, source_path=str(src.relative_to(root)),
                                    parent=str(parent.relative_to(root)), host_elements=v["system"].replace("-", ";"),
                                    n_changed=len(ch), sites=";".join(f"{i}:{x}" for i, x in ch)))
    f = root / "runs" / "reports" / "eseg_stab_hits.csv"
    with open(f, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"{len(out)} hits ({sum(r['n_changed'] > 0 for r in out)} with substituted atoms) -> {f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=CODE, help="dir holding data/ and runs/ (default: this repo)")
    main(ap.parse_args().root)
