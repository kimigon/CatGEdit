#!/usr/bin/env python
"""Fig. 4 (acidic ORR) and Fig. 5 (Ni(111) coke) result tables from the run data (no model); check_fig4_5.py reads them.

  results/fig4/funnel.csv     stage, n: bulk pool -> E_hull -> 0.9 V dissolution -> hosts edited -> on target before / after editing
  results/fig4/hosts.csv      one row per host of the six edit runs: screening and input E_ads, GN verdict, hits, eta before / best
  results/fig4/hits.csv       one row per pair hit of a GN-stable host with substituents in {Au, Ir, Pd, Pt}, with the UMA E_seg
  results/fig5/funnel.csv     per edit (C*, CH3*): generated, valid, valid pairs, one-side hits
  results/fig5/edits.csv      one row per valid edited structure, pair values after the bottom strip, first shell, UMA E_seg (Q4)
  results/fig5/eseg_cu111_validation.csv   UMA E_seg of Ag / Pd / Rh / Ti / W in Cu(111) vs Han et al. (2009)
Raw inputs under --root: runs/reports/stab_runs_summary.json (analyze_runs.py), screening/input/bulks.pkl,
runs/edited/coke_ni111, runs/reports/{coke_recheck.json, eseg_bulkref.json, eseg_sites_parent.json,
eseg_sites_parent_stab_*.json}. Shipped inputs from this repo: screening/input/{bulk_ids_*.txt, stability/orr_gn.json}.
    python experiments/export_application_tables.py [--root DIR] [--out results]
"""
import argparse
import csv
import glob
import json
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / "screening"))
sys.path.insert(0, str(CODE / "experiments" / "coke_resistance"))
import coke_recheck as CR  # noqa: E402
from stability_filter import PRECIOUS, U0_ACID, gn_rule, pools  # noqa: E402

U_OP = 0.9
OK = sorted(e for e, (u, _) in U0_ACID.items() if u >= U_OP and e in PRECIOUS)     # Au, Ir, Pd, Pt
INP = CODE / "screening" / "input"
r3 = lambda v: "" if v is None else round(v, 3)


def eta(e_o, e_oh):
    """ORR overpotential (CHE, 0 V_RHE): G_O = E_O + 0.05, G_OH = E_OH + 0.35, G_OOH = G_OH + 3.20"""
    if e_o is None or e_oh is None:
        return None
    g_o, g_oh = e_o + 0.05, e_oh + 0.35
    return 1.23 - min(4.92 - (g_oh + 3.20), g_oh + 3.20 - g_o, g_o - g_oh, g_oh)


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{path}: {len(rows)} rows")


def fig4(root, out):
    rows = json.load(open(root / "runs" / "reports" / "stab_runs_summary.json"))["rows"]["orr"]
    gn = json.load(open(INP / "stability" / "orr_gn.json"))["bulks"]
    es = {}
    for f in sorted(glob.glob(str(root / "runs" / "reports" / "eseg_sites_parent_stab_*.json"))):
        es.update({k: v for k, v in json.load(open(f)).items() if k.startswith("cand|stab|orr_set")})
    n = lambda f: len(open(INP / f).read().split())
    P = pools(root / "screening" / "input" / "bulks.pkl")
    hosts, hits = [], []
    for sid, r in sorted(rows.items()):
        bid = sid.split("_")[0]
        v = gn_rule(gn[bid]["U_alloy"], gn[bid]["U_pure"], U_OP)
        allowed = [h for h in r["hits"] if set(h["subs"]) <= set(OK)]
        best = min(allowed, key=lambda h: eta(h["E_O"], h["E_OH"]), default=None)
        hosts.append(dict(surface_id=sid, bulk_id=bid, formula=gn[bid]["formula"], host_elements=";".join(r["host"]), set=r["set"],
                          E_O_screen=r3(r["E_O"]), E_OH_screen=r3(r["E_OH"]), E_O0=r3(r["E_O0"]), E_OH0=r3(r["E_OH0"]),
                          eta0=r3(eta(r["E_O0"], r["E_OH0"])), gn_verdict=v or "", native_E0=r["native_E0"], n_generated=r["n_gen"],
                          n_pairs=len(r["pairs"]), n_hits=len(r["hits"]), n_hits_allowed=len(allowed),
                          restored=bool(v and not r["native_E0"] and allowed),
                          best_arm=best["arm"] if best else "", best_k=best["k"] if best else "",
                          best_subs=";".join(best["subs"]) if best else "", best_eta=r3(eta(best["E_O"], best["E_OH"]) if best else None)))
        if not v:
            continue
        for h in allowed:
            c = es.get(f"cand|stab|orr_set{r['set']}|{h['arm']}|{sid}|{h['k']}", {})
            hits.append(dict(surface_id=sid, set=r["set"], arm=h["arm"], k=h["k"], subs=";".join(h["subs"]), E_O=r3(h["E_O"]),
                             E_OH=r3(h["E_OH"]), eta=r3(eta(h["E_O"], h["E_OH"])), eseg_max_nonhost=r3(c.get("e_alone_B_max_nonhost")),
                             bottom_atom=any(a["bottom"] for a in c.get("atoms", []))))
    ok = [h for h in hosts if h["gn_verdict"]]
    write(out / "fig4" / "funnel.csv", [dict(stage=s, n=x) for s, x in (
        ("pool_nonprecious", len(P["nonprec"])), ("pool_precious", len(P["orr"])),
        ("hull_nonprecious", n("bulk_ids_nonprec_hull0p1.txt")), ("hull_precious", n("bulk_ids_orr_hull0p1.txt")),
        ("dissolution_0p9V", n("bulk_ids_orr_gn09.txt")), ("hosts_within_2eV", len(ok)),
        ("on_target_unedited", sum(h["native_E0"] for h in ok)), ("on_target_after_edit", sum(h["restored"] for h in ok)))])
    write(out / "fig4" / "hosts.csv", hosts)
    write(out / "fig4" / "hits.csv", hits)


def fig5(root, out):
    from ase.io import read

    from catgedit.scoring import site_env
    P, own, counts = CR.pairs(root)
    by = {(p["arm"], p["k"]): p for p in P}
    es = json.load(open(root / "runs" / "reports" / "eseg_sites_parent.json"))
    rows = []
    for arm, _ in CR.ARMS:
        for k, (r, d) in own[arm].items():
            at = read(r["_cif"])
            sym = at.get_chemical_symbols()
            slab = [i for i, s in enumerate(sym) if s not in ("C", "H")]
            first, _ = site_env([sym[i] for i in slab], at.positions[slab], at.cell, at.positions[sym.index("C")], bind="C")
            p = by.get((arm, k))
            c = es.get(f"cand|fig4|{arm}|{k}", {}) if p and CR.quadrant(p) == 4 else {}
            rows.append(dict(arm=arm, k=k, substituents=";".join(sorted(set(sym[i] for i in slab) - {"Ni"})), dE_own=r3(d),
                             one_side=CR.one_side(arm, d), pair=bool(p), stripped=p["stripped"] if p else "",
                             dE_C=r3(p["dC"]) if p else "", dE_CH3=r3(p["dCH3"]) if p else "", quadrant=CR.quadrant(p) if p else "",
                             first_shell=";".join(first), eseg_max=r3(c.get("e_alone_B_max")),
                             cif=str(Path(r["_cif"]).relative_to(root))))
    write(out / "fig5" / "funnel.csv", [dict(arm=arm, generated=counts[arm][0], valid=counts[arm][1],
                                             pairs=sum(p["arm"] == arm for p in P),
                                             one_side=sum(CR.one_side(arm, d) for _, d in own[arm].values())) for arm, _ in CR.ARMS])
    write(out / "fig5" / "edits.csv", rows)
    bk = json.load(open(root / "runs" / "reports" / "eseg_bulkref.json"))
    write(out / "fig5" / "eseg_cu111_validation.csv",
          [dict(element=x, eseg_uma=r3(bk[f"validate|Cu111|{x}"]["e_seg_max"]), eseg_han2009=bk[f"validate|Cu111|{x}"]["han_cu111"])
           for x in ("Ag", "Pd", "Rh", "Ti", "W")])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=CODE, help="dir holding runs/ and screening/ (default: this repo)")
    ap.add_argument("--out", type=Path, default=CODE / "results")
    a = ap.parse_args()
    fig4(a.root, a.out)
    fig5(a.root, a.out)
