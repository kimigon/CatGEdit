#!/usr/bin/env python
"""Bulk stability pre-filter of the acidic ORR screen (Fig. 4a funnel; Methods "Electrochemically stable acidic ORR catalyst screening").

Pool (input/bulks.pkl = OC20 bulk database): metals only, <= 2 elements, no toxic / radioactive element -> 1,733 bulks
(996 without and 737 with a precious element).

  hull     Materials Project energy_above_hull < 0.1 eV/atom -> input/bulk_ids_{nonprec,orr}_hull0p1.txt (907 + 700 = 1,607).
           Uses the shipped snapshot input/stability/hull_mp.json; --fetch queries MP again and overwrites it.
  orr_gn   Greeley-Norskov dissolution potential (acid, U_op = 0.9 V_RHE = V_SHE at pH 0) on the 700 precious hull bulks:
           U_diss(e, bulk) = U0(e) + dmu_e / n_e, dmu_e from the MP convex hull (the facet just e-poorer than the bulk);
           keep = every element U_diss >= U_op, or a leaching alloy whose remaining element has U0 >= U_op (noble skin)
           -> input/bulk_ids_orr_gn09.txt (482), input/stability/{orr_gn.json, orr_subs.txt}.
           --u 0.6 --tag sens gives the loose substituent list used for the edits (Ag Au Ir Os Pd Pt Rh); hits are post-filtered at 0.9 V.
  selftest rule checks (no data, no network).

MP phase diagrams are cached per chemical system in input/mp_cache/ (not shipped). MP API key: ~/.config/.pmgrc.yaml or $MP_API_KEY.
"""
import argparse
import json
import pickle
from pathlib import Path

HERE = Path(__file__).resolve().parent
INP, STAB, CACHE = HERE / "input", HERE / "input" / "stability", HERE / "input" / "mp_cache"

PRECIOUS = {"Ru", "Rh", "Pd", "Ag", "Os", "Ir", "Pt", "Au"}
TOXIC = {"Be", "As", "Se", "Cd", "Sb", "Hg", "Tl", "Pb"}
RADIOACTIVE = {"Tc", "Pm", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu"}

# Acid standard dissolution potentials M^n+ / M (V vs SHE, 1 M; CRC Handbook "Electrochemical Series", Bard-Parsons-Jordan 1985).
# (U0, n electrons per metal atom). Os: OsO4 + 8H+ + 8e- -> Os + 4H2O. W: W3+/W.
U0_ACID = {
    "Au": (1.498, 3), "Pt": (1.18, 2), "Ir": (1.156, 3), "Pd": (0.951, 2), "Os": (0.85, 8), "Ag": (0.7996, 1),
    "Rh": (0.758, 3), "Ru": (0.455, 2),
    "Cu": (0.3419, 2), "Bi": (0.308, 3), "Re": (0.300, 3), "W": (0.1, 3), "Sn": (-0.1375, 2), "Mo": (-0.200, 3),
    "Ni": (-0.257, 2), "Co": (-0.28, 2), "In": (-0.3382, 3), "Fe": (-0.447, 2), "Ga": (-0.549, 3), "Ta": (-0.6, 3),
    "Cr": (-0.744, 3), "Zn": (-0.7618, 2), "Nb": (-1.099, 3), "V": (-1.175, 2), "Mn": (-1.185, 2), "Zr": (-1.45, 4),
    "Hf": (-1.55, 4), "Ti": (-1.630, 2), "Al": (-1.662, 3), "Sc": (-2.077, 3), "Y": (-2.372, 3), "Na": (-2.71, 1),
    "Ca": (-2.868, 2), "Sr": (-2.899, 2), "K": (-2.931, 1), "Rb": (-2.98, 1), "Cs": (-3.026, 1),
}


def pools(path=INP / "bulks.pkl"):
    """{'nonprec': [(src_id, formula, elements)], 'orr': [...]}: metals, <= 2 elements, no toxic / radioactive element"""
    from pymatgen.core import Element
    db = pickle.load(open(path, "rb"))
    out = {"nonprec": [], "orr": []}
    for b in db:
        s = set(b["atoms"].get_chemical_symbols())
        if len(s) > 2 or s & (TOXIC | RADIOACTIVE) or not all(Element(x).is_metal for x in s):
            continue
        out["orr" if s & PRECIOUS else "nonprec"].append((b["src_id"], b["atoms"].get_chemical_formula(mode="reduce"), sorted(s)))
    assert (len(out["nonprec"]), len(out["orr"])) == (996, 737), {k: len(v) for k, v in out.items()}
    return out


def read_ids(path):
    return [t for t in open(path).read().split() if t]


def write_ids(path, ids):
    Path(path).write_text("\n".join(sorted(ids)) + "\n")
    print(f"  -> {path} ({len(ids)})")


_MPR = None


def mpr():
    global _MPR
    if _MPR is None:
        from mp_api.client import MPRester
        _MPR = MPRester()
    return _MPR


def phase_diagram(chemsys):
    """MP phase diagram of one chemical system, cached in input/mp_cache/ so reruns use the same snapshot"""
    from pymatgen.analysis.phase_diagram import PhaseDiagram
    f = CACHE / f"pd_{chemsys}.pkl"
    if not f.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        pickle.dump(mpr().get_entries_in_chemsys(chemsys.split("-")), open(f, "wb"))
    return PhaseDiagram(pickle.load(open(f, "rb")))


# ------------------------------------------------------------------ hull
def cmd_hull(a):
    P = pools()
    snap = STAB / "hull_mp.json"
    if a.fetch or not snap.exists():
        ids = [i for v in P.values() for i, _, _ in v]
        docs = mpr().materials.summary.search(material_ids=ids, fields=["material_id", "energy_above_hull"])
        STAB.mkdir(parents=True, exist_ok=True)
        json.dump({str(d.material_id): d.energy_above_hull for d in docs}, open(snap, "w"), indent=0)
    eh = json.load(open(snap))
    for k, v in P.items():
        keep = [i for i, _, _ in v if eh.get(i) is not None and eh[i] < a.cut]
        print(f"{k}: {len(v)} bulks, {len(keep)} with E_hull < {a.cut}, {sum(i not in eh for i, _, _ in v)} not in the MP snapshot")
        write_ids(INP / f"bulk_ids_{k}_hull0p1.txt", keep)


# ------------------------------------------------------------------ ORR Greeley-Norskov
def dmu(pd, comp, el):
    """mu_el(pure) - mu_el on the hull facet just el-poorer than comp (eV per el atom, >= 0); 0 for a unary"""
    from pymatgen.core import Composition, Element
    c = comp.fractional_composition
    if c[el] > 1 - 1e-9:
        return 0.0
    eps, others = 1e-4, [str(x) for x in c.elements if str(x) != el]
    c2 = Composition({**{el: c[el] - eps}, **{o: c[o] + eps / len(others) for o in others}})
    mu = pd.get_composition_chempots(c2)[Element(el)]
    return max(0.0, pd.el_refs[Element(el)].energy_per_atom - mu)


def gn_rule(u_alloy, u_pure, u_op):
    """'intact' if every element survives in the alloy, 'skin' if a partner leaches but a remaining element survives as pure metal"""
    if all(u >= u_op for u in u_alloy.values()):
        return "intact"
    # U_alloy >= U_pure, so an element with U_pure >= U_op never leaches: it is the skin left behind
    return "skin" if any(u_pure[e] >= u_op for e in u_alloy) else None


def cmd_orr_gn(a):
    from pymatgen.core import Composition
    P = {i: (i, f, e) for i, f, e in pools()["orr"]}
    rows = [P[i] for i in read_ids(INP / "bulk_ids_orr_hull0p1.txt")]
    res = {}
    for n, (i, f, els) in enumerate(sorted(rows, key=lambda r: "-".join(r[2]))):
        pd = phase_diagram("-".join(els))
        d = {e: dmu(pd, Composition(f), e) for e in els}
        ua = {e: U0_ACID[e][0] + d[e] / U0_ACID[e][1] for e in els}
        up = {e: U0_ACID[e][0] for e in els}
        res[i] = dict(formula=f, sys="-".join(els), dmu=d, U_alloy=ua, U_pure=up, verdict=gn_rule(ua, up, a.u))
        if n % 50 == 0:
            print(f"[{n}/{len(rows)}] {i} {f} {res[i]['verdict']}", flush=True)
    STAB.mkdir(parents=True, exist_ok=True)
    t = f"_{a.tag}" if a.tag else ""
    json.dump(dict(cond=dict(u_op=a.u, table="U0_ACID"), bulks=res), open(STAB / f"orr_gn{t}.json", "w"), indent=1)
    keep = [i for i, v in res.items() if v["verdict"]]
    n_int = sum(v["verdict"] == "intact" for v in res.values())
    print(f"ORR GN acid U_op {a.u}: {len(keep)} / {len(res)} (intact {n_int}, skin {len(keep) - n_int})")
    write_ids(INP / (f"bulk_ids_orr_gn{t}.txt" if t else "bulk_ids_orr_gn09.txt"), keep)
    ok = sorted(e for e, (u, _) in U0_ACID.items() if u >= a.u)
    print("substituent elements:", ok)
    (STAB / f"orr_subs{t}.txt").write_text(" ".join(ok) + "\n")


def cmd_selftest(a):
    up = {"Ag": 0.80, "Na": -2.71, "Pd": 0.951, "Ru": 0.455, "Au": 1.498}
    assert gn_rule({"Ag": 0.95, "Na": -2.0}, up, 0.9) is None          # Na leaches, pure Ag 0.80 < 0.9
    assert gn_rule({"Pd": 1.0, "Ru": 0.6}, up, 0.9) == "skin"           # Ru leaches, Pd skin survives
    assert gn_rule({"Au": 1.6, "Pd": 1.0}, up, 0.9) == "intact"
    assert gn_rule({"Ag": 0.92}, up, 0.9) == "intact"                   # alloy shift lifts Ag above U_op
    print("selftest OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("hull"); p.add_argument("--cut", type=float, default=0.1); p.add_argument("--fetch", action="store_true")
    p.set_defaults(func=cmd_hull)
    p = sp.add_parser("orr_gn"); p.add_argument("--u", type=float, default=0.9); p.add_argument("--tag", default="")
    p.set_defaults(func=cmd_orr_gn)
    p = sp.add_parser("selftest"); p.set_defaults(func=cmd_selftest)
    a = ap.parse_args()
    a.func(a)
