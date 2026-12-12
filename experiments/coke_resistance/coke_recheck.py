"""Fig. 5 coke pairs of run coke_ni111, with the atoms an edit left under the slab bottom removed.

Arms: C (C* input, ΔE(C*) pushed up) with its swap twin swapCH3 (same slab, CH3*), and CH3 with swapC. A pair = a valid edit and its
valid twin. Where either side has atoms under the slab bottom (bottom_dopants.bottom_atoms_layer), both sides are re-relaxed without
them: UMA uma-s-1p1, every atom free, LBFGS fmax 0.05 / 500, start = the stored relaxed CIF; E_ads = E(adslab) - E(slab) - E_ref.
    python experiments/coke_resistance/coke_recheck.py list [--root DIR]   -> runs/reports/coke_recheck_list.json (no model)
    python experiments/coke_resistance/coke_recheck.py run  [--root DIR]   -> runs/reports/coke_recheck.json (GPU, resume per pair)
pairs(root) = the Fig. 5 pair table with the stripped energies (export_application_tables.py, experiments/segregation.py coke).
"""
import argparse
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bottom_dopants as B  # noqa: E402

RUN = "coke_ni111"
TAG = RUN                                                 # key prefix in coke_recheck.json
ARMS = (("C", "swapCH3"), ("CH3", "swapC"))                 # (edited arm, swap twin); twin adsorbate = twin[4:]
E0 = {"C": -0.8246, "CH3": -2.1071}                         # UMA E_ads on pure Ni(111) (C* hcp, CH3* fcc)


def paths(root):
    d = os.path.join(root, "runs", "reports")
    return os.path.join(d, "coke_recheck_list.json"), os.path.join(d, "coke_recheck.json")


def ok(r):
    """valid, E_ads present, adslab and slab relaxations converged"""
    return bool(r.get("is_valid") and r.get("e_ads") is not None and r.get("converged_adslab") and r.get("converged_slab"))


def tree(root, name):
    """({edit index: valid record + '_cif' (its relaxed CIF)}, number of generated edits) of one arm"""
    out, n = {}, 0
    for f in glob.glob(os.path.join(root, "runs", "edited", RUN, name, "**", "structural_validity_results.json"), recursive=True):
        for r in json.load(open(f)):
            n += 1
            if ok(r):
                c = os.path.join(os.path.dirname(f), r["path"])
                r["_cif"] = os.path.join(os.path.dirname(c), "relaxed", os.path.basename(c))
                out[int(re.search(r"_edited_(\d+)\.cif$", r["path"]).group(1))] = r
    return out, n


def stripped(root):
    """{'arm|k|side': (E_ads, converged)} of the re-relaxed pairs (coke_recheck.json)"""
    f = paths(root)[1]
    out = {}
    for key, v in (json.load(open(f)) if os.path.exists(f) else {}).items():
        t, arm, k, mode = key.split("|")
        if t == TAG and mode == "strip2":
            for side, ads in (("edit", arm), ("twin", "CH3" if arm == "C" else "C")):
                out[f"{arm}|{k}|{side}"] = (v[f"d{ads}_new"] + E0[ads], bool(v[f"d{ads}_conv"]))
    return out


def one_side(arm, d):
    """the edit's own adsorbate moved to its Q4 side (C arm ΔE(C*) > 0, CH3 arm ΔE(CH3*) < 0)"""
    return d is not None and ((d > 0) if arm == "C" else (d < 0))


def pairs(root=B.ROOT):
    """(pairs, own, counts). pairs = every valid (edit, twin) pair: dict(arm, k, dC, dCH3, elements, rec, twin_rec, stripped),
    stripped energies where they exist; a pair with an unconverged stripped side is dropped. own = {arm: {k: (record, ΔE of its own
    adsorbate, None if its stripped relaxation did not converge)}} of every valid edit. counts = {arm: (generated, valid)}."""
    st = stripped(root)
    out, own, counts = [], {}, {}
    for arm, twin in ARMS:
        (a, na), (t, nt) = tree(root, arm), tree(root, twin)
        other = twin[4:]
        counts[arm], counts[twin] = (na, len(a)), (nt, len(t))
        own[arm] = {}
        for k, r in sorted(a.items()):
            s = st.get(f"{arm}|{k}|edit")
            own[arm][k] = (r, None if s and not s[1] else (s[0] if s else r["e_ads"]) - E0[arm])
        for k, r in sorted(a.items()):
            if k not in t:
                continue
            se, stw = st.get(f"{arm}|{k}|edit"), st.get(f"{arm}|{k}|twin")
            if any(s and not s[1] for s in (se, stw)):
                continue
            e = {arm: se[0] if se else r["e_ads"], other: stw[0] if stw else t[k]["e_ads"]}
            out.append(dict(arm=arm, k=k, dC=e["C"] - E0["C"], dCH3=e["CH3"] - E0["CH3"],
                            elements=sorted(set(re.findall(r"[A-Z][a-z]?", r["slab_formula"])) - {"Ni"}),
                            rec=r, twin_rec=t[k], stripped=bool(se or stw)))
    return out, own, counts


def quadrant(p):
    return {(True, True): 1, (False, True): 2, (False, False): 3, (True, False): 4}[(p["dC"] > 0, p["dCH3"] > 0)]


def build_list(root):
    """every valid pair (unstripped energies) with atoms under the slab bottom on either side"""
    from ase.io import read
    items, n = [], 0
    for arm, twin in ARMS:
        (a, _), (t, _) = tree(root, arm), tree(root, twin)
        for k in sorted(a):
            if k not in t:
                continue
            n += 1
            mask = B.edit_indices(a[k]["_cif"])                # twin = same slab and atom order: the edit's mask
            sides = [dict(side=side, ads=ads, cif=os.path.relpath(rec["_cif"], root),
                          drop=[int(i) for i in B.bottom_atoms_layer(read(rec["_cif"]), mask)[0]], e_ref=rec["e_adsorbate_ref"])
                     for side, ads, rec in (("edit", arm, a[k]), ("twin", twin[4:], t[k]))]
            if any(s["drop"] for s in sides):
                items.append(dict(tag=TAG, arm=arm, k=k, sides=sides))
    json.dump(items, open(paths(root)[0], "w"), indent=1)
    print(f"{len(items)} of {n} valid pairs have atoms under the slab bottom -> {paths(root)[0]}")


def run(root):
    from catgedit.adsorption_energy import get_calculator, prepare_systems_from_cif, relax_system, slab_from_relaxed_adslab
    lst, out = paths(root)
    calc = get_calculator("uma-s-1p1", "cuda")
    done = json.load(open(out)) if os.path.exists(out) else {}
    for x in json.load(open(lst)):
        key = f"{x['tag']}|{x['arm']}|{x['k']}|strip2"
        if key in done:
            continue
        r = dict(tag=x["tag"], arm=x["arm"], k=x["k"])
        for s in x["sides"]:
            a = prepare_systems_from_cif(os.path.join(root, s["cif"]), ads_elements=["C", "H"])[0]   # slab atoms first, CIF order kept
            del a[s["drop"]]
            e_ad, c1, _ = relax_system(a, calc, 0.05, 500)
            e_sl, c2, _ = relax_system(slab_from_relaxed_adslab(a), calc, 0.05, 500)
            r[f"d{s['ads']}_new"], r[f"d{s['ads']}_conv"] = e_ad - e_sl - s["e_ref"] - E0[s["ads"]], bool(c1 and c2)
        done[key] = r
        json.dump(done, open(out, "w"), indent=1)
        print(f"{key}: dC {r['dC_new']:+.2f} dCH3 {r['dCH3_new']:+.2f} conv {r['dC_conv']}/{r['dCH3_conv']}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("list", "run"))
    ap.add_argument("--root", default=B.ROOT, help="dir holding runs/ (default: this repo)")
    a = ap.parse_args()
    sys.path.insert(0, B.ROOT)
    build_list(a.root) if a.mode == "list" else run(a.root)
