"""Surface segregation energy E_seg of every substituted atom of a candidate (UMA), with the dilute-bulk reference of
Han, Kitchin & Sholl, J. Chem. Phys. 130, 124710 (2009):

    E_seg,i = [E(S_i) - E(S)] + [E_bulk(P_N) - E_bulk(P_(N-1) X_i)]

  S       the unedited input slab (relaxed input adslab, adsorbate removed)
  S_i     S with the one site i the edit changed turned into its edited element X_i (every other site as in the input)
  P       the input element at i; bulk = fcc Ni 4x4x4 (64 atoms) for the coke pairs, the host compound itself for the ORR hits
          (its OC20 bulk repeated to >= 9.5 A per axis, first site of P -> X)
  negative = X_i prefers its edited surface site over the dilute bulk. Candidate value = max over i.
Slabs: UMA uma-s-1p1 (oc20), every atom free, cell fixed, LBFGS fmax 0.05 / 500 steps. Bulks: cell + positions (FrechetCellFilter),
fmax 0.02 / 500.
  validate  Cu(111) 3x3x6 with one Ag / Pd / Rh / Ti / W in the top layer (Han et al. Fig. 3a)   -> bulk cache "validate|Cu111|X"
  coke      Fig. 5: the Q4 coke pairs (coke_recheck.pairs), edited arm; atoms under the slab bottom skipped
                                                                                     -> site cache "cand|fig4|<arm>|<k>" (e_alone_B_max)
  orr       Fig. 4: the ORR hits of runs/reports/eseg_stab_hits.csv (build_eseg_hits.py) in --runs
                                                         -> site cache "cand|stab|<run>|<arm>|<sid>|<k>" (e_alone_B_max_nonhost)
Caches (resume): $ESEG_BULKREF_JSON (bulk energies; default runs/reports/eseg_bulkref.json) and $ESEG_SITES_PARENT_JSON (slab
relaxations + candidate summaries; default runs/reports/eseg_sites_parent.json). --dry builds every structure, no model.
    python experiments/segregation.py {validate,coke,orr} [--runs a,b] [--limit N] [--dry] [--root DIR]
"""
import argparse
import csv
import json
import os
import pickle
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
from ase.build import bulk, fcc111
from ase.io import read

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / "experiments" / "coke_resistance"))
import bottom_dopants as B  # noqa: E402
from catgedit.adsorption_energy import relax_system, slab_from_relaxed_adslab  # noqa: E402
from catgedit.cif_utils import read_cif_with_tags  # noqa: E402

HAN_CU111 = {"Ag": -0.4, "Pd": -0.1, "Rh": 0.2, "Ti": 0.5, "W": 0.6}   # read off Han et al. Fig. 3a (CN 9), +- 0.1 eV
NSUP = 4
ROOT, DRY = CODE, False                                    # set from the CLI
BULK, SITES, BULK_JSON, SITES_JSON = {}, {}, None, None
BULK_ATOMS, CMPD_ATOMS, CALC = {}, {}, []


def save():
    if not DRY:
        json.dump(BULK, open(BULK_JSON, "w"), indent=1, default=float)
        json.dump(SITES, open(SITES_JSON, "w"), indent=1, default=float)


def calc():
    if not CALC:
        from catgedit.adsorption_energy import get_calculator
        CALC.append(get_calculator("uma-s-1p1", "cuda"))
    return CALC[0]


def relax_slab(atoms):
    if DRY:
        return {"e": float("nan"), "conv": None, "steps": 0}
    t = time.perf_counter()
    a = atoms.copy()
    a.set_constraint()
    e, conv, steps = relax_system(a, calc(), 0.05, 500)
    return {"e": float(e), "conv": bool(conv), "steps": int(steps), "sec": round(time.perf_counter() - t, 1)}


def relax_bulk(atoms):
    if DRY:
        return {"e": float("nan"), "conv": None, "steps": 0}
    from ase.filters import FrechetCellFilter
    from ase.optimize import LBFGS
    a = atoms.copy()
    a.calc = calc()
    opt = LBFGS(FrechetCellFilter(a), logfile=None)
    conv = bool(opt.run(fmax=0.02, steps=500))
    return {"e": float(a.get_potential_energy()), "conv": conv, "steps": int(opt.nsteps),
            "vol_per_atom": float(a.get_volume() / len(a)), "_atoms": a}


def _bulk(key, start, store, name):
    """relax `start`, cache under key; the pure lattice is kept in `store` as the start of its doped copies"""
    r = relax_bulk(start)
    if "_atoms" in r:
        if name:
            store[name] = r["_atoms"].copy()
        del r["_atoms"]
    r.update(n=len(start), formula=start.get_chemical_formula())
    BULK[key] = r
    save()
    print(f"[bulk] {key}: E {r['e']:.4f} conv {r['conv']} steps {r['steps']} n {len(start)}", flush=True)
    return r


def _doped_start(store, name, pure, fresh):
    """the relaxed pure lattice, or (resumed run) the fresh one rescaled to the stored pure volume"""
    start = store.get(name)
    if start is None:
        start = fresh()
        if pure.get("vol_per_atom"):
            start.set_cell(start.cell * (pure["vol_per_atom"] * len(start) / start.get_volume()) ** (1 / 3), scale_atoms=True)
    return start.copy()


def bulk_e(host, x=None):
    """the relaxed 4x4x4 primitive supercell of `host` (ase.build.bulk), pure or with one x"""
    key = f"bulk|{host}|{x or '-'}"
    if key in BULK:
        return BULK[key]
    fresh = lambda: bulk(host) * (NSUP, NSUP, NSUP)
    if x is None:
        return _bulk(key, fresh(), BULK_ATOMS, host)
    start = _doped_start(BULK_ATOMS, host, bulk_e(host), fresh)
    start[0].symbol = x
    return _bulk(key, start, BULK_ATOMS, None)


@lru_cache(None)
def oc20_bulk(bid):
    return next(e["atoms"] for e in pickle.load(open(ROOT / "screening" / "input" / "bulks.pkl", "rb"))
                if e["src_id"] == bid)


def cmpd_e(bid, par=None, x=None):
    """the relaxed host-compound supercell (OC20 bulk `bid`), pure or with its first `par` site -> x.
    ponytail: one site per element; inequivalent sites of the same element are not sampled (take the min over them if it matters)"""
    key = f"bulkc|{bid}|{par or '-'}|{x or '-'}"
    if key in BULK:
        return BULK[key]

    def fresh():
        b = oc20_bulk(bid)
        a = b * [max(1, int(np.ceil(9.5 / np.linalg.norm(v)))) for v in b.cell]
        a.pbc = True
        return a
    if x is None:
        return _bulk(key, fresh(), CMPD_ATOMS, bid)
    start = _doped_start(CMPD_ATOMS, bid, cmpd_e(bid), fresh)
    start[start.get_chemical_symbols().index(par)].symbol = x
    start.pbc = True
    return _bulk(key, start, CMPD_ATOMS, None)


def site(key, atoms):
    """one cached slab relaxation"""
    if key not in SITES:
        SITES[key] = relax_slab(atoms)
        save()
    return SITES[key]


@lru_cache(None)
def _json(path):
    return json.loads(Path(path).read_text())


def parent_cif(ed):
    """the input CIF of edited CIF `ed` (the entry of the nearest .flowedit_manifest.json whose output_dir holds it)"""
    for p in ed.parents:
        m = p / ".flowedit_manifest.json"
        if m.exists():
            hit = [e["cif_path"] for e in _json(str(m)) if (ROOT / e["output_dir"]).resolve() == ed.parent.resolve()]
            assert len(hit) == 1, f"manifest {m}: no unique entry for {ed.parent}"
            return ROOT / hit[0]
    raise FileNotFoundError(f"no .flowedit_manifest.json above {ed}")


def load_hit(path):
    """(relaxed edited adslab, input adslab, slab indices, substituted indices) of <result dir>/relaxed/<name>_edited_<k>.cif"""
    rel = ROOT / path
    ed = rel.parent.parent / rel.name
    adslab, par = read_cif_with_tags(rel), read(parent_cif(ed))
    tags = np.asarray(adslab.get_tags())
    ads, slab = np.where(tags == 2)[0].tolist(), np.where(tags != 2)[0].tolist()
    cs, ps = adslab.get_chemical_symbols(), par.get_chemical_symbols()
    assert len(ps) == len(cs) and ads and all(ps[a] == cs[a] for a in ads), f"{path}: parent/edited order mismatch"
    changed = [i for i in slab if ps[i] != cs[i]]
    mask = set(json.loads((ed.parent / "edit_mask.json").read_text())["edit_indices"])
    assert set(changed) <= mask, f"{path}: substituted atom outside the edit mask -> index alignment broken"
    return adslab, par, slab, changed


def alone(inp, path, bterm, flag=lambda i, x: {}, skip=()):
    """E_seg of each substituted site of the hit at `path` (relaxed edited CIF), X alone in the input slab `inp` (cache key)"""
    adslab, par, slab, changed = load_hit(path)
    par.set_tags(adslab.get_tags())
    Sp = slab_from_relaxed_adslab(par)
    pos = {o: n for n, o in enumerate(slab)}
    rS = site(f"{inp}|S", Sp)
    atoms = []
    for i in (i for i in changed if i not in skip):
        x, p = adslab[i].symbol, par[i].symbol
        t = Sp.copy()
        t[pos[i]].symbol = x
        r = site(f"{inp}|S|{i}|{x}", t)
        atoms.append(dict(idx=i, new=x, parent=p, **flag(i, x), e_alone_B=r["e"] - rS["e"] + bterm(p, x), conv=bool(r["conv"])))
    return atoms, bool(rS["conv"])


def run_validate(limit=None):
    """Cu(111) top-layer substituents vs Han et al.; S here = the substituted slab, S_i -> Cu = the clean one (the same formula)"""
    a_cu = (4 * bulk_e("Cu")["vol_per_atom"]) ** (1 / 3) if not DRY else None   # fcc: 4 atoms per conventional cell
    slab = fcc111("Cu", size=(3, 3, 6), a=a_cu or 3.61, vacuum=7.0)
    slab.pbc = True                                        # UMA needs pbc on every axis (the edited slabs carry it too)
    top = max(range(len(slab)), key=lambda k: slab.positions[k, 2])
    clean = site("Cu111|S", slab)
    for x in HAN_CU111:
        t = slab.copy()
        t[top].symbol = x
        r = site(f"Cu111|S|{top}|{x}", t)
        e = r["e"] - clean["e"] + bulk_e("Cu")["e"] - bulk_e("Cu", x)["e"]
        BULK[f"validate|Cu111|{x}"] = dict(e_seg_max=e, han_cu111=HAN_CU111[x], a_cu=a_cu, conv=bool(r["conv"] and clean["conv"]))
        save()
        print(f"[validate] Cu(111) {x}: E_seg {e:+.3f} (Han et al. {HAN_CU111[x]:+.1f})", flush=True)


def run_coke(limit=None):
    import coke_recheck as CR
    P, _, _ = CR.pairs(str(ROOT))
    q4 = [p for p in P if CR.quadrant(p) == 4][:limit]
    print(f"[coke] {len(q4)} Q4 pairs", flush=True)
    for p in q4:
        key = f"cand|fig4|{p['arm']}|{p['k']}"
        if key in SITES:
            continue
        cif = p["rec"]["_cif"]
        path = os.path.relpath(cif, ROOT)
        bot = set(B.bottom_atoms_layer(read(cif), B.edit_indices(cif))[0])       # = the atoms coke_recheck removed
        inp = os.path.basename(str(parent_cif((ROOT / path).parent.parent / os.path.basename(path))))
        atoms, ref_conv = alone(inp, path, lambda pp, x: bulk_e("Ni")["e"] - bulk_e("Ni", x)["e"], skip=bot)
        if DRY:
            continue
        SITES[key] = dict(input=inp, n_sub=len(atoms), atoms=atoms, e_alone_B_max=max(a["e_alone_B"] for a in atoms), ref_conv=ref_conv)
        save()
        print(f"[coke] {key}: n {len(atoms)} E_seg max {SITES[key]['e_alone_B_max']:+.2f}", flush=True)


def run_orr(limit=None, runs=None):
    rows = [r for r in csv.DictReader(open(ROOT / "runs" / "reports" / "eseg_stab_hits.csv"))
            if int(r["n_changed"]) > 0 and (runs is None or r["run"] in runs)][:limit]
    print(f"[orr] {len(rows)} hits with changed atoms (runs {sorted(runs) if runs else 'all'})", flush=True)
    for r in rows:
        key = f"cand|stab|{r['run']}|{r['arm']}|{r['surface_id']}|{r['edit']}"
        if key in SITES:
            continue
        src = os.path.join(os.path.dirname(r["source_path"]), "relaxed", os.path.basename(r["source_path"]))
        bid, host = r["surface_id"].split("_")[0], set(r["host_elements"].split(";"))
        bot = set(B.bottom_atoms_layer(read(ROOT / src), B.edit_indices(str(ROOT / src)))[0])
        atoms, ref_conv = alone(f"{r['run']}/{os.path.basename(r['parent'])}", src,
                                lambda p, x: cmpd_e(bid)["e"] - cmpd_e(bid, p, x)["e"],
                                flag=lambda i, x: dict(nonhost=x not in host, bottom=i in bot))
        if DRY or not atoms:
            continue
        mx = lambda L: max((a["e_alone_B"] for a in L), default=None)
        nh = [a for a in atoms if a["nonhost"]]
        SITES[key] = dict(input=f"{r['run']}/{os.path.basename(r['parent'])}", n_sub=len(atoms), n_nonhost=len(nh), atoms=atoms,
                          e_alone_B_max=mx(atoms), e_alone_B_max_nonhost=mx(nh),
                          e_alone_B_max_nonhost_nobottom=mx([a for a in nh if not a["bottom"]]), ref_conv=ref_conv)
        save()
        c = SITES[key]
        print(f"[orr] {key}: n {c['n_sub']} (non-host {c['n_nonhost']}) max {c['e_alone_B_max']:+.2f} "
              f"non-host {c['e_alone_B_max_nonhost'] if nh else float('nan'):+.2f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("validate", "coke", "orr"))
    ap.add_argument("--root", type=Path, default=CODE, help="dir holding runs/ and screening/ (default: this repo)")
    ap.add_argument("--runs", help="orr: comma list of runs (default all)")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    ROOT, DRY = a.root, a.dry
    BULK_JSON = os.environ.get("ESEG_BULKREF_JSON") or ROOT / "runs" / "reports" / "eseg_bulkref.json"
    SITES_JSON = os.environ.get("ESEG_SITES_PARENT_JSON") or ROOT / "runs" / "reports" / "eseg_sites_parent.json"
    if not DRY:
        BULK.update(json.load(open(BULK_JSON)) if os.path.exists(BULK_JSON) else {})
        SITES.update(json.load(open(SITES_JSON)) if os.path.exists(SITES_JSON) else {})
    if a.mode == "orr":
        run_orr(a.limit, set(a.runs.split(",")) if a.runs else None)
    else:
        {"validate": run_validate, "coke": run_coke}[a.mode](a.limit)
    print("dry run: structures built, no relaxation" if DRY else "done")
