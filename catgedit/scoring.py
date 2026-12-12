#!/usr/bin/env python
"""Hit scoring of edited / generated adslabs (Methods, "Structural diagnostics and post-relaxation scoring").

A structure is a hit when
  1. both UMA relaxations (adslab and bare slab) converged and |E_ads - target| <= SUN_TOL (0.3 eV),
  2. its adsorbate is still exposed after relaxation (`buried`: the anchor atom did not sink more than 0.3 A below
     the host-element top layer), and
  3. the relaxed slab is one connected component (`slab_connected`).
The rate denominator is every structure listed in the scored structural_validity_results.json files (n_generated).
Every arm of Figs. 2-5 is scored through this file.

  SUN_RUNS='{"<series>": ["<run dir>", "<host>", <target>, "<ads>", "<record path prefix>"], ...}'   (or SUN_RUNS_FILE)
  SUN_CONDS='[[<t0>, "<condition dir under the run dir>"], ...]'   SUN_OUT=<report.json>
  python -m catgedit.scoring              # -> {"conditions": {"<series>|t0<t0>": counts}, "structures": [hits]}
  (from Python: scoring.score(runs, conds, out), as the baseline scripts in experiments/baselines/ do)
  python -m catgedit.scoring selftest     # CPU check of the burial rule on a Fig. 2 input
"""
import json
import os
import sys
from collections import Counter
from functools import reduce
from math import gcd
from pathlib import Path

import numpy as np
from ase.data import atomic_numbers, chemical_symbols, covalent_radii
from ase.geometry import get_distances
from ase.io import read

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.loss.validation import slab_num_components   # noqa: E402

TOL = float(os.environ.get("SUN_TOL", 0.3))
OUT = Path(os.environ.get("SUN_OUT", "runs/reports/sun_scoring.json"))
SUB_MARGIN = 0.3        # A below the host top layer that counts as buried
BOND_TOL = 1.25         # first shell of the anchor: d <= BOND_TOL x (r_cov(anchor) + r_cov(slab atom))


def _runs():
    """(runs, conds) from SUN_RUNS / SUN_RUNS_FILE (same JSON in a file, for long run lists) and SUN_CONDS"""
    runs = json.loads(Path(os.environ["SUN_RUNS_FILE"]).read_text() if "SUN_RUNS_FILE" in os.environ else os.environ["SUN_RUNS"])
    return {k: tuple(v) for k, v in runs.items()}, [tuple(c) for c in json.loads(os.environ["SUN_CONDS"])]


def adsorbate_indices(cif):
    """indices of the atoms tagged `adsorbate` in the CIF's _atom_site_description column (file order = ASE order)"""
    rows, in_loop = [], False
    for line in Path(cif).read_text().splitlines():
        s = line.strip()
        if s.startswith("_atom_site_"):
            in_loop = True
            continue
        if in_loop:
            if not s or s.startswith(("loop_", "_", "#")):
                break
            rows.append(s.split()[-1])
    return [i for i, d in enumerate(rows) if d == "adsorbate"]


def slab_connected(atoms, slab_idx):
    """one connected component (minimum-image graph, cutoff max(5.0 A, 1.5 x covalent-radii sum))"""
    return slab_num_components(atoms[slab_idx]) == 1


def bind_index(atoms, ads_idx, slab_idx):
    """the adsorbate's anchor: its non-H atom closest to the slab (H for H*)"""
    heavy = [i for i in ads_idx if atoms[i].symbol != "H"] or ads_idx
    dmin = [atoms.get_distances(i, slab_idx, mic=True).min() for i in heavy]
    return heavy[int(np.argmin(dmin))]


def binding_atom(atoms, ads_idx, slab_idx):
    """(position, element) of the anchor"""
    i = bind_index(atoms, ads_idx, slab_idx)
    return atoms.positions[i], atoms.get_chemical_symbols()[i]


def heights(atoms, slab_idx):
    """heights (A) along the surface normal with the vacuum gap moved to the cell boundary, so a slab that straddles
    the cell edge comes out in one piece"""
    f = atoms.get_scaled_positions(wrap=True)[:, 2]
    s = np.sort(f[slab_idx])
    k = int(np.argmax(np.diff(np.r_[s, s[0] + 1.0])))         # the largest gap between slab atoms = the vacuum
    n = np.cross(atoms.cell[0], atoms.cell[1]); n /= np.linalg.norm(n)
    return ((f - s[(k + 1) % len(s)]) % 1.0) * abs(atoms.cell[2] @ n)


def buried(at, pre, ads_idx, slab_idx):
    """True if the anchor sits more than SUB_MARGIN below the original surface after relaxation. `pre` = the structure
    before relaxation (same atom order). Surface = median relaxed height of the top-layer atoms of the host elements (the
    elements of the slab's lower half before relaxation, which no method edits); fewer than 3 such atoms -> the 25th
    percentile of the top layer. The host-element reference keeps protruding substituents from lifting the surface."""
    b = bind_index(at, ads_idx, slab_idx)
    hp, h = heights(pre, slab_idx)[slab_idx], heights(at, slab_idx)
    top = hp > np.sort(hp)[-3] - 1.0                           # top layer before relaxation (3rd highest: two adatoms)
    sl, sym = np.asarray(slab_idx), np.array(pre.get_chemical_symbols())
    host = set(sym[sl[hp < np.median(hp)]])
    ref = [i for i in sl[top] if sym[i] in host]
    surf = np.median(h[ref]) if len(ref) >= 3 else np.percentile(h[sl[top]], 25)
    return bool(h[b] < surf - SUB_MARGIN)


def site_env(symbols, positions, cell, bind_pos, bind="O"):
    """(first shell, (first shell, second shell)) of an adsorption site, as sorted element tuples. First shell = slab
    atoms bonded to the anchor (BOND_TOL x covalent-radii sum, minimum image); second shell = slab atoms bonded to a
    first-shell atom, minus the first shell. The first shell is what the Fig. 2e,g pies count."""
    symbols = np.asarray(symbols)
    rcov = np.array([covalent_radii[atomic_numbers[s]] for s in symbols])
    d = get_distances(np.asarray(bind_pos)[None, :], positions, cell=cell, pbc=True)[1][0]
    if not len(d):
        return (), ((), ())
    in1 = d <= (covalent_radii[atomic_numbers[bind]] + rcov) * BOND_TOL
    if not in1.any():
        return (), ((), ())
    dd = get_distances(positions[in1], positions, cell=cell, pbc=True)[1]
    in2 = (dd <= (rcov[in1][:, None] + rcov[None, :]) * BOND_TOL).any(axis=0) & ~in1
    first = tuple(sorted(symbols[in1]))
    return first, (first, tuple(sorted(symbols[in2])))


def reduced_formula(numbers):
    c = Counter(int(z) for z in numbers)
    if not c:
        return ""
    g = reduce(gcd, c.values())
    return "".join(f"{chemical_symbols[z]}{c[z] // g}" if c[z] // g > 1 else chemical_symbols[z]
                   for z in sorted(c, key=lambda z: chemical_symbols[z]))


def selftest():
    """Ni(111)-C* input: as is -> exposed; anchor pushed 1.6 A down -> buried; a slab atom right over the anchor -> still
    exposed (no capping test); five top-layer atoms turned into Te and raised 1.5 A -> exposed (host reference = Ni);
    the first two again with the slab shifted by c/2 across the cell edge."""
    cif = Path(__file__).resolve().parents[1] / "data/benchmark/grid/ni111_C/Ni111_C_hcp.cif"
    at = read(cif)
    ads = adsorbate_indices(cif)
    slab = [i for i in range(len(at)) if i not in set(ads)]
    b = bind_index(at, ads, slab)
    assert not buried(at, at, ads, slab)
    sunk = at.copy(); sunk.positions[b, 2] -= 1.6
    assert buried(sunk, at, ads, slab)
    cap = at.copy(); j = slab[int(np.argmin(at.get_distances(b, slab, mic=True)))]
    cap.positions[j] = at.positions[b] + [0.0, 0.0, 1.8]
    assert not buried(cap, at, ads, slab)
    hp = heights(at, slab)[slab]
    pro, pro_pre = at.copy(), at.copy()
    for t in [slab[i] for i in np.argsort(-hp)[:5]]:
        pro.positions[t, 2] += 1.5
        pro.symbols[t] = pro_pre.symbols[t] = "Te"
    assert not buried(pro, pro_pre, ads, slab)
    for x, want in ((at, False), (sunk, True)):
        y = x.copy(); y.translate([0.0, 0.0, 0.5 * at.cell[2][2]]); y.wrap()
        p = at.copy(); p.translate([0.0, 0.0, 0.5 * at.cell[2][2]]); p.wrap()
        assert buried(y, p, ads, slab) == want, want
    sl = at[slab]
    assert site_env(sl.get_chemical_symbols(), sl.positions, at.cell, at.positions[b], bind="C")[0] == ("Ni",) * 3   # hollow
    print("[sun] selftest ok")


def score(runs, conds, out=OUT):
    """runs {series: [run dir, host, target, ads, record path prefix]}, conds [[t0, condition dir]] -> report JSON at `out`"""
    q, rows = [], {}
    for key, spec in runs.items():
        d, host, target, ads_label = spec[:4]
        prefix = spec[4] if len(spec) > 4 else ""
        for t0, cond in conds:
            base = Path(d) / cond
            n_gen = n_raw = n_bur = n_dis = n_hit = 0
            for rf in sorted(base.rglob("structural_validity_results.json")):
                rel_parts = rf.parent.relative_to(base).parts
                if any(p in ("edited", "relaxed", "converged", "success") for p in rel_parts):
                    continue
                for r in json.loads(rf.read_text()):
                    # record paths are relative to their JSON, which can sit at any level of the run tree
                    if prefix and not (Path(*rel_parts) / r["path"]).as_posix().startswith(prefix):
                        continue
                    n_gen += 1
                    tgt = r["target_energy"] if r.get("target_energy") is not None else target   # baselines: series target
                    if not (r.get("converged_adslab") and r.get("converged_slab")
                            and r.get("e_ads") is not None and abs(r["e_ads"] - tgt) <= TOL):
                        continue
                    n_raw += 1
                    cif = rf.parent / Path(r["path"]).parent / "relaxed" / Path(r["path"]).name
                    if not cif.exists():
                        cif = rf.parent / r["path"]
                    at = read(cif)
                    ads_idx = adsorbate_indices(cif)
                    if not ads_idx:
                        continue
                    slab_idx = [i for i in range(len(at)) if i not in set(ads_idx)]
                    if buried(at, read(rf.parent / r["path"]), ads_idx, slab_idx):
                        n_bur += 1
                        continue
                    if not slab_connected(at, slab_idx):
                        n_dis += 1
                        continue
                    n_hit += 1
                    bind_pos, bind_sym = binding_atom(at, ads_idx, slab_idx)
                    slab = at[slab_idx]
                    q.append({"series": key, "t0": t0, "target": tgt, "host": host, "stem": Path(r["path"]).stem,
                              "e_ads": r["e_ads"], "path": str(cif), "formula": reduced_formula(slab.numbers), "ads": ads_label,
                              "env": site_env(slab.get_chemical_symbols(), slab.positions, at.cell, bind_pos, bind=bind_sym)})
            rows[f"{key}|t0{t0}"] = {"n_generated": n_gen, "n_hit_raw": n_raw, "n_buried_relaxed": n_bur,
                                     "n_disconnected_relaxed": n_dis, "n_hit": n_hit}
            print(f"[sun] {key:34s} t0{t0}: gen {n_gen}, hit_raw {n_raw}, buried {n_bur}, disconnected {n_dis}, hit {n_hit}",
                  flush=True)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(
        {"tol": TOL, "burial": "subsurface",
         "filter": "post-relax buried = anchor >0.3 A below the host-element top-layer median + slab connectivity "
                   "(max(5.0 A, 1.5 r_cov sum) MIC)",
         "conditions": rows,
         "structures": [{k: (list(v) if isinstance(v, tuple) else v) for k, v in x.items()} for x in q]},
        indent=2, default=list))
    print(f"[sun] wrote {out}")


def main():
    score(*_runs(), OUT)


if __name__ == "__main__":
    selftest() if sys.argv[1:] == ["selftest"] else main()
