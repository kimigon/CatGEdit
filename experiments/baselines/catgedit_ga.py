#!/usr/bin/env python3
"""CatGEdit-GA of Fig. 2 (Methods "Baselines"): the GA loop of ga.py with CatGEdit as the variation operator.

  lineage   k = 1, 2, 3: round 1 = the Fig. 2 CatGEdit batch of seed 777 / 778 / 779 (100 structures, already evaluated)
  round r>1 100 NEW structures from the lineage archive (every structure evaluated in rounds < r): parent = tournament (3) on
            fitness -|E_ads - target| among structures that are valid, converged, not buried / split after relaxation (the hit
            rule's checks) and fit the n_slab / n_vac tight cell; one draw per child; n_i = draws won by parent i -> CatGEdit on
            parent i's generated (unrelaxed) structure with num_edits = batch_size = n_i (PG acts within it), source energy = the
            parent's E_ads, code t0 0.8 (= paper t0 0.2), every other setting = the Fig. 2 CatGEdit run. A child whose element
            assignment repeats an archived structure or an earlier child is moved to round<r>_dup/ and replaced by a new draw.
  eval      catgedit/validate.py --check_ads_site -> evaluate_edits.py (UMA uma-s-1p1, fmax 0.05, 500 steps)
  score     catgedit/scoring.py per (lineage, round), round 1 included -> runs/reports/sun_catgedit_ga.json
            (keys <h>_<a>|rbr_rep<k>_r<r>|<stem>|<sign>|t00)
    python experiments/baselines/catgedit_ga.py edit <round> [--cells Ni:O:abs ...]   # GPU (CATGEDIT_CKPT): draw -> CatGEdit -> dedupe, until 100
    python experiments/baselines/catgedit_ga.py eval <round> [--cells ...]            # GPU: validation + E_ads (resumable)
    python experiments/baselines/catgedit_ga.py score [--rounds 3] [--cells ...]      # CPU
    python experiments/baselines/catgedit_ga.py selftest [--cells ...]                # CPU, no model: archive parse, draws, manifest entries
    launcher: experiments/baselines/run_catgedit_ga.sh
Output: runs/edited/catgedit_ga/<stem>/rep<k>/round<r>/<E_label>/p<pass>_<j>/<stem>_r<r>_p<pass>_<j>[_<i>].cif
        + round<r>/_plan_p<pass>.json (parent, its E_ads, n_i, seed per entry)
"""
import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RUNS = REPO / "runs"
sys.path[:0] = [str(REPO), str(HERE), str(REPO / "experiments/editing_benchmark")]
import tasks as G  # noqa: E402
from catgedit import scoring as SG  # noqa: E402
from ga import CELLS, N, REPS, TOUR  # noqa: E402

T0_EDIT = 0.8                                 # code t0 of the round >= 2 edits (round 1 = the Fig. 2 run at 0.6)
OUT = RUNS / "edited/catgedit_ga"
REPORT = RUNS / "reports/sun_catgedit_ga.json"
GEN_STAGGER = float(os.environ.get("GEN_STAGGER", 30))   # s between catgedit.edit starts (the model loads one after another)
GEN_PAR = int(os.environ.get("GEN_PAR", 2))             # catgedit.edit processes at once (~4.3 GB RAM, 1.8 GB VRAM each)
SEEDS = (777, 778, 779)                       # lineage k <- Fig. 2 CatGEdit seed k
MAX_PASS = 6                                  # draw -> edit -> dedupe passes per round (pass 0 = the 100 draws)
SKIP = {"edited", "relaxed", "converged", "success"}
PY = os.environ.get("PYTHON", "python")
# = the catgedit.edit arguments of the Fig. 2 CatGEdit runs (scripts/edit_sweep.sh with the editing_benchmark/configs settings)
FLOWEDIT = ["--device", "cuda", "--num_edits", "1", "--ads_retry_max", "3", "--mask_layers", "top:1/3",
            "--elem_source_contrast_w", "3.0", "--source_guidance_scale", "1.0", "--geom_guidance_scale", "1.0",
            "--pg_alpha", "30.0", "--pg_sigma", "1.0", "--pg_feature", "presence"]
ENTRY = dict(guidance_scale=10.0, t0=T0_EDIT, num_steps=120, source_guidance_scale=1.0)


def ok(r):
    return bool(r.get("is_valid") and r.get("converged_adslab") and r.get("converged_slab") and r.get("e_ads") is not None)


def round1(cell, rep):
    """the Fig. 2 CatGEdit run of seed rep: (gs folder, E_<target>/<stem> folder, [(json folder, record)]) for this cell's target.
    The results JSON sits next to the CIFs, or higher up when the run edited several inputs (exp1_4 NiPt: at the gs folder)."""
    stem, _, ads, target, host = CELLS[cell]
    run, sysn = G.catedit_run(host, ads)
    gs = REPO / "runs/edited" / f"{run}{G.SEEDS[rep - 1]}" / sysn / "gs_10p0__t0_0p6"
    for d in sorted((gs / f"ads_{ads}").glob(f"E_*/{stem}")):
        jd = next((j for j in (d, d.parent, d.parent.parent, gs) if (j / "structural_validity_results.json").exists()), None)
        rows = [(jd, r) for r in json.loads((jd / "structural_validity_results.json").read_text())
                if (jd / r["path"]).parent == d] if jd else []
        if rows and abs(rows[0][1].get("target_energy", target) - target) < 2e-3:
            return gs, d, rows
    raise FileNotFoundError(f"{cell} rep {rep}: no round-1 results with target {target} under {gs}")


def rdir(cell, rep, rnd):
    return OUT / CELLS[cell][0] / f"rep{rep}" / f"round{rnd}"


def results_files(d):
    return [f for f in sorted(d.rglob("structural_validity_results.json")) if not SKIP & set(f.relative_to(d).parts)]


def records(cell, rep, upto):
    """every evaluated structure of lineage rep, rounds 1..upto: dict(round, cif, relaxed, e_ads, ok)"""
    out = []
    for rnd in range(1, upto + 1):
        rows = (round1(cell, rep)[2] if rnd == 1 else
                [(f.parent, r) for f in results_files(rdir(cell, rep, rnd)) for r in json.loads(f.read_text())])
        assert len(rows) == N, f"{cell} rep {rep} round {rnd}: {len(rows)} results (expected {N})"
        for d, r in rows:
            done = r.get("e_ads") is not None or r.get("energy_error") is not None or not r.get("is_valid")
            assert done, f"{cell} rep {rep} round {rnd}: {d / r['path']} not evaluated yet"
            cif = d / r["path"]
            out.append(dict(round=rnd, cif=cif, relaxed=cif.parent / "relaxed" / cif.name, e_ads=r.get("e_ads"), ok=ok(r)))
    return out


def key(cif):
    """element assignment = symbols in atom order (CatGEdit keeps the input's atom order)"""
    from ase.io import read
    return tuple(read(cif).get_chemical_symbols())


def prep_parent(x, dst):
    """the parent's GENERATED structure (CatGEdit output before relaxation) as the CatGEdit input, made contiguous along z (largest
    gap moved to the cell boundary) and centred like the Fig. 2 inputs; tags kept. Not the relaxed adslab: relaxation thickens
    most structures past the n_slab 6 / n_vac 8 tight cell -- like the GA, the child inherits the assignment, not the relaxation"""
    import numpy as np
    from catgedit.cif_utils import read_cif_with_tags, write_cif_with_tags
    if not dst.exists():
        a = read_cif_with_tags(x["cif"])
        sp = a.get_scaled_positions()
        zs = np.sort(sp[:, 2])
        k = int(np.argmax(np.diff(np.r_[zs, zs[0] + 1.0])))
        sp[:, 2] = (sp[:, 2] - zs[(k + 1) % len(zs)]) % 1.0
        a.set_scaled_positions(sp)
        a.center(axis=2)
        dst.parent.mkdir(parents=True, exist_ok=True)
        write_cif_with_tags(a, str(dst))
    return dst


def children(cell, rep, rnd):
    d = rdir(cell, rep, rnd)
    return sorted(p for p in d.glob("E_*/p*/*.cif")) if d.exists() else []


_HIT_OK = {}


def hit_ok(x):
    """the hit rule's post-relaxation checks (scoring): anchor not buried and slab in one piece -- a structure the score
    would not count as a hit is no parent either"""
    k = str(x["relaxed"])
    if k not in _HIT_OK:
        from ase.io import read
        ads = SG.adsorbate_indices(x["relaxed"])
        at = read(x["relaxed"])
        slab = [i for i in range(len(at)) if i not in set(ads)]
        _HIT_OK[k] = bool(ads) and not SG.buried(at, read(x["cif"]), ads, slab) and bool(SG.slab_connected(at, slab))
    return _HIT_OK[k]


def draw(cell, rep, rnd, p, need):
    """the plan of pass p: `need` tournament draws on the archive -> [{parent, e_parent, n, output_dir, output_name, seed}]"""
    stem, _, ads, target, host = CELLS[cell]
    xs = records(cell, rep, rnd - 1)
    pdir = rdir(cell, rep, rnd).parent / f"_parents_r{rnd}"
    src = {i: prep_parent(x, pdir / f"r{x['round']}_{x['cif'].name}") for i, x in enumerate(xs) if x["ok"]}
    ns, nv = nslab_nvac(cell)
    thick = {i for i, f in src.items() if not fits(f, ns, nv)}  # ponytail: too-thick parents dropped, not re-cut
    bad = {i for i in src if not hit_ok(xs[i])}
    cand = [i for i in src if i not in thick and i not in bad]
    assert len(cand) >= TOUR, f"{cell} rep {rep}: too few evaluated parents"
    fit = {i: -abs(xs[i]["e_ads"] - target) for i in cand}
    rng = random.Random(f"rbr|{cell}|{rep}|{rnd}|p{p}")
    wins = Counter(max(rng.sample(cand, TOUR), key=fit.get) for _ in range(need))
    elabel = round1(cell, rep)[1].parent.name
    plan = []
    for j, (i, n) in enumerate(sorted(wins.items(), key=lambda t: -fit[t[0]])):
        x = xs[i]
        plan.append(dict(parent=str(src[i].relative_to(REPO)), generated=str(x["cif"].relative_to(REPO)),
                         parent_round=x["round"], e_parent=x["e_ads"],
                         n=n, output_dir=str((rdir(cell, rep, rnd) / elabel / f"p{p}_{j:03d}").relative_to(REPO)),
                         output_name=f"{stem}_r{rnd}_p{p}_{j:03d}.cif", seed=SEEDS[rep - 1] + 100000 * rnd + 10000 * p + j))
    return plan, dict(n_archive=len(xs), n_usable=len(src), n_too_thick=len(thick), n_buried=len(bad),
                      n_candidates=len(cand), best_abs_dE=-max(fit.values()))


def nslab_nvac(cell):
    """the input's n_slab / n_vac, read from the relax json of the cell's input (as edit_sweep.sh does)"""
    stem, _, ads, target, host = CELLS[cell]
    rows = json.loads((G.DATA / G.INPUT[host, ads][0] / "adsorption_energies.json").read_text())["results"]
    row = next(r for r in rows if r["cif_file"] == stem + ".cif")
    return int(row["n_slab"]), int(row["n_vac"])


def fits(cif, n_slab, n_vac):
    """= the tight-cell check of catgedit/cif_utils (_factorize: slab span < tight height - 0.1 A), else catgedit.edit refuses the input"""
    import numpy as np
    from catgedit.cif_utils import read_cif_with_tags
    a = read_cif_with_tags(cif)
    c = a.cell.array
    nrm = np.cross(c[0], c[1]) / np.linalg.norm(np.cross(c[0], c[1]))
    h = a.positions[a.get_tags() != 2] @ nrm
    return h.max() - h.min() < abs(c[2] @ nrm) * n_slab / (n_slab + n_vac) - 0.1


def manifest_entries(cell, plan):
    ads, target = CELLS[cell][2], CELLS[cell][3]
    ns, nv = nslab_nvac(cell)
    return [dict(ENTRY, cif_path=e["parent"], target_energy=target, source_energy=e["e_parent"], num_edits=e["n"],
                 batch_size=e["n"], seed=e["seed"], output_dir=e["output_dir"], output_name=e["output_name"],
                 n_slab=ns, n_vac=nv, ads_elements=",".join(G.ADS_ELEMENTS[ads]))
            for e in plan if not (REPO / e["output_dir"] / ".edit_done").exists()]


def dedupe(cell, rep, rnd):
    """move children that repeat an archived structure or an earlier child to round<r>_dup/; returns the unique count"""
    seen = {key(x["cif"]) for x in records(cell, rep, rnd - 1)}
    d, n = rdir(cell, rep, rnd), 0
    for c in children(cell, rep, rnd):
        k = key(c)
        if k in seen:
            dst = d.parent / f"round{rnd}_dup" / c.relative_to(d)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(c), str(dst))
            continue
        seen.add(k)
        n += 1
    return n


def edit(rnd, cells):
    assert rnd >= 2, rnd
    for p in range(MAX_PASS):
        entries, active = [], False
        for cell in cells:
            for rep in REPS:
                d = rdir(cell, rep, rnd)
                pf = d / f"_plan_p{p}.json"
                if pf.exists():
                    plan = json.loads(pf.read_text())["plan"]
                else:
                    need = N - len(children(cell, rep, rnd))
                    if need <= 0:
                        continue
                    plan, info = draw(cell, rep, rnd, p, need)
                    d.mkdir(parents=True, exist_ok=True)
                    pf.write_text(json.dumps(dict(cell=cell, rep=rep, round=rnd, pass_=p, need=need, **info, plan=plan), indent=1))
                    print(f"[rbr] {cell} rep {rep} round {rnd} pass {p}: {need} draws -> {len(plan)} parents "
                          f"(max {max(e['n'] for e in plan)} edits), archive {info['n_candidates']} candidates = {info['n_usable']}/{info['n_archive']} usable "
                          f"- {info['n_too_thick']} too thick - {info['n_buried']} buried/split, "
                          f"best |dE| {info['best_abs_dE']:.3f} eV", flush=True)
                active = True
                if not (d / f"_plan_p{p + 1}.json").exists():      # a later pass already replaced what this one failed to make
                    entries += manifest_entries(cell, plan)
        if not active:
            break
        if entries:
            k = min(GEN_PAR, len(entries))
            print(f"[rbr] pass {p}: {len(entries)} manifest entries, {sum(e['num_edits'] for e in entries)} edits, "
                  f"{k} catgedit.edit processes", flush=True)
            procs = []
            for c in range(k):                                      # catgedit.edit writes <manifest>.result.json next to each
                mf = OUT / f"_manifest_r{rnd}_p{p}_{c}.json"
                mf.write_text(json.dumps(entries[c::k], indent=1))
                with open(mf.with_suffix(".log"), "w") as log:
                    procs.append(subprocess.Popen([PY, "-u", "catgedit/edit.py", "--checkpoint", os.environ["CATGEDIT_CKPT"],
                                                   *FLOWEDIT, "--cif_manifest", str(mf)],
                                                  cwd=REPO, stdout=log, stderr=subprocess.STDOUT))
                time.sleep(GEN_STAGGER)                             # model loads one after another (RAM peak at load)
            for pr in procs:
                pr.wait()
        for cell in cells:
            for rep in REPS:
                if rdir(cell, rep, rnd).exists():
                    print(f"[rbr] {cell} rep {rep} round {rnd} after pass {p}: {dedupe(cell, rep, rnd)} unique", flush=True)
    short = [(c, r, len(children(c, r, rnd))) for c in cells for r in REPS if len(children(c, r, rnd)) != N]
    assert not short, f"round {rnd} not at {N} after {MAX_PASS} passes: {short}"


def evaluate(rnd, cells):
    for cell in cells:
        ads = CELLS[cell][2]
        for rep in REPS:
            d = rdir(cell, rep, rnd)
            assert len(children(cell, rep, rnd)) == N, f"{cell} rep {rep}: run edit {rnd} first"
            subprocess.run([PY, "-u", "catgedit/validate.py", str(d), "--num_workers", "1", "--check_ads_site"],
                           cwd=REPO, check=True)
            subprocess.run([PY, "-u", "catgedit/evaluate_edits.py", str(d), "--fmax", "0.05", "--max_steps", "500",
                            "--model", "uma-s-1p1", "--device", "cuda", "--ads_elements", ",".join(G.ADS_ELEMENTS[ads])],
                           cwd=REPO, check=True)


def score(rounds, cells):
    runs = {}
    for cell in cells:
        stem, _, ads, target, host = CELLS[cell]
        h, a, sign = cell.split(":")
        for rep in REPS:
            gs, d1, _ = round1(cell, rep)
            runs[f"{h}_{a}|rbr_rep{rep}_r1|{stem}|{sign}"] = [str(gs), h, target, a, f"{d1.relative_to(gs).as_posix()}/"]
            for rnd in range(2, rounds + 1):
                if results_files(rdir(cell, rep, rnd)):
                    runs[f"{h}_{a}|rbr_rep{rep}_r{rnd}|{stem}|{sign}"] = [str(OUT / stem), h, target, a, f"rep{rep}/round{rnd}/"]
    SG.score(runs, [[0, "."]], REPORT)


def selftest(cells):
    """CPU, no model: round-1 archives parse (100 each), draws sum to the need and are reproducible, parents' relaxed CIFs exist,
    the dedupe key sees round 1 (duplicates within a seed run reported), manifest entries carry the Fig. 2 settings"""
    for cell in cells:
        for rep in REPS:
            xs = records(cell, rep, 1)
            keys = Counter(key(x["cif"]) for x in xs)
            plan, info = draw(cell, rep, 2, 0, N)
            plan2, _ = draw(cell, rep, 2, 0, N)
            assert plan == plan2 and sum(e["n"] for e in plan) == N
            ents = manifest_entries(cell, plan)
            assert all(e["target_energy"] == CELLS[cell][3] and e["num_edits"] == e["batch_size"] for e in ents)
            ns = sorted((e["n"] for e in plan), reverse=True)
            print(f"[selftest] {cell} rep {rep}: round 1 {info['n_candidates']} candidates = {info['n_usable']}/{info['n_archive']} usable "
                  f"- {info['n_too_thick']} too thick - {info['n_buried']} buried/split, "
                  f"{sum(v - 1 for v in keys.values())} repeated assignments; draw -> {len(plan)} parents, edits {ns[:8]}..., "
                  f"best |dE| {info['best_abs_dE']:.3f}; entry 0 = {ents[0]['cif_path'].split('/')[-1]} x{ents[0]['num_edits']} "
                  f"src {ents[0]['source_energy']:.3f}", flush=True)
    print("[selftest] ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["edit", "eval", "score", "selftest"])
    ap.add_argument("round", nargs="?", type=int, default=2)
    ap.add_argument("--cells", nargs="+", default=list(CELLS))
    ap.add_argument("--rounds", type=int, default=3, help="score: last round to include")
    a = ap.parse_args()
    if a.cells == ["all"]:
        a.cells = list(CELLS)
    bad = [c for c in a.cells if c not in CELLS]
    assert not bad, f"unknown cells {bad}; choose from {sorted(CELLS)}"
    OUT.mkdir(parents=True, exist_ok=True)
    {"edit": lambda: edit(a.round, a.cells), "eval": lambda: evaluate(a.round, a.cells),
     "score": lambda: score(a.rounds, a.cells), "selftest": lambda: selftest(a.cells)}[a.cmd]()
