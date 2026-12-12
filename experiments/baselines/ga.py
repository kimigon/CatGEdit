#!/usr/bin/env python3
"""Closed-loop GA baseline of Fig. 2 (Methods "Baselines"): the Random arm's move set, candidates chosen by a genetic algorithm.

Same site pool, dopant elements (TRAIN_ELEMENTS minus host), <= 3 species and evaluation as random_substitution.py fig2; 12 Fig. 2 tasks.
  lineage   k = 1, 2, 3: round 1 = the Random batch k (100, already evaluated), so GA round 1 IS the Random bar
  round r>1 100 NEW assignments bred from every structure of the lineage evaluated in rounds < r (elitist archive):
            tournament (3) on fitness -|E_ads - target| (valid + both relaxations converged), uniform site-wise crossover (p 0.5),
            1+ mutations (element / add / remove / move), repair to <= 3 species and >= 1 dopant; duplicates of anything evaluated
            or already in the round are rejected (the mutation count rises while the round keeps producing duplicates)
  GA seed   GA_SEED unset = the first GA (runs/doped/ga, runs/reports/sun_ga.json); 2 / 3 = the repeats (runs/doped/ga_seed<s>,
            runs/reports/sun_ga_seed<s>.json): same round 1, breeding rng key + "|seed<s>"
    python experiments/baselines/ga.py propose <round>   # CPU: round r >= 2 for every task x lineage (skips existing rounds)
    python experiments/baselines/ga.py eval              # GPU: UMA over the tree (skips computed E_ads)
    python experiments/baselines/ga.py score [rounds]    # CPU -> runs/reports/sun_ga[_seed<s>].json (keys <h>_<a>|ga_rep<k>_r<r>|<stem>|<sign>|t00)
    python experiments/baselines/ga.py selftest          # CPU: round-1 parse vs the Random report, breeding constraints, CIF writing
Output: runs/doped/ga[_seed<s>]/<stem>/rep<k>/round<r>/<composition>/<stem>_<composition>_r<r>_s<j>.cif + round_manifest.json
"""
import json
import os
import random
import re
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RUNS = REPO / "runs"
sys.path[:0] = [str(REPO), str(HERE), str(REPO / "experiments/editing_benchmark")]
from catgedit.substitution import AdslabCif, dope_assignments, eval_round  # noqa: E402
import tasks as G  # noqa: E402
from random_substitution import TRAIN_ELEMENTS, ads_dir, site_info  # noqa: E402

GA_SEED = os.environ.get("GA_SEED", "")
_SFX = f"_seed{GA_SEED}" if GA_SEED else ""
OUT = RUNS / f"doped/ga{_SFX}"
REPORT = RUNS / f"reports/sun_ga{_SFX}.json"
RANDOM_REPORT = RUNS / "reports/sun_random_substitution_fig2_reps.json"
# task "h:a:sign": (stem, input CIF relative to the repo, adsorbate, target, host)
CELLS = {f"{h}:{a}:{s}": (G.inp(h, a)[1], str(G.inp(h, a)[2].relative_to(REPO)), a, t, h) for h, a, s, t in G.cells()}
REPS = (1, 2, 3)
N, TOL, TOUR, P_CROSS, MAX_SPECIES = 100, 0.3, 3, 0.5, 3


def assignment_of(cif, pool, sym):
    """{site: element} of a doped CIF (same atom order as the input, only pool sites may differ)"""
    s = AdslabCif(str(cif)).symbols()
    assert len(s) == len(sym), cif
    diff = {i: e for i, (e, e0) in enumerate(zip(s, sym)) if e != e0}
    assert set(diff) <= set(pool), f"{cif}: substitution outside the pool"
    return diff


def archive(roots, pool, sym, n, label):
    """evaluated structures of one lineage: roots = [(results folder, record path prefix, round)] -> [dict(round, assign, e_ads, ok, rec)]"""
    out = []
    for root, pre, rnd in roots:
        f = root / "structural_validity_results.json"
        rows = [r for r in json.loads(f.read_text()) if r["path"].startswith(pre)] if f.exists() else []
        assert len(rows) == n, f"{label} round {rnd}: {len(rows)} results (expected {n}) in {f}"
        for r in rows:
            assert r.get("e_ads") is not None or r.get("energy_error") is not None or not r.get("is_valid"), \
                f"{label} round {rnd}: {r['path']} not evaluated yet"
            ok = bool(r.get("is_valid") and r.get("converged_adslab") and r.get("converged_slab") and r.get("e_ads") is not None)
            out.append(dict(round=rnd, assign=assignment_of(root / r["path"], pool, sym), e_ads=r.get("e_ads"), ok=ok, rec=r))
    return out


def records(rep, cell, upto):
    stem, cif, ads, *_ = CELLS[cell]
    pool, sym, _ = site_info(REPO / cif)
    roots = [(ads_dir("fig2", ads) / stem, f"rep{rep}/", 1)] + [(OUT / stem, f"rep{rep}/round{r}/", r) for r in range(2, upto + 1)]
    return archive(roots, pool, sym, N, f"{cell} rep {rep}")


def fitness(xs, target):
    return [-abs(x["e_ads"] - target) if x["ok"] else None for x in xs]


def key(a):
    return tuple(sorted(a.items()))


def repair(a, pool, elements, rng):
    sp = sorted(set(a.values()))
    while len(sp) > MAX_SPECIES:                         # fold the rarest species into a kept one
        cnt = {e: list(a.values()).count(e) for e in sp}
        drop = min(sp, key=lambda e: (cnt[e], e))
        keep = rng.choice([e for e in sp if e != drop])
        a = {i: (keep if e == drop else e) for i, e in a.items()}
        sp = sorted(set(a.values()))
    if not a:
        a = {rng.choice(pool): rng.choice(elements)}
    return a


def mutate(a, pool, elements, rng, n_ops):
    a = dict(a)
    for _ in range(n_ops):
        free = [i for i in pool if i not in a]
        ops = ["elem", "add", "move"] + (["remove"] if len(a) > 1 else [])
        op = rng.choice([o for o in ops if (o not in ("add", "move") or free) and (o == "add" or a)])
        if op == "elem":
            a[rng.choice(sorted(a))] = rng.choice(elements)
        elif op == "add":
            sp = sorted(set(a.values()))
            a[rng.choice(free)] = rng.choice(sp) if sp and rng.random() < 0.5 else rng.choice(elements)
        elif op == "remove":
            del a[rng.choice(sorted(a))]
        else:                                            # move a dopant to a host site
            i = rng.choice(sorted(a))
            a[rng.choice(free)] = a.pop(i)
    return a


def breed(xs, fit, pool, elements, rng, n=N):
    """n new, unique, valid assignments from the evaluated archive xs"""
    cand = [i for i, f in enumerate(fit) if f is not None]
    assert len(cand) >= TOUR, "too few evaluated parents"
    pick = lambda: max(rng.sample(cand, TOUR), key=lambda i: fit[i])
    seen = {key(x["assign"]) for x in xs}
    out, meta, n_ops, rejects = [], [], 1, 0
    while len(out) < n:
        p1 = pick()
        a, parents = dict(xs[p1]["assign"]), [p1]
        if rng.random() < P_CROSS:
            p2 = pick()
            b = xs[p2]["assign"]
            a = {i: (a.get(i) if rng.random() < 0.5 else b.get(i)) for i in pool}
            a = {i: e for i, e in a.items() if e is not None}
            parents.append(p2)
        a = repair(mutate(a, pool, elements, rng, n_ops + (rng.random() < 0.3)), pool, elements, rng)
        k = key(a)
        if k in seen:
            rejects += 1
            if rejects % 200 == 0:
                n_ops += 1                               # the archive keeps reproducing itself: mutate harder
            continue
        seen.add(k)
        out.append(a)
        meta.append(dict(parents=[f"r{xs[p]['round']}:{xs[p]['rec']['path']}" for p in parents], n_ops=n_ops))
    return out, meta, dict(rejects=rejects, final_n_ops=n_ops)


def write_round(d, cif, specs, meta, rnd, info):
    """the round's CIFs + round_manifest.json (children: file, assignment, parents)"""
    paths = dope_assignments(str(REPO / cif), specs, d, file_tag=f"r{rnd}")
    man = dict(info, children=[dict(file=p.name, assign={str(k): v for k, v in s.items()}, **m) for p, s, m in zip(paths, specs, meta)])
    (d / "round_manifest.json").write_text(json.dumps(man, indent=1))


def propose(rnd):
    assert rnd >= 2, rnd
    for cell, (stem, cif, ads, target, host) in CELLS.items():
        pool, sym, elements = site_info(REPO / cif)
        for rep in REPS:
            d = OUT / stem / f"rep{rep}" / f"round{rnd}"
            if (d / "round_manifest.json").exists():
                continue
            assert not d.exists(), f"{d} exists without a manifest (crashed?) -- remove it by hand"
            xs = records(rep, cell, rnd - 1)
            fit = fitness(xs, target)
            specs, meta, stats = breed(xs, fit, pool, elements, random.Random(f"ga|{cell}|{rep}|{rnd}" + (f"|seed{GA_SEED}" if GA_SEED else "")))
            best = sorted((f for f in fit if f is not None), reverse=True)[:5]
            write_round(d, cif, specs, meta, rnd, dict(cell=cell, rep=rep, round=rnd, target=target, n_archive=len(xs), stats=stats,
                                                       best_fitness=best))
            print(f"[ga] {cell} rep {rep} round {rnd}: {N} children from {len(xs)} evaluated (best |dE| {-best[0]:.3f} eV), "
                  f"rejects {stats['rejects']}", flush=True)


def score(n_rounds=3):
    from catgedit import scoring as SG
    runs = {}
    for cell, (stem, cif, ads, target, host) in CELLS.items():
        h, a, sign = cell.split(":")
        for rep in REPS:
            for rnd in range(2, int(n_rounds) + 1):
                if (OUT / stem / f"rep{rep}" / f"round{rnd}" / "round_manifest.json").exists():
                    runs[f"{h}_{a}|ga_rep{rep}_r{rnd}|{stem}|{sign}"] = [str(OUT), h, target, a, f"{stem}/rep{rep}/round{rnd}/"]
    SG.score(runs, [[0, "."]], REPORT)


def selftest():
    """CPU: round-1 archives (Random batches) parse to the Random report's raw hits; breeding gives N unique valid children,
    deterministically; CIF round trip"""
    rnd1 = json.loads(RANDOM_REPORT.read_text())["conditions"]
    for cell, (stem, cif, ads, target, host) in CELLS.items():
        h, a, sign = cell.split(":")
        pool, sym, elements = site_info(REPO / cif)
        hs = set(re.findall(r"[A-Z][a-z]?", host))
        assert set(sym) - set(G.ADS_ELEMENTS[ads]) == hs and len(elements) == len(set(TRAIN_ELEMENTS) - hs), (cell, set(sym), len(elements))
        for rep in REPS:
            xs = records(rep, cell, 1)
            assert all(set(x["assign"].values()) <= set(elements) for x in xs), "Random uses an element outside the GA pool"
            raw = sum(1 for x in xs if x["ok"] and abs(x["e_ads"] - target) <= TOL)
            assert raw == rnd1[f"{h}_{a}|random_rep{rep}|{stem}|{sign}|t00"]["n_hit_raw"], f"{cell} rep {rep}: raw hits {raw}"
            fit = fitness(xs, target)
            specs, _, _ = breed(xs, fit, pool, elements, random.Random(f"selftest|{cell}|{rep}"))
            keys = {key(s) for s in specs}
            assert len(keys) == N and not keys & {key(x["assign"]) for x in xs}, "children not unique / duplicate the archive"
            assert all(set(s) <= set(pool) and 1 <= len(set(s.values())) <= MAX_SPECIES and set(s.values()) <= set(elements)
                       for s in specs), "constraint broken"
            assert breed(xs, fit, pool, elements, random.Random(f"selftest|{cell}|{rep}"))[0] == specs, "not deterministic"
        with tempfile.TemporaryDirectory() as t:
            paths = dope_assignments(str(REPO / cif), specs[:5], Path(t), file_tag="r2")
            assert all(assignment_of(p, pool, sym) == s for p, s in zip(paths, specs[:5]))
        print(f"[ga selftest] {cell:14s} pool {len(pool):2d}, elements {len(elements)}: ok", flush=True)
    print("[ga selftest] ok")


if __name__ == "__main__":
    cmd, args = (sys.argv[1:2] or [""])[0], sys.argv[2:]
    if cmd == "propose" and len(args) == 1:
        propose(int(args[0]))
    elif cmd == "eval" and not args:
        eval_round(OUT)
    elif cmd == "score" and len(args) <= 1:
        score(*args)
    elif cmd == "selftest":
        selftest()
    else:
        sys.exit(__doc__)
