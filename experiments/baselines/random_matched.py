#!/usr/bin/env python3
"""CatGEdit+Random control of Fig. 2 (Methods "Baselines"): CatGEdit's composition, random sites.

One structure per CatGEdit edit of a Fig. 2 task (code t0 0.6, seeds 777 / 778 / 779 x 100; edits that left the mask unchanged
are skipped), built on the task's input:
  unary  (Cu, Ni)        the element multiset CatGEdit left in the edit mask, shuffled over the same mask sites
                         -> runs/doped/random_matched/matched/<stem>/<sign>/ (one folder for the 3 seeds)
  binary (NiPt, NiCu)    dopant-only: each new element CatGEdit placed goes, in random order, to a random unused mask site whose
                         input element differs from it; every other site keeps its input element (host order kept)
                         -> runs/doped/random_matched_dop/<stem>/<sign>/rep<1|2|3>/ (rep = CatGEdit seed)
Batch of a structure = the seed of the edit it copies (matched_manifest.json: CIF -> "<run or seed>#<edit index>").
    python experiments/baselines/random_matched.py build     # CPU
    python experiments/baselines/random_matched.py eval      # GPU (UMA), both trees
    python experiments/baselines/random_matched.py score     # CPU -> runs/reports/sun_matched_fig2_unary.json, sun_matched_fig2_binary.json
"""
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RUNS = REPO / "runs"
sys.path[:0] = [str(REPO), str(HERE), str(REPO / "experiments/editing_benchmark")]
import tasks as G                                                                            # noqa: E402
from catgedit.substitution import AdslabCif, candidate_sites_top_frac, classify_atoms, dope_assignments, eval_round   # noqa: E402

OUT = {"unary": RUNS / "doped/random_matched", "binary": RUNS / "doped/random_matched_dop"}
ROOT = {"unary": OUT["unary"] / "matched", "binary": OUT["binary"]}     # scoring run dir of each tree
REPORT = {k: RUNS / f"reports/sun_matched_fig2_{k}.json" for k in OUT}


def e_of(e_dir):
    return float(e_dir[2:].replace("n", "-").replace("p", "."))


def tasks(which):
    """[(host, ads, sign, stem, input CIF, target, [(seed suffix, CatGEdit edit folder)])]"""
    out = []
    for h, a, sign, t in G.cells():
        if (h in G.UNARY) != (which == "unary"):
            continue
        _, stem, cif, _ = G.inp(h, a)
        run, cfg = G.catedit_run(h, a)
        src = []
        for sfx in G.SEEDS:
            d = [p for p in (RUNS / f"edited/{run}{sfx}/{cfg}/gs_10p0__t0_0p6/ads_{a}").glob(f"E_*/{stem}")
                 if abs(e_of(p.parent.name) - t) < 2e-3]
            assert len(d) == 1, (h, a, sign, sfx, d)
            src.append((sfx, d[0]))
        out.append((h, a, sign, stem, cif, t, src))
    return out


def shuffle_mask(mask, sym, edit, rng):
    """unary rule: CatGEdit's mask elements shuffled over the mask sites"""
    els = [edit[i] for i in mask]
    rng.shuffle(els)
    return {i: el for i, el in zip(mask, els) if el != sym[i]}


def place(mask, sym, edit, rng):
    """binary rule: (assignment, dopant list, n not placed) -- dopants = elements CatGEdit changed, placed on random free mask
    sites whose input element differs"""
    dop = [edit[i] for i in mask if edit[i] != sym[i]]
    rng.shuffle(dop)
    free, a, lost = list(mask), {}, 0
    for el in dop:
        ok = [j for j in free if sym[j] != el]
        if not ok:
            lost += 1
            continue
        j = rng.choice(ok)
        a[j] = el
        free.remove(j)
    return a, dop, lost


def build():
    for which in OUT:
        manifest = {}
        for h, a, sign, stem, cif, t, src in tasks(which):
            c = AdslabCif(str(cif))
            sym = c.symbols()
            pool = candidate_sites_top_frac(c, classify_atoms(c)[0])
            rng = random.Random(f"matched|{stem}|{sign}")                 # unary: one stream over the 3 seeds
            specs, origin, n_same = [], [], 0
            for rep, (sfx, d) in enumerate(src, start=1):
                mask = json.loads((d / "edit_mask.json").read_text())["edit_indices"]
                if which == "binary":
                    assert set(mask) <= set(pool), f"{d}: mask outside the pool"
                    rng, specs, origin, n_same = random.Random(f"matched_dop|{stem}|{sign}|{sfx or '_s777'}"), [], [], 0
                else:
                    assert sorted(mask) == pool, f"{d}: mask != pool"
                for k in range(100):
                    g = AdslabCif(str(d / f"{stem}_edited_{k}.cif")).symbols()
                    assert len(g) == len(sym), f"{d} #{k}: atom count changed"
                    spec = shuffle_mask(mask, sym, g, rng) if which == "unary" else place(mask, sym, g, rng)[0]
                    if not spec:                                          # CatGEdit left the mask as the input
                        n_same += 1
                        continue
                    specs.append(spec)
                    origin.append(f"{G.catedit_run(h, a)[0]}{sfx or '_s777'}#{k}" if which == "unary" else f"{sfx or '_s777'}#{k}")
                if which == "binary":
                    paths = dope_assignments(str(cif), specs, OUT[which] / stem / sign / f"rep{rep}", target_energy=t,
                                             file_tag=f"md{rep}")
                    manifest[f"{stem}|{sign}|rep{rep}"] = dict(target=t, n=len(specs), n_unchanged_skipped=n_same,
                                                               source={str(p.relative_to(REPO)): o for p, o in zip(paths, origin)})
            if which == "unary":
                e = e_of(src[0][1].parent.name)
                paths = dope_assignments(str(cif), specs, ROOT[which] / stem / sign, target_energy=e, file_tag=f"m{sign}")
                manifest[f"{stem}|{sign}"] = dict(target=e, n=len(specs), n_unchanged_skipped=n_same,
                                                  source={str(p.relative_to(REPO)): o for p, o in zip(paths, origin)})
            print(f"[build] {which} {h} {a} {sign}: " + ", ".join(f"{k.split('|', 2)[-1]} {v['n']}" for k, v in manifest.items()
                                                                   if k.startswith(f"{stem}|{sign}")), flush=True)
        OUT[which].mkdir(parents=True, exist_ok=True)
        (OUT[which] / "matched_manifest.json").write_text(json.dumps(manifest, indent=1))


def score():
    from catgedit import scoring as SG
    for which in OUT:
        runs = {f"{h}_{a}|matched|{stem}|{sign}": [str(ROOT[which]), h, t, a, f"{stem}/{sign}/"]
                for h, a, sign, stem, _, t, _ in tasks(which)}
        SG.score(runs, [[0.6, "."]], REPORT[which])


if __name__ == "__main__":
    {"build": build, "eval": lambda: [eval_round(ROOT[w]) for w in OUT], "score": score}[sys.argv[1]]()
