#!/usr/bin/env python
"""Export the Fig. 2 / Fig. 3 scoring reports to the small CSVs in results/fig2 and results/fig3.

Reads the reports written by experiments/score_benchmark.sh (runs/reports/), the CatGEdit+Random manifests and, for the
two E_ads distributions of Fig. 2b,c, the raw structural_validity_results.json files. Run from the repo root:
    python experiments/export_benchmark_tables.py            # then: python results/check_fig2_3.py
  results/fig2/hits_by_batch.csv        task x arm x batch: n structures, n hits (all Fig. 2 arms, GA and CatGEdit-GA rounds)
  results/fig2/first_shell_counts.csv   task x element: first-shell atoms of the CatGEdit hits (Fig. 2e,g pies)
  results/fig2/eads_distributions.csv   E_ads of every usable structure of Ni OH* and NiCu OH* (Fig. 2b,c)
  results/fig3/hits_by_input.csv        adsorbate x input x arm x batch: n structures, n hits (Fig. 3b,c and SI)
"""
import csv
import glob
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, "experiments/editing_benchmark")
import tasks as G   # noqa: E402

REP = "runs/reports"
SEEDS = (777, 778, 779)
FIG3_ADS = {"O": "abs", "OH": "abs", "C": "p0p5", "CH3": "m0p5", "H": "abs", "N": "p0p5", "NNH": "m0p5"}
FIG3_ABS = {"O": 1.67, "OH": 0.51, "H": -0.24}
FIG3_GRP = {"O": 1, "OH": 1, "H": 1, "C": 2, "CH3": 2, "N": 3, "NNH": 3}
DIST_TASKS = (("Ni", "OH", "abs"), ("NiCu", "OH", "abs"))


def load(pattern):
    """conditions and hit structures merged over the reports matching pattern (a key in two files must agree)"""
    conds, structs = {}, []
    files = sorted(glob.glob(os.path.join(REP, pattern)))
    assert files, f"no report {REP}/{pattern}"
    for f in files:
        d = json.load(open(f))
        for k, v in d["conditions"].items():
            assert conds.setdefault(k, v) == v, f"{k}: different counts in two reports"
        structs += d["structures"]
    return conds, structs


def e_of(e_dir):
    """'E_n0p4073' -> -0.4073"""
    return float(e_dir[2:].replace("n", "-").replace("p", "."))


def ok(r):
    """a usable structure: valid, both relaxations converged, E_ads computed (the Fig. 2b,c population)"""
    return bool(r.get("is_valid") and r.get("e_ads") is not None and r.get("converged_adslab") and r.get("converged_slab"))


def write(path, header, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)
    print(f"[export] {len(rows):5d} rows -> {path}")


# ---------------------------------------------------------------- Fig. 2
def catedit_keys(conds, h, a, t):
    """{seed: condition key} of a task's CatGEdit edits at code t0 0.6"""
    run, cfg = G.catedit_run(h, a)
    stem = G.INPUT[h, a][1]
    out = {}
    for k in conds:
        f = k.split("|")
        if f[-1] == "t00.6" and f[2] == cfg and f[3] == stem and abs(e_of(f[4]) - t) < 2e-3:
            for s, sfx in zip(SEEDS, G.SEEDS):
                if f[1] == run + sfx:
                    out[s] = k
    assert sorted(out) == list(SEEDS), (h, a, out)
    return out


def matched_batches(conds, structs, h, a, sign):
    """{seed: (n, n_hit)} of CatGEdit+Random: each structure copies one CatGEdit edit; batch = that edit's seed"""
    stem = G.INPUT[h, a][1]
    man_file = "runs/doped/random_matched" + ("/matched_manifest.json" if h in G.UNARY else "_dop/matched_manifest.json")
    man = json.load(open(man_file))
    seed_of = {os.path.basename(p): int(s.split("#")[0].rsplit("_s", 1)[1])
               for k, m in man.items() if k == f"{stem}|{sign}" or k.startswith(f"{stem}|{sign}|") for p, s in m["source"].items()}
    series = f"{h}_{a}|matched|{stem}|{sign}"
    assert conds[f"{series}|t00.6"]["n_generated"] == len(seed_of), series
    hits = Counter(seed_of[os.path.basename(x["path"])] for x in {x["path"]: x for x in structs if x["series"] == series}.values())
    n = Counter(seed_of.values())
    return {s: (n[s], hits[s]) for s in SEEDS}


def fig2():
    cat, cat_s = load("sun_intpos_benchmark_*.json")
    rnd, _ = load("sun_random_substitution_fig2_reps.json")
    mat, mat_s = load("sun_matched_fig2_*.json")
    rbr, _ = load("sun_catgedit_ga.json")
    ga = {i: load(f"sun_ga{'' if i == 1 else f'_seed{i}'}.json")[0] for i in (1, 2, 3)}
    dn = {s: json.load(open(f"{REP}/sun_from_scratch_benchmark_s{s}.json")) for s in SEEDS}
    rows, shells = [], []
    for h, a, sign, t in G.cells():
        stem, task = G.INPUT[h, a][1], f"{h}|{a}|{sign}"
        put = lambda arm, batch, n, k: rows.append([task, h, a, sign, t, arm, batch, n, k])
        ck = catedit_keys(cat, h, a, t)
        cnt = Counter()                                   # first-shell atoms of the CatGEdit hits, 3 batches pooled
        for s, k in ck.items():
            hits = {x["path"]: x for x in cat_s if f"{x['series']}|t0{x['t0']}" == k}
            assert len(hits) == cat[k]["n_hit"], k
            put("catedit", f"s{s}", cat[k]["n_generated"], cat[k]["n_hit"])
            cnt.update(e for x in hits.values() for e in x["env"][0])
        host = set(re.findall(r"[A-Z][a-z]?", h))
        shells += [[task, h, a, sign, e, n, int(e in host)] for e, n in sorted(cnt.items())]
        for r in (1, 2, 3):
            c = rnd[f"{h}_{a}|random_rep{r}|{stem}|{sign}|t00"]
            put("random", f"rep{r}", c["n_generated"], c["n_hit"])
        for s in SEEDS:
            row, = [v for v in dn[s].values() if v["cell"] == f"{h}:{a}" and abs(v["target"] - t) < 2e-3]
            put("denovo", f"s{s}", row["n_accepted"], row["n_hit"])
        for s, (n, k) in matched_batches(mat, mat_s, h, a, sign).items():
            put("matched", f"s{s}", n, k)
        for rd in (2, 3):
            for i in (1, 2, 3):
                for k in (1, 2, 3):
                    c = ga[i][f"{h}_{a}|ga_rep{k}_r{rd}|{stem}|{sign}|t00"]
                    put(f"ga_r{rd}", f"seed{i}_rep{k}", c["n_generated"], c["n_hit"])
            for k in (1, 2, 3):
                c = rbr[f"{h}_{a}|rbr_rep{k}_r{rd}|{stem}|{sign}|t00"]
                put(f"catedit_ga_r{rd}", f"rep{k}", c["n_generated"], c["n_hit"])
        for k, s in zip((1, 2, 3), SEEDS):        # CatGEdit-GA round 1 = the Fig. 2 CatGEdit batch of seed k
            c = rbr[f"{h}_{a}|rbr_rep{k}_r1|{stem}|{sign}|t00"]
            assert (c["n_generated"], c["n_hit"]) == (cat[ck[s]]["n_generated"], cat[ck[s]]["n_hit"]), (task, k)
    write("results/fig2/hits_by_batch.csv", ["task", "host", "ads", "sign", "target", "arm", "batch", "n", "n_hit"], rows)
    write("results/fig2/first_shell_counts.csv", ["task", "host", "ads", "sign", "element", "n_atoms", "is_host"], shells)
    write("results/fig2/eads_distributions.csv", ["task", "arm", "batch", "e_ads"], distributions(cat))


def distributions(cat):
    """E_ads of every usable structure of the Fig. 2b,c tasks: CatGEdit (t0 0.6 runs), Random (reps), From-scratch (seeds)"""
    rows = []
    for h, a, sign in DIST_TASKS:
        stem, t, task = G.INPUT[h, a][1], G.target(h, a, sign), f"{h}|{a}|{sign}"
        run, cfg = G.catedit_run(h, a)
        e_dir = catedit_keys(cat, h, a, t)[SEEDS[0]].split("|")[4]
        for s, sfx in zip(SEEDS, G.SEEDS):
            gs = f"runs/edited/{run}{sfx}/{cfg}/gs_10p0__t0_0p6"
            seen = {}
            for f in glob.glob(f"{gs}/**/structural_validity_results.json", recursive=True):
                base = os.path.relpath(os.path.dirname(f), gs)
                for r in json.load(open(f)):
                    p = "/" + os.path.normpath(os.path.join(base, r["path"]))
                    if f"/{e_dir}/{stem}/" in p and ok(r):
                        seen[p] = r["e_ads"]
            rows += [[task, "catedit", f"s{s}", round(e, 6)] for _, e in sorted(seen.items())]
        root = f"runs/doped/random_substitution_fig2/{a}/general/{stem}"
        for f in sorted(glob.glob(f"{root}/structural_validity_results.json")):
            for r in json.load(open(f)):
                if ok(r):
                    rows.append([task, "random", r["path"].split("/")[0], round(r["e_ads"], 6)])
        for s in SEEDS:
            for f in sorted(glob.glob(f"runs/generated/from_scratch_benchmark_s{s}/*/gs_10p0__denovo/ads_{a}/E_*/{stem}/"
                                      "structural_validity_results.json")):
                if abs(e_of(f.split("/")[-3]) - t) < 2e-3:
                    rows += [[task, "denovo", f"s{s}", round(r["e_ads"], 6)] for r in json.load(open(f)) if ok(r)]
    return rows


# ---------------------------------------------------------------- Fig. 3
def fig3():
    cat, _ = load("sun_intpos_transfer*.json")
    rnd, _ = load("sun_random_substitution_fig3.json")
    ga, _ = load("sun_ga_transfer.json")
    dn = {s: json.load(open(f"{REP}/sun_from_scratch_transfer_s{s}.json")) for s in SEEDS}
    dn_rows = {s: {v["cell"]: v for v in d.values()} for s, d in dn.items()}
    cat_idx = {}
    for k, c in cat.items():
        f = k.split("|")
        if f[-1] == "t00.6" and f[1] == "transfer":
            ads, seed = f[2].rsplit("_s", 1)
            cat_idx[ads, f[3], round(e_of(f[4]), 4), int(seed)] = c
    rows = []
    for ads, tag in FIG3_ADS.items():
        inputs = json.load(open(f"data/transfer/{ads}/adsorption_energies.json"))["results"]
        assert len(inputs) == 30, ads
        for r in sorted(inputs, key=lambda r: r["cif_file"]):
            stem, e0 = r["cif_file"][:-4], r["e_ads"]
            t = FIG3_ABS[ads] if tag == "abs" else round(e0 + (0.5 if tag == "p0p5" else -0.5), 4)
            put = lambda arm, batch, n, k: rows.append([ads, stem, tag, round(e0, 4), t, arm, batch, n, k])
            for s in SEEDS:
                c, = [c for (a_, st, tt, sd), c in cat_idx.items() if (a_, st, sd) == (ads, stem, s) and abs(tt - t) < 2e-3]
                put("catedit", f"s{s}", c["n_generated"], c["n_hit"])
            for k in (1, 2, 3):
                c = rnd[f"{ads}|general_rep{k}|{stem}|{tag}|t00"]
                put("random", f"rep{k}", c["n_generated"], c["n_hit"])
            for s in SEEDS:
                v = dn_rows[s][f"exp2:{ads}:{stem}" + ("" if tag == "abs" else ":" + tag[0])]
                assert abs(v["target"] - t) < 2e-3, (ads, stem, s)
                put("denovo", f"s{s}", v["n_accepted"], v["n_hit"])
            for rd in (2, 3):
                for k in (1, 2, 3):
                    c = ga.get(f"{ads}|ga_rep{k}_r{rd}|{stem}|{tag}|t00")
                    if c:                                   # GA was run for O*, OH*, C*, CH3* only
                        put(f"ga_r{rd}", f"rep{k}", c["n_generated"], c["n_hit"])
    write("results/fig3/hits_by_input.csv", ["ads", "stem", "sign", "e0", "target", "arm", "batch", "n", "n_hit"], rows)


if __name__ == "__main__":
    fig2()
    fig3()
