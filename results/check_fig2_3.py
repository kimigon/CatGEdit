#!/usr/bin/env python
"""Recompute every Fig. 2 / Fig. 3 number of the paper from the CSVs in results/fig2 and results/fig3 alone.

Rates: hit % = 100 n_hit / n per batch. Fig. 2: mean (+- sample s.d.) over the 3 batches of a task, then the mean over the
6 unary / 6 binary tasks. GA round r: per GA seed the mean of its 3 lineages, then the mean over the 3 seeds (GA round 1 =
the Random batches). Fig. 3: per batch the mean over the 30 inputs, then mean +- s.d. over the 3 batches.
Each quoted number is checked against the value printed in the paper / figure (1 decimal); exit status 1 on a mismatch.
    python results/check_fig2_3.py         # -> results/fig23_numbers.json
"""
import csv
import json
import statistics as st
import sys
from collections import Counter, defaultdict

UNARY = ("Cu", "Ni")
ARMS = ("catedit", "random", "denovo")
# value shown in the paper text or figure, 1 decimal (Fig. 3 text quotes integers; figure values are these)
PAPER = {
    "fig2.unary.catedit": 33.8, "fig2.unary.random": 17.8, "fig2.unary.denovo": 20.8,
    "fig2.binary.catedit": 39.7, "fig2.binary.random": 25.1, "fig2.binary.denovo": 23.1,
    "fig2.unary.ga_r1": 17.8, "fig2.unary.ga_r3": 35.8, "fig2.binary.ga_r1": 25.1, "fig2.binary.ga_r3": 43.7,
    "fig2.unary.matched": 35.6, "fig2.binary.matched": 43.4,
    "fig2.unary.catedit_ga_r3": 46.9, "fig2.binary.catedit_ga_r3": 50.7,
    "fig2.NiCu|OH|abs.catedit": 63.0, "fig2.NiCu|OH|abs.random": 26.7, "fig2.NiCu|OH|abs.denovo": 14.0,
    "fig2e.Ni|O|abs.Ge": 15.7,
    "fig3.O.catedit": 19.4, "fig3.O.random": 9.6, "fig3.O.denovo": 14.0,
    "fig3.OH.catedit": 21.0, "fig3.OH.random": 13.5, "fig3.OH.denovo": 19.0,
    "fig3.C.catedit": 18.2, "fig3.C.random": 14.0, "fig3.C.denovo": 12.3,
    "fig3.CH3.catedit": 26.9, "fig3.CH3.random": 19.5, "fig3.CH3.denovo": 29.1,
    "fig3.H.catedit": 31.5, "fig3.H.random": 32.1, "fig3.H.denovo": 31.3,
    "fig3.N.catedit": 24.6, "fig3.N.random": 16.2, "fig3.N.denovo": 19.0,
    "fig3.NNH.catedit": 20.3, "fig3.NNH.random": 14.1, "fig3.NNH.denovo": 17.9,
    "fig3.O.ga_r3": 20.0, "fig3.OH.ga_r3": 27.8, "fig3.C.ga_r3": 25.1, "fig3.CH3.ga_r3": 31.6,
}
PIE_TASKS = ("Ni|O|abs", "Cu|O|abs", "Ni|CH3|m0p5", "NiPt|O|abs", "NiCu|O|abs", "NiPt|CH3|m0p5")
PIE_MIN = 0.05                     # substituents below 5 % of the first-shell atoms are pooled as Others


def rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def fig2(out):
    rate = defaultdict(dict)                                   # (task, arm) -> {batch: %}
    tasks = []
    for r in rows("results/fig2/hits_by_batch.csv"):
        rate[r["task"], r["arm"]][r["batch"]] = 100 * int(r["n_hit"]) / int(r["n"])
        tasks += [r["task"]] if r["task"] not in tasks else []

    def batches(task, arm):
        """3 per-batch values; GA rounds: per GA seed the mean of its 3 lineages; round 1 = Random"""
        if arm == "ga_r1":
            arm = "random"
        v = rate[task, arm]
        if arm.startswith("ga_r"):
            return [st.mean(v[f"seed{i}_rep{k}"] for k in (1, 2, 3)) for i in (1, 2, 3)]
        return [v[b] for b in sorted(v)]

    print(f"{'Fig. 2 task':16s} " + " ".join(f"{a:>13s}" for a in ARMS + ("matched", "ga_r3", "catedit_ga_r3")))
    for t in tasks:
        print(f"{t:16s} " + " ".join(f"{st.mean(batches(t, a)):6.1f} ± {st.stdev(batches(t, a)):4.1f}"
                                      for a in ARMS + ("matched", "ga_r3", "catedit_ga_r3")))
        for a in ARMS:
            out[f"fig2.{t}.{a}"] = st.mean(batches(t, a))
    for grp in ("unary", "binary"):
        sel = [t for t in tasks if (t.split("|")[0] in UNARY) == (grp == "unary")]
        assert len(sel) == 6, sel
        for a in ARMS + ("matched", "ga_r1", "ga_r2", "ga_r3", "catedit_ga_r2", "catedit_ga_r3"):
            out[f"fig2.{grp}.{a}"] = st.mean(st.mean(batches(t, a)) for t in sel)
    best = {t: max(ARMS, key=lambda a: st.mean(batches(t, a))) for t in tasks}
    out["fig2.tasks_where_catedit_not_best"] = ",".join(t for t, a in best.items() if a != "catedit")

    # Fig. 2b,c: medians of the usable structures
    e = defaultdict(list)
    for r in rows("results/fig2/eads_distributions.csv"):
        e[r["task"], r["arm"]].append(float(r["e_ads"]))
    for (task, arm), v in sorted(e.items()):
        out[f"fig2bc.{task}.{arm}.median"] = st.median(v)
        out[f"fig2bc.{task}.{arm}.n_usable"] = len(v)
    for task in {t for t, _ in e}:
        tgt = 0.51                                            # OH* target
        closest = min(ARMS, key=lambda a: abs(out[f"fig2bc.{task}.{a}.median"] - tgt))
        out[f"fig2bc.{task}.closest_median"] = closest

    # Fig. 2e,g: first shell of the CatGEdit hits, host elements as one slice
    cnt, host = defaultdict(Counter), defaultdict(int)
    for r in rows("results/fig2/first_shell_counts.csv"):
        if r["is_host"] == "1":
            host[r["task"]] += int(r["n_atoms"])
        else:
            cnt[r["task"]][r["element"]] += int(r["n_atoms"])
    for task in PIE_TASKS:
        tot = host[task] + sum(cnt[task].values())
        subs = {el: n / tot for el, n in cnt[task].items() if n / tot >= PIE_MIN}
        pie = {"Host": host[task] / tot, **dict(sorted(subs.items(), key=lambda kv: -kv[1])),
               "Others": sum(cnt[task].values()) / tot - sum(subs.values())}
        print(f"pie {task:14s} " + ", ".join(f"{k} {100 * v:.1f}" for k, v in pie.items()))
        for el, f in pie.items():
            out[f"fig2e.{task}.{el}"] = 100 * f


def fig3(out):
    by = defaultdict(lambda: defaultdict(list))               # (ads, arm) -> batch -> [per-input %]
    for r in rows("results/fig3/hits_by_input.csv"):
        by[r["ads"], r["arm"]][r["batch"]].append(100 * int(r["n_hit"]) / int(r["n"]))
    print(f"\n{'Fig. 3':6s} " + " ".join(f"{a:>13s}" for a in ARMS + ("ga_r2", "ga_r3")))
    for ads in ("O", "OH", "C", "CH3", "H", "N", "NNH"):
        line = []
        for arm in ARMS + ("ga_r2", "ga_r3"):
            b = by.get((ads, arm))
            if not b:
                line.append(f"{'-':>13s}")
                continue
            assert all(len(v) == 30 for v in b.values()) and len(b) == 3, (ads, arm)
            means = [st.mean(v) for _, v in sorted(b.items())]
            out[f"fig3.{ads}.{arm}"] = st.mean(means)
            out[f"fig3.{ads}.{arm}.sd"] = st.stdev(means)
            line.append(f"{st.mean(means):6.1f} ± {st.stdev(means):4.1f}")
        print(f"{ads:6s} " + " ".join(line))


def main():
    out = {}
    fig2(out)
    fig3(out)
    print(f"\n{'number':34s} {'paper':>6s} {'recomputed':>11s}")
    bad = 0
    for k, v in PAPER.items():
        ok = round(out[k], 1) == v
        bad += not ok
        print(f"{k:34s} {v:6.1f} {out[k]:11.3f} {'ok' if ok else 'MISMATCH'}")
    for k in ("fig2.tasks_where_catedit_not_best", "fig2bc.Ni|OH|abs.closest_median", "fig2bc.NiCu|OH|abs.closest_median"):
        print(f"{k:34s} {out[k]}")
    want = {"fig2.tasks_where_catedit_not_best": "Ni|CH3|m0p5", "fig2bc.Ni|OH|abs.closest_median": "catedit",
            "fig2bc.NiCu|OH|abs.closest_median": "catedit"}
    bad += sum(out[k] != v for k, v in want.items())
    json.dump(out, open("results/fig23_numbers.json", "w"), indent=1, sort_keys=True)
    print(f"[aggregate] {len(PAPER) + len(want) - bad}/{len(PAPER) + len(want)} checks ok -> results/fig23_numbers.json")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
