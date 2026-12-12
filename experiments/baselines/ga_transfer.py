#!/usr/bin/env python3
"""Closed-loop GA baseline of Fig. 3 (Methods "Baselines"): ga.py (same operators and evaluation) on the Fig. 3 inputs.

  tasks     the 30 OC20 inputs of O*, OH*, C*, CH3*, each with its Fig. 3 target (random_substitution.FIG3_SIGN)
  lineage   k = 1, 2, 3: round 1 = the Fig. 3 Random batch k (random_substitution fig3, 50 per input); round r > 1 = 50 NEW assignments
            per input bred from every structure of the lineage evaluated in rounds < r
    python experiments/baselines/ga_transfer.py propose <ads> <round>   # CPU (skips existing rounds)
    python experiments/baselines/ga_transfer.py eval <ads>              # GPU: UMA over runs/doped/ga_transfer/<ads> (skips computed E_ads)
    python experiments/baselines/ga_transfer.py score [ads ...]         # CPU -> runs/reports/sun_ga_transfer.json (keys <ads>|ga_rep<k>_r<r>|<stem>|<sign>|t00)
    python experiments/baselines/ga_transfer.py selftest [ads ...]      # CPU: round-1 parse vs the Random report, breeding, CIF writing
    cluster: sbatch -J f3ga_<ads> experiments/baselines/submit_ga_transfer.sh <ads>
Output: runs/doped/ga_transfer/<ads>/<stem>/rep<k>/round<r>/<composition>/*.cif + round_manifest.json
"""
import json
import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ga as G2                                                                        # noqa: E402
from catgedit.substitution import dope_assignments, eval_round                                        # noqa: E402
from random_substitution import FIG3_INP, FIG3_SIGN, ads_dir, fig3_inputs, fig3_target, oc20_host, site_info   # noqa: E402

REPO, RUNS = G2.REPO, G2.RUNS
OUT = RUNS / "doped/ga_transfer"
REPORT = RUNS / "reports/sun_ga_transfer.json"
RANDOM_REPORT = RUNS / "reports/sun_random_substitution_fig3.json"
ADS = ("O", "OH", "CH3", "C")
REPS, N, TOL = (1, 2, 3), 50, G2.TOL


def cells(ads):
    """{stem: (input CIF relative to the repo, target, host)}"""
    return {stem: (str((FIG3_INP / ads / f"{stem}.cif").relative_to(REPO)), fig3_target(ads, r["e_ads"]), oc20_host(r))
            for stem, r in sorted(fig3_inputs(ads).items())}


def records(ads, stem, rep, upto, cif):
    pool, sym, _ = site_info(REPO / cif)
    roots = [(ads_dir("fig3", ads) / stem, f"rep{rep}/", 1)] + [(OUT / ads / stem, f"rep{rep}/round{r}/", r) for r in range(2, upto + 1)]
    return G2.archive(roots, pool, sym, N, f"{ads} {stem} rep {rep}")


def fitness(xs, target):
    """ga.fitness; an archive with < 3 usable parents (the tournament size) ranks the unusable ones last instead of stopping
    the adsorbate (recorded as n_parents_fallback)"""
    fit = G2.fitness(xs, target)
    if sum(f is not None for f in fit) >= G2.TOUR:
        return fit, False
    return [f if f is not None else -99.0 for f in fit], True


def propose(ads, rnd):
    assert rnd >= 2, rnd
    for stem, (cif, target, host) in cells(ads).items():
        pool, sym, elements = site_info(REPO / cif)
        for rep in REPS:
            d = OUT / ads / stem / f"rep{rep}" / f"round{rnd}"
            if (d / "round_manifest.json").exists():
                continue
            assert not d.exists(), f"{d} exists without a manifest (crashed?) -- remove it by hand"
            xs = records(ads, stem, rep, rnd - 1, cif)
            fit, fallback = fitness(xs, target)
            specs, meta, stats = G2.breed(xs, fit, pool, elements, random.Random(f"ga3|{ads}|{stem}|{rep}|{rnd}"), n=N)
            best = sorted((f for f in fit if f is not None), reverse=True)[:5]
            G2.write_round(d, cif, specs, meta, rnd, dict(ads=ads, stem=stem, rep=rep, round=rnd, target=target, n_archive=len(xs),
                                                          n_parents_fallback=fallback, stats=stats, best_fitness=best))
            print(f"[ga3] {ads} {stem} rep {rep} round {rnd}: {N} children from {len(xs)} (best |dE| {-best[0]:.3f} eV)"
                  f"{' FALLBACK' if fallback else ''}, rejects {stats['rejects']}", flush=True)


def score(ads_list):
    from catgedit import scoring as SG
    runs = {}
    for ads in ads_list:
        for stem, (cif, target, host) in cells(ads).items():
            for rep in REPS:
                for rnd in (2, 3):
                    if (OUT / ads / stem / f"rep{rep}" / f"round{rnd}" / "round_manifest.json").exists():
                        runs[f"{ads}|ga_rep{rep}_r{rnd}|{stem}|{FIG3_SIGN[ads]}"] = [str(OUT / ads), host, target, ads,
                                                                                    f"{stem}/rep{rep}/round{rnd}/"]
    SG.score(runs, [[0, "."]], REPORT)


def selftest(ads_list):
    """CPU: every input x lineage -- round-1 parse = the Random report's raw hits, N unique valid children, deterministic breeding,
    CIF round trip (5 children of the last input)"""
    rnd1 = json.loads(RANDOM_REPORT.read_text())["conditions"]
    for ads in ads_list:
        cs, n_fb = cells(ads), 0
        assert len(cs) == 30, (ads, len(cs))
        for stem, (cif, target, host) in cs.items():
            pool, sym, elements = site_info(REPO / cif)
            for rep in REPS:
                xs = records(ads, stem, rep, 1, cif)
                assert all(set(x["assign"].values()) <= set(elements) for x in xs), f"{ads} {stem}: Random element outside the GA pool"
                raw = sum(1 for x in xs if x["ok"] and abs(x["e_ads"] - target) <= TOL)
                assert raw == rnd1[f"{ads}|general_rep{rep}|{stem}|{FIG3_SIGN[ads]}|t00"]["n_hit_raw"], f"{ads} {stem} rep {rep}: {raw}"
                fit, fb = fitness(xs, target)
                n_fb += fb
                rng = lambda: random.Random(f"selftest3|{ads}|{stem}|{rep}")
                specs, _, _ = G2.breed(xs, fit, pool, elements, rng(), n=N)
                keys = {G2.key(s) for s in specs}
                assert len(keys) == N and not keys & {G2.key(x["assign"]) for x in xs}
                assert all(set(s) <= set(pool) and 1 <= len(set(s.values())) <= G2.MAX_SPECIES and set(s.values()) <= set(elements)
                           for s in specs)
                assert G2.breed(xs, fit, pool, elements, rng(), n=N)[0] == specs, "not deterministic"
        with tempfile.TemporaryDirectory() as t:
            paths = dope_assignments(str(REPO / cif), specs[:5], Path(t), file_tag="r2")
            assert all(G2.assignment_of(p, pool, sym) == s for p, s in zip(paths, specs[:5]))
        print(f"[ga3 selftest] {ads}: 30 inputs x 3 lineages ok, parent fallback {n_fb}", flush=True)
    print("[ga3 selftest] ok")


if __name__ == "__main__":
    cmd, args = (sys.argv[1:2] or [""])[0], sys.argv[2:]
    if cmd == "propose" and len(args) == 2 and args[0] in ADS:
        propose(args[0], int(args[1]))
    elif cmd == "eval" and len(args) == 1 and args[0] in ADS:
        eval_round(OUT / args[0])
    elif cmd in ("score", "selftest") and set(args) <= set(ADS):
        {"score": score, "selftest": selftest}[cmd](list(args or ADS))
    else:
        sys.exit(__doc__)
