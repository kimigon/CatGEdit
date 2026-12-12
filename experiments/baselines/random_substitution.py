#!/usr/bin/env python3
"""Random baseline of Fig. 2 and Fig. 3 (Methods "Baselines"): random substitution of the input's top-1/3 slab atoms.

Rule: site pool = the slab atoms in the top 1/3 of the slab (= CatGEdit's edit mask); n_dope ~ U[1, n_pool]; 1-3 species drawn
from the 48 elements of the CatGEdit training slabs (TRAIN_ELEMENTS) minus the input's host elements; structures distinct within a
batch; the adsorbate stays at its input site; E_ads = UMA uma-s-1p1 (substitution.eval_round).
  fig2  the 12 Fig. 2 inputs (tasks), 3 batches x 100 -> runs/doped/random_substitution_fig2/<ads>/general/<stem>/rep<r>/
  fig3  the 30 OC20 inputs per adsorbate (data/transfer), 3 batches x 50 -> runs/doped/random_substitution_fig3/general/<ads>/<stem>/rep<r>/
    python experiments/baselines/random_substitution.py build fig2|fig3          # CPU
    python experiments/baselines/random_substitution.py eval fig2|fig3 <ads>     # GPU, e.g. sbatch scripts/uma_eval.sh experiments/baselines/random_substitution.py eval fig3 O
    python experiments/baselines/random_substitution.py score fig2|fig3          # CPU -> runs/reports/sun_random_substitution_fig2_reps.json | sun_random_substitution_fig3.json
"""
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RUNS = REPO / "runs"
sys.path[:0] = [str(REPO), str(HERE), str(REPO / "experiments/editing_benchmark")]
import tasks as G                                                            # noqa: E402
from catgedit.substitution import (AdslabCif, candidate_sites_top_frac, classify_atoms,     # noqa: E402
                                   dope_assignments, eval_round, random_assignment)

# elements of the Int+Met training slabs (OC20 classes 0 + 1, 48,897 slabs) of the CatGEdit checkpoint, in Z order
TRAIN_ELEMENTS = tuple("B Na Al Si K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn "
                   "Sb Te Cs Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi".split())
assert len(TRAIN_ELEMENTS) == 48
ADS = {"fig2": ("O", "OH", "C", "CH3"), "fig3": ("H", "CH3", "C", "O", "OH", "N", "NNH")}
N_PER_REP = {"fig2": 100, "fig3": 50}
REPS = (1, 2, 3)
# Fig. 3 targets: O* / OH* / H* absolute, the others the input's E0 +/- 0.5 eV (sign tag as in the CatGEdit run names)
FIG3_INP = REPO / "data/transfer"
FIG3_SIGN = {"O": "abs", "OH": "abs", "H": "abs", "C": "p0p5", "CH3": "m0p5", "N": "p0p5", "NNH": "m0p5"}
FIG3_ABS = {"O": 1.67, "OH": 0.51, "H": -0.24}
REPORT = {"fig2": RUNS / "reports/sun_random_substitution_fig2_reps.json", "fig3": RUNS / "reports/sun_random_substitution_fig3.json"}


def fig3_inputs(ads):
    """{stem: row of data/transfer/<ads>/adsorption_energies.json} (30 OC20 inputs)"""
    rows = json.loads((FIG3_INP / ads / "adsorption_energies.json").read_text())["results"]
    return {Path(r["cif_file"]).stem: r for r in rows}


def fig3_target(ads, e0):
    sign = FIG3_SIGN[ads]
    return FIG3_ABS[ads] if sign == "abs" else round(e0 + (0.5 if sign == "p0p5" else -0.5), 4)


def oc20_host(row):
    """host label of an OC20 input = its slab elements, sorted"""
    return "".join(sorted(set(re.findall(r"[A-Z][a-z]?", row["slab_formula"]))))


def ads_dir(fig, ads):
    root = RUNS / f"doped/random_substitution_{fig}"
    return root / ads / "general" if fig == "fig2" else root / "general" / ads


def inputs(fig, ads):
    """{stem: input CIF path}"""
    if fig == "fig2":
        return {G.inp(h, a)[1]: G.inp(h, a)[2] for h, a, _ in G.CELLS if a == ads}
    return {stem: FIG3_INP / ads / f"{stem}.cif" for stem in fig3_inputs(ads)}


def slab_elements(cif):
    c = AdslabCif(str(cif))
    return {s for s, a in zip(c.symbols(), classify_atoms(c)[0]) if not a}


def site_info(cif):
    """(sorted site pool, input symbols, dopant elements = TRAIN_ELEMENTS minus the input's slab elements)"""
    c = AdslabCif(str(cif))
    is_ads, _ = classify_atoms(c)
    host = slab_elements(cif)
    return candidate_sites_top_frac(c, is_ads), c.symbols(), [e for e in TRAIN_ELEMENTS if e not in host]


# input folders of the paper runs: the Fig. 2 seed strings keep these paths, so the batches stay bit-identical
PAPER_INPUT_DIR = {"data/benchmark/": "exp_paper/inputs/", "data/coke/": "exp_paper/inputs/exp3_3/"}


def rng_key(fig, rep, cif, stem, ads):
    """seed string of one batch (fig2: the input CIF path relative to the repo, in the paper-run layout)"""
    if fig != "fig2":
        return f"exp2|{rep}|{stem}|{ads}"
    rel = Path(cif).relative_to(REPO).as_posix()
    new = next(p for p in PAPER_INPUT_DIR if rel.startswith(p))
    return f"{rep}|{PAPER_INPUT_DIR[new]}{rel[len(new):]}|{ads}"


def build(fig):
    for ads in ADS[fig]:
        for stem, cif in inputs(fig, ads).items():
            pool, _, elements = site_info(cif)
            for rep in REPS:
                out = ads_dir(fig, ads) / stem / f"rep{rep}"
                if out.exists():
                    continue
                rng, seen, specs = random.Random(rng_key(fig, rep, cif, stem, ads)), set(), []
                while len(specs) < N_PER_REP[fig]:
                    a = random_assignment(pool, len(pool), rng, elements, 3)
                    if tuple(sorted(a.items())) not in seen:
                        seen.add(tuple(sorted(a.items())))
                        specs.append(a)
                dope_assignments(str(cif), specs, out, file_tag=f"rep{rep}")
            print(f"[build] {fig} {ads} {stem}: pool {len(pool)}, {len(elements)} dopant elements", flush=True)
    check(fig)


def check(fig):
    """every built CIF: dopants within TRAIN_ELEMENTS, N_PER_REP CIFs in each of the 3 batches"""
    for ads in ADS[fig]:
        n = 0
        for stem, cif in inputs(fig, ads).items():
            host = slab_elements(cif)
            for rep in REPS:
                fs = sorted((ads_dir(fig, ads) / stem / f"rep{rep}").glob("*/*.cif"))
                bad = set().union(*(slab_elements(f) for f in fs)) - host - set(TRAIN_ELEMENTS)
                assert len(fs) == N_PER_REP[fig] and not bad, (fig, ads, stem, rep, len(fs), bad)
                n += len(fs)
        print(f"[check] {fig} {ads}: {n} CIFs, dopants in TRAIN_ELEMENTS", flush=True)


def runs(fig):
    """scoring series: fig2 <h>_<a>|random_rep<r>|<stem>|<sign>, fig3 <ads>|general_rep<r>|<stem>|<sign>"""
    out = {}
    if fig == "fig2":
        for h, a, sign, t in G.cells():
            stem = G.inp(h, a)[1]
            for r in REPS:
                out[f"{h}_{a}|random_rep{r}|{stem}|{sign}"] = [str(ads_dir(fig, a)), h, t, a, f"{stem}/rep{r}/"]
        return out
    for a in ADS[fig]:
        for stem, row in sorted(fig3_inputs(a).items()):
            for r in REPS:
                out[f"{a}|general_rep{r}|{stem}|{FIG3_SIGN[a]}"] = [str(ads_dir(fig, a)), oc20_host(row), fig3_target(a, row["e_ads"]),
                                                                  a, f"{stem}/rep{r}/"]
    return out


def score(fig):
    from catgedit import scoring as SG
    SG.score(runs(fig), [[0, "."]], REPORT[fig])


if __name__ == "__main__":
    cmd, fig, *rest = sys.argv[1:]
    assert fig in ADS, fig
    {"build": lambda: build(fig), "check": lambda: check(fig), "eval": lambda: eval_round(ads_dir(fig, rest[0])),
     "score": lambda: score(fig)}[cmd]()
