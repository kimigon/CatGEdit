#!/usr/bin/env python3
"""The 12 Fig. 2 tasks (input adslab x adsorbate x target) and the CatGEdit runs behind them.

Imported by the Fig. 2 baselines (experiments/baselines: random_substitution, from_scratch, ga, random_matched, catgedit_ga)
and by experiments/export_benchmark_tables.py; it has no command line.
  hosts    Cu(111), Ni(111) (unary), NiPt(111), NiCu(111) (binary)
  targets  O* 1.67 eV, OH* 0.51 eV (absolute); C* E0 + 0.5 eV, CH3* E0 - 0.5 eV (E0 = the input's UMA E_ads)
  CatGEdit code t0 0.6 (= paper t0 0.4), seeds 777 / 778 / 779 x 100 edits:
           runs/edited/<run><seed suffix>/<config>/gs_10p0__t0_0p6/ads_<A>/E_<target>/<stem>/
"""
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data"
HERE = Path(__file__).resolve().parent

RUN = "benchmark_grid"                           # CatGEdit run of the 10 grid tasks
SEEDS = ("", "_s778", "_s779")                   # run-name suffix of seeds 777 / 778 / 779
CELLS = [("Cu", "O", "abs"), ("Ni", "O", "abs"), ("Cu", "OH", "abs"), ("Ni", "OH", "abs"), ("Ni", "CH3", "m0p5"),
         ("Ni", "C", "p0p5"), ("NiPt", "O", "abs"), ("NiCu", "O", "abs"), ("NiPt", "OH", "abs"), ("NiCu", "OH", "abs"),
         ("NiPt", "CH3", "m0p5"), ("NiPt", "C", "p0p5")]
UNARY = ("Cu", "Ni")
TARGETS = {"O": 1.67, "OH": 0.51, "C": 0.5, "CH3": 0.5}     # absolute target, or the shift from E0 for C* / CH3*
REL = {"C", "CH3"}
ADS_ELEMENTS = {"O": ["O"], "OH": ["O", "H"], "CH3": ["C", "H"], "H": ["H"], "C": ["C"]}
# (host, ads) -> (input group under data/, CIF stem)
INPUT = {("Cu", "O"): ("benchmark/mono/cu111_O", "Cu111_O_fcc"), ("Ni", "O"): ("benchmark/mono/ni111_O", "Ni111_O_fcc"),
         ("Cu", "OH"): ("benchmark/mono/cu111_OH", "Cu111_OH_fcc"), ("Ni", "OH"): ("benchmark/mono/ni111_OH", "Ni111_OH_fcc"),
         ("Ni", "CH3"): ("benchmark/mono/ni111_CH3", "Ni111_CH3_fcc"), ("Ni", "C"): ("coke/C", "Ni111_C_hcp"),
         ("NiPt", "O"): ("benchmark/bimetal/nipt111_O", "NiPt111_O_fccNi2Pt"), ("NiCu", "O"): ("benchmark/bimetal/nicu111_O", "NiCu111_O_fccNi2Cu"),
         ("NiPt", "OH"): ("benchmark/bimetal/nipt111_OH", "NiPt111_OH_fccNi2Pt"),
         ("NiCu", "OH"): ("benchmark/bimetal/nicu111_OH", "NiCu111_OH_bridgeNi2"),
         ("NiPt", "CH3"): ("benchmark/bimetal/nipt111_CH3", "NiPt111_CH3_hcpNiPt2"), ("NiPt", "C"): ("benchmark/bimetal/nipt111_C", "NiPt111_C_hcpNiPt2")}
# two tasks were run under earlier experiments with the same protocol: (host, ads) -> (run, config dir)
REUSE_CATEDIT = {("Ni", "CH3"): ("benchmark_ni_ch3", "ni111_CH3"),
                 ("NiPt", "O"): ("benchmark_nipt_o", "nipt111_O_top13_1p67")}
CONFIG = {("Ni", "CH3"): "ni111_CH3.yaml", ("NiPt", "O"): "nipt111_O_top13_1p67.yaml"}   # else <sysname>.yaml


def inp(host, ads):
    """(input group, stem, CIF path, E0)"""
    grp, stem = INPUT[host, ads]
    rows = json.loads((DATA / grp / "adsorption_energies.json").read_text())["results"]
    r = next(r for r in rows if r["cif_file"] == stem + ".cif")
    cif = next(p for p in (DATA / grp / r["cif_file"], DATA / grp / "relaxed_structures/adslab" / r["cif_file"])
               if p.exists())
    return grp, stem, cif, r["e_ads"]


def sysname(host, ads):
    return f"{host.lower()}111_{ads}"


def catedit_run(host, ads):
    """(run, config dir) of the task's CatGEdit edits"""
    return REUSE_CATEDIT.get((host, ads), (RUN, sysname(host, ads)))


def config(host, ads):
    """the task's CatGEdit config (guidance scale, PG and cell settings, copied by the From-scratch baseline)"""
    return HERE / "configs" / CONFIG.get((host, ads), f"{sysname(host, ads)}.yaml")


def target(host, ads, sign):
    if sign == "abs":
        return TARGETS[ads]
    return round(inp(host, ads)[3] + (TARGETS[ads] if sign == "p0p5" else -TARGETS[ads]), 4)


def cells():
    """[(host, ads, sign, target)] of the 12 tasks"""
    return [(h, a, s, target(h, a, s)) for h, a, s in CELLS]
