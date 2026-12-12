#!/usr/bin/env python
"""Every Fig. 4 / Fig. 5 number of the paper text (UMA values), recomputed from results/fig4/*.csv and results/fig5/*.csv
(export_application_tables.py). Standard library only; exits non-zero if a number differs from the paper.
    python results/check_fig4_5.py [--res results]
"""
import argparse
import csv
import math
from collections import Counter
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--res", type=Path, default=Path(__file__).resolve().parents[1] / "results")
RES = ap.parse_args().res
read = lambda f: list(csv.DictReader(open(RES / f)))
bad = []


def check(name, value, paper):
    ok = value == paper
    if not ok:
        bad.append(name)
    print(f"{'ok ' if ok else 'BAD'} {name}: {value}  (paper {paper})")


# ---------------------------------------------------------------- Fig. 4 (acidic ORR)
F = {r["stage"]: int(r["n"]) for r in read("fig4/funnel.csv")}
check("OC20 metal bulks (non-precious + precious)", f"{F['pool_nonprecious'] + F['pool_precious']:,} = "
      f"{F['pool_nonprecious']} + {F['pool_precious']}", "1,733 = 996 + 737")
check("E_hull < 0.1 eV/atom", f"{F['hull_nonprecious'] + F['hull_precious']:,}", "1,607")
check("U_diss >= 0.9 V_RHE (acid)", F["dissolution_0p9V"], 482)
check("hosts within 2 eV of both targets", F["hosts_within_2eV"], 221)
check("unedited hosts in the hit windows", F["on_target_unedited"], 26)
n_off = F["hosts_within_2eV"] - F["on_target_unedited"]
check("off-target hosts brought into the hit windows", f"{F['on_target_after_edit']} ({100 * F['on_target_after_edit'] / n_off:.1f} %)",
      "164 (84.1 %)")
H = [r for r in read("fig4/hosts.csv") if r["gn_verdict"]]
nat = Counter(e for r in H if r["native_E0"] == "True" for e in r["host_elements"].split(";"))
print(f"    unedited on-target hosts by element (paper: mostly Pd, Pt, In or Bi): {dict(nat.most_common(6))}")
hits = {(r["surface_id"], r["arm"], r["k"]): r for r in read("fig4/hits.csv")}
eta0 = {r["surface_id"]: r["eta0"] for r in H}
for sid, k, name in (("mp-718_111", "10", "Pd3Sn(111) + Pt"), ("mp-1652_101", "21", "PdZn(101) + Au")):
    h = hits[(sid, "O", k)]
    print(f"    card {name} (O* edit #{k}, subs {h['subs']}): UMA eta {eta0[sid]} -> {h['eta']} V, UMA E_seg max {h['eseg_max_nonhost']} eV"
          " (paper quotes the DFT values)")

# ---------------------------------------------------------------- Fig. 5 (Ni(111) coke)
G = {r["arm"]: r for r in read("fig5/funnel.csv")}
E = read("fig5/edits.csv")
for arm, paper in (("C", "62 %"), ("CH3", "71 %")):
    check(f"one-side hits of the {arm}* edit", f"{100 * int(G[arm]['one_side']) / int(G[arm]['generated']):.0f} %", paper)
P = [r for r in E if r["pair"] == "True"]
q4 = [r for r in P if r["quadrant"] == "4"]
check("fourth quadrant (both shifts) of all edited structures",
      f"{100 * len(q4) / sum(int(g['generated']) for g in G.values()):.1f} % ({len(q4)})", "18.5 % (37)")
check("valid pairs with atoms below the slab bottom", f"{sum(r['stripped'] == 'True' for r in P)} of {len(P)}", "69 of 191")
sh = Counter(e for r in q4 for e in set(r["first_shell"].split(";")) - {"Ni"})
top, n = sh.most_common(1)[0]
check("most prevalent first-shell substituent of the Q4 pairs", f"{top} ({100 * n / len(q4):.1f} %)", "Ti (18.9 %)")
print(f"    Q4 first-shell substituents (paper: Mo and K among them): {dict(sh.most_common(8))}")
V = read("fig5/eseg_cu111_validation.csv")
check("UMA E_seg in Cu(111), Ag / Pd / Rh / Ti / W", " ".join(f"{float(r['eseg_uma']):+.2f}" for r in V), "-0.47 -0.12 +0.12 +0.28 +0.70")
rms = math.sqrt(sum((float(r["eseg_uma"]) - float(r["eseg_han2009"])) ** 2 for r in V) / len(V))
check("RMS difference vs Han et al. (2009)", f"{rms:.2f} eV", "0.12 eV")

if bad:
    raise SystemExit(f"{len(bad)} number(s) differ from the paper: {bad}")
print("all Fig. 4 / Fig. 5 numbers match the paper")
