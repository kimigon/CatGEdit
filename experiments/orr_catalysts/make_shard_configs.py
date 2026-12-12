#!/usr/bin/env python
"""Per-shard edit configs of the Fig 4 ORR screen (called by experiments/orr_catalysts/submit_set.sh).

Each shard of data/orr/set<k>/ holds one host element system (build_edit_inputs.py --stage orr -> shards.json).
runs/configs/orr_set<k>/<shard>/<ads>.yaml = configs/<ads>.yaml + elem_restrict + elem_bias_set (allowed substituents + host
elements).

    python experiments/orr_catalysts/make_shard_configs.py --exp orr_set1 --ads O OH --subs experiments/orr_catalysts/substituents.txt
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
ANCHOR = "  pg_alpha: 30.0\n"   # element lines go right before it, as in coke_resistance/configs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True, help="orr_set<k>: data/orr/set<k>/shards.json -> runs/configs/orr_set<k>/<shard>/")
    ap.add_argument("--ads", nargs="+", required=True)
    ap.add_argument("--subs", type=Path, required=True, help="allowed substituent elements (whitespace separated)")
    a = ap.parse_args()
    subs = set(a.subs.read_text().split())
    shards = json.loads((ROOT / "data" / "orr" / a.exp.replace("orr_", "", 1) / "shards.json").read_text())
    for s, info in shards.items():
        allow = sorted(subs | set(info["system"].split("-")))
        for ads in a.ads:
            base = (HERE / "configs" / f"{ads}.yaml").read_text()
            assert base.count(ANCHOR) == 1 and "\n  elem_bias_set:" not in base, ads
            elem = (f"{'  elem_restrict: true':<33} # substituents only from elem_bias_set\n"
                    f"  elem_bias_set: \"{','.join(allow)}\"\n")
            y = (f"# {a.exp} shard {s} ({info['system']}, {len(info['surfaces'])} surfaces): experiments/orr_catalysts/configs/{ads}.yaml + "
                 f"elem_restrict, allowed = {a.subs.name} + host\n" + base.replace(ANCHOR, elem + ANCHOR))
            out = ROOT / "runs" / "configs" / a.exp / s / f"{ads}.yaml"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(y)
        print(f"shard {s:>3} {info['system']:8s} {len(info['surfaces']):3d} surfaces  allowed {','.join(allow)}")


if __name__ == "__main__":
    main()
