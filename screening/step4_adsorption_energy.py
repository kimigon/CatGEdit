#!/usr/bin/env python
"""Step 4 of the ORR host screen (Fig. 4a): E_ads of every step3 config and the strongest-binding config per surface.

E_ads = E_adslab - (E_slab + E_ref), E_ref = OC20 adsorbate reference (O -7.204, OH -10.681 eV; raw E_ads, no free-energy correction).
Writes <input stem>_with_adsorption.json (every config, read by screening/export_edit_inputs.py) and
<input stem>_per_surface_best_ads.csv (surface_id, bulk_id, adsorption_energy = the minimum over configs, first wins on ties).
--bulk_ids keeps only the listed bulks. Called by experiments/orr_catalysts/submit_set.sh:

    python step4_adsorption_energy.py -a O -i results/step3_O_orr_set1_results.json --bulk_ids input/bulk_ids_orr_set1.txt
"""
import argparse
import csv
import json
from pathlib import Path

REF_ENERGIES = {"O": -7.204, "OH": -10.681}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-a", "--adsorbate", required=True, choices=sorted(REF_ENERGIES))
    p.add_argument("-i", "--input", type=Path, required=True, help="step3 results json")
    p.add_argument("--bulk_ids", type=Path, default=None, help="keep only these bulk ids (one per line)")
    a = p.parse_args()

    data = json.load(open(a.input))
    results = data["results"]
    if a.bulk_ids:
        allow = set(a.bulk_ids.read_text().split())
        results = [r for r in results if str(r.get("bulk_id")) in allow]
        data["results"], data["bulk_id_whitelist"] = results, str(a.bulk_ids)
    best = {}
    for r in results:
        r["adsorption_energy"] = r["uma_adslab_energy"] - (r["uma_slab_energy"] + REF_ENERGIES[a.adsorbate])
        sid = Path(r["source_json"]).stem.removesuffix(f"_{a.adsorbate}")
        if sid not in best or r["adsorption_energy"] < best[sid]["adsorption_energy"]:
            best[sid] = r
    data.update(adsorbate_symbol=a.adsorbate, reference_energy=REF_ENERGIES[a.adsorbate])
    json.dump(data, open(a.input.with_name(a.input.stem + "_with_adsorption.json"), "w"), indent=2)
    out = a.input.with_name(a.input.stem + "_per_surface_best_ads.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["surface_id", "bulk_id", "adsorption_energy"])
        w.writerows([sid, r["bulk_id"], r["adsorption_energy"]] for sid, r in best.items())
    print(f"[step4 {a.adsorbate}] {len(results)} configs, {len(best)} surfaces -> {out}")


if __name__ == "__main__":
    main()
