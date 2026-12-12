"""fcc(111) 3x3x6 edit inputs at the most stable adsorption site by UMA (Ni(111) O*/OH*/CH3* inputs of Fig. 2; with
--systems Ni:C --base data/coke/_build the Ni(111) C* input of Fig. 5, see experiments/build_edit_inputs.py --stage coke).

Stages (each resumable — re-running skips what is already on disk):
  1. catgedit/slabs.py per metal -> <base>/staging/M111_<ADS>_<site>.cif (4 sites).
  2. UMA relax of every staging CIF via adsorption_energy.process_single_cif (free-all, the
     same protocol energy_eval uses on the edited structures) ->
     <base>/all_sites/adsorption_energies.json (written after every CIF) + relaxed CIFs.
  3. per (metal, adsorbate): lowest fully-converged e_ads -> <base>/all/<stem>_relaxed.cif
     + <base>/all/adsorption_energies.json whose cif_file is that FINAL name (edit_sweep.sh reads
     the source E_ads and n_slab/n_vac of each input from it).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path


project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

from catgedit.adsorption_energy import (  # noqa: E402
    NumpyEncoder,
    compute_gas_reference_energies,
    get_calculator,
    process_single_cif,
)

# metal -> adsorbates built by default (Ni(111) inputs of Fig. 2); Fig. 5 C* uses --systems Ni:C.
# Ni keeps the ASE experimental lattice constant.
SYSTEMS = {"Ni": ["O", "OH", "CH3"]}
SITES = ["top", "bridge", "fcc", "hcp"]
SIZE = "3,3,6"
N_SLAB, N_VAC = 6, 8


def stage_generate(base: Path) -> Path:
    staging = base / "staging"
    staging.mkdir(parents=True, exist_ok=True)
    gen = project_root / "catgedit" / "slabs.py"
    for metal, adsorbates in SYSTEMS.items():
        expected = [staging / f"{metal}111_{ads}_{site}.cif" for ads in adsorbates for site in SITES]
        if all(p.exists() for p in expected):
            print(f"[generate] {metal}: {len(expected)} CIFs already present, skipping")
            continue
        cmd = [sys.executable, "-u", str(gen), "--output_dir", str(staging), "--metal", metal,
               "--prefix", f"{metal}111", "--size", SIZE, "--n_vac", str(N_VAC),
               "--adsorbates", ",".join(adsorbates), "--sites", ",".join(SITES)]
        print(f"[generate] {' '.join(cmd)}")
        subprocess.run(cmd, check=True)
    return staging


def stage_relax(base: Path, staging: Path, calc, gas_ref, mol_energies, args) -> dict:
    out_dir = base / "all_sites"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "adsorption_energies.json"
    done: dict[str, dict] = {}
    if json_path.exists():
        done = {r["cif_file"]: r for r in json.load(open(json_path)).get("results", [])}
        print(f"[relax] {len(done)} results already in {json_path}")

    def dump():
        payload = {
            "metadata": {"model": args.model, "task": "oc20", "fmax": args.fmax, "max_steps": args.max_steps,
                         "fix_bulk": False, "gas_ref_energies": gas_ref, "gas_molecule_energies": mol_energies,
                         "timestamp": datetime.now().isoformat()},
            "results": list(done.values()),
        }
        tmp = json_path.with_suffix(".json.tmp")
        with open(tmp, "w") as f:
            json.dump(payload, f, indent=2, cls=NumpyEncoder)
        tmp.replace(json_path)

    cifs = sorted(staging.glob("*.cif"))
    for i, cif in enumerate(cifs):
        if cif.name in done and done[cif.name].get("error") is None:
            continue
        print(f"\n[relax {i + 1}/{len(cifs)}] {cif.name}")
        done[cif.name] = process_single_cif(str(cif), calc, gas_ref, fmax=args.fmax, max_steps=args.max_steps,
                                            save_relaxed=True, output_dir=out_dir)
        dump()
    return done


def stage_select(base: Path, results: dict, args) -> None:
    final = base / "all"
    final.mkdir(parents=True, exist_ok=True)
    groups: dict[tuple[str, str], list] = {}
    for r in results.values():
        stem = Path(r["cif_file"]).stem            # M111_<ADS>_<site>
        prefix, ads, site = stem.split("_")
        groups.setdefault((prefix[:-3], ads), []).append((site, r))

    winners, candidates, failures = [], {}, []
    for metal, adsorbates in SYSTEMS.items():
        for ads in adsorbates:
            cands = groups.get((metal, ads), [])
            candidates[f"{metal}_{ads}"] = {s: (r["e_ads"] if r.get("error") is None else f"error: {r['error']}")
                                            for s, r in cands}
            ok = [(s, r) for s, r in cands
                  if r.get("error") is None and r["converged_adslab"] and r["converged_slab"]]
            if not ok:
                failures.append(f"{metal}/{ads}: no converged site among {[s for s, _ in cands]}")
                continue
            site, r = min(ok, key=lambda x: x[1]["e_ads"])
            stem = Path(r["cif_file"]).stem
            src = base / "all_sites" / "relaxed_structures" / "adslab" / f"{stem}_adslab.cif"
            dst = final / f"{stem}_relaxed.cif"
            shutil.copyfile(src, dst)
            entry = dict(r)
            entry.update({"cif_file": dst.name, "staging_cif": r["cif_file"], "site": site,
                          "n_slab": N_SLAB, "n_vac": N_VAC, "metal": metal, "adsorbate": ads})
            winners.append(entry)

    payload = {
        "metadata": {
            "source": "fcc(111) 3x3x6 (n_slab 6, n_vac 8), 4 sites (top/bridge/fcc/hcp) built by "
                      "catgedit/slabs.py, UMA-relaxed free-all, lowest converged e_ads kept",
            "model": args.model, "task": "oc20", "fmax": args.fmax, "max_steps": args.max_steps, "fix_bulk": False,
            "reference_scheme": "UMA per-atom mu: H=1/2 E(H2), O=E(H2O)-E(H2), C=E(CO)-E(H2O)+E(H2), N=1/2 E(N2)",
            "candidates_e_ads": candidates,
            "timestamp": datetime.now().isoformat(),
        },
        "results": winners,
    }
    with open(final / "adsorption_energies.json", "w") as f:
        json.dump(payload, f, indent=2, cls=NumpyEncoder)

    print("\n  {:26s} {:>7s} {:>10s}".format("system", "site", "E_ads(eV)"))
    print("  " + "-" * 46)
    for w in winners:
        print("  {:26s} {:>7s} {:10.4f}".format(w["cif_file"], w["site"], w["e_ads"]))
    n_expected = sum(len(v) for v in SYSTEMS.values())
    if failures or len(winners) != n_expected:
        for msg in failures:
            print(f"[ERROR] {msg}")
        raise SystemExit(f"[ERROR] {len(winners)}/{n_expected} inputs built — refusing to hand a partial set to the sweep")
    print(f"\n[OK] {len(winners)} inputs -> {final}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="data/_build_ni111")
    ap.add_argument("--model", default="uma-s-1p1")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--fmax", type=float, default=0.05)
    ap.add_argument("--max_steps", type=int, default=500)
    ap.add_argument("--systems", default=None,
                    help="build only these, 'M:ADS+ADS;M:ADS' (e.g. Ni:C for Fig. 5); default = Ni O/OH/CH3")
    args = ap.parse_args()
    if args.systems:
        global SYSTEMS
        SYSTEMS = {m: ads.split("+") for m, ads in (x.split(":") for x in args.systems.split(";"))}
    base = Path(args.base)
    base.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] calculator: model={args.model}, task=oc20, device={args.device}")
    calc = get_calculator(args.model, args.device)

    # 1. ideal adslabs, 4 sites per (metal, adsorbate)
    staging = stage_generate(base)

    # 2. relax all of them (gas references first, same as adsorption_energy.main)
    print("[INFO] gas-phase reference energies...")
    gas_ref, mol_energies = compute_gas_reference_energies(calc, args.fmax, args.max_steps)
    results = stage_relax(base, staging, calc, gas_ref, mol_energies, args)

    # 3. pick the most stable site per system
    stage_select(base, results, args)


if __name__ == "__main__":
    main()
