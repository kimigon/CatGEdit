#!/usr/bin/env python3
"""Step 2 of the ORR host screen (Fig. 4a): AdsorbML-style adsorbate placement on the most stable slab (rank 0) of each bulk.

fairchem-data-oc AdsorbateSlabConfig, heuristic mode (all heuristic sites, <= --num_sites, one augmentation per site), binding atom =
the first atom of the ase molecule (O for O / OH). Per bulk: <out>/<bulk_id>_<miller>_<ads>.traj (frame index = config_idx) and
<out>/<bulk_id>_<miller>_<ads>.json (slab metadata + adsorbate atom indices per config), read by step3_uma_relax.py.

    python step2_place_adsorbates.py --precomputed_dir Prescreened_structure_orr/precomputed_slabs \
        --adsorbate_formula O --output_dir O_generated_adslabs_orr --num_workers 8
"""
import argparse
import json
import logging
import pickle
from multiprocessing import Pool, cpu_count
from pathlib import Path

from ase.build import molecule
from ase.io import Trajectory
from fairchem.data.oc.core import Adsorbate, AdsorbateSlabConfig

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(processName)s - %(levelname)s - %(message)s')


def adsorbate_info(atoms, n_slab):
    """{symbol: [{'index', 'position', 'symbol'}]} of the adsorbate atoms (they follow the slab atoms)"""
    out = {}
    for i in range(n_slab, len(atoms)):
        s = atoms.symbols[i]
        out.setdefault(s, []).append({"index": int(i), "position": atoms.positions[i].tolist(), "symbol": s})
    return out


def place(args):
    pkl_path, output_dir, num_sites, mode, ads = args
    try:
        d = pickle.load(open(pkl_path, 'rb'))
        slab, meta = d['slabs'][0], d['slab_metadata'][0]          # most stable slab only
        bulk_id = d['bulk_src_id']
        stem = f"{bulk_id}_{''.join(str(m) for m in meta['miller'])}_{ads}"
        cfg = AdsorbateSlabConfig(slab=slab, adsorbate=Adsorbate(adsorbate_atoms=molecule(ads), adsorbate_binding_indices=[0]),
                                  num_sites=num_sites, num_augmentations_per_site=1, interstitial_gap=0.1, mode=mode)
        n_slab = len(slab)
        info = {k: meta[k] for k in ('miller', 'shift', 'top', 'surface_energy', 'slab_energy')}
        js = dict(bulk_id=bulk_id, bulk_idx=pkl_path.stem, formula=d['formula'], **info, num_slab_atoms=n_slab,
                  total_configs=len(cfg.atoms_list), configurations=[])
        with Trajectory(str(Path(output_dir) / f"{stem}.traj"), 'w') as traj:
            for k, atoms in enumerate(cfg.atoms_list):
                atoms.info = dict(bulk_id=bulk_id, bulk_idx=pkl_path.stem, adsorbate=ads, config_idx=k, **info)
                traj.write(atoms)
                js['configurations'].append({'config_idx': k, 'adsorbate': adsorbate_info(atoms, n_slab)})
        json.dump(js, open(Path(output_dir) / f"{stem}.json", 'w'), indent=2)
        return dict(bulk_id=bulk_id, status='success', n=len(cfg.atoms_list))
    except Exception as e:
        logging.warning(f"{pkl_path}: {e}")
        return dict(bulk_id=pkl_path.stem, status='error', error=str(e), n=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--precomputed_dir', type=str, default='Prescreened_structure_orr/precomputed_slabs')
    parser.add_argument('--adsorbate_formula', type=str, required=True, help='O or OH')
    parser.add_argument('--output_dir', type=str, default=None, help='default <adsorbate>_generated_adslabs_orr')
    parser.add_argument('--num_sites', type=int, default=200)
    parser.add_argument('--mode', type=str, default='heuristic')
    parser.add_argument('--num_workers', type=int, default=cpu_count())
    args = parser.parse_args()
    out = args.output_dir or f"{args.adsorbate_formula}_generated_adslabs_orr"
    Path(out).mkdir(parents=True, exist_ok=True)
    work = [(p, out, args.num_sites, args.mode, args.adsorbate_formula) for p in sorted(Path(args.precomputed_dir).glob('*.pkl'))]
    with Pool(processes=args.num_workers) as pool:
        res = list(pool.imap_unordered(place, work))
    ok = [r for r in res if r['status'] == 'success']
    print(f"step2 {args.adsorbate_formula}: {len(ok)}/{len(res)} slabs, {sum(r['n'] for r in ok)} configs -> {out}")
    for r in res:
        if r['status'] != 'success':
            print("  failed:", r['bulk_id'], r['error'])


if __name__ == "__main__":
    main()
