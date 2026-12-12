#!/usr/bin/env python3
"""Step 1 of the ORR host screen (Fig. 4a): rank every slab of a bulk by its eSEN surface energy (one GPU process).

gamma = (E_slab - N * E_bulk_per_atom) / (2 * area), single points with eSEN-30M-OAM (OMat24; $ESEN_CKPT or --checkpoint, downloaded
from the gated HF repo facebook/OMAT24 if the file is missing). The 5 most stable slabs of each bulk go to
<output_dir>/precomputed_slabs/<bulk_idx>.pkl; step2 uses only the most stable one. Slabs come from the step0 cache.

A bulk with any failed energy call (CUDA OOM on a large slab) writes no pickle, and after 3 consecutive failures the process exits
so the caller restarts it with a fresh CUDA context (--resume skips finished bulks; run_screen.sh loops).

    python step1_surface_energy.py --resume --bulk_ids input/bulk_ids_orr_hull0p1.txt \
        --slab_cache Prescreened_structure_orr/slab_cache --output_dir Prescreened_structure_orr
"""
import argparse
import logging
import os
import pickle
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from fairchem.core.common.relaxation.ase_utils import OCPCalculator
from fairchem.data.oc.core import Bulk

ESEN_HF = ('facebook/OMAT24', 'esen_30m_oam.pt')

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s',
                    handlers=[logging.FileHandler('slab_prescreening.log'), logging.StreamHandler()])


def energy(atoms, calculator):
    """single-point energy with every atom tagged 1 and full pbc (None on failure)"""
    a = atoms.copy()
    a.set_tags([1] * len(a))
    if not a.pbc.any():
        a.set_pbc([True, True, True])
    a.calc = calculator
    try:
        e = a.get_potential_energy()
    except Exception as e_:
        logging.warning(f"energy calculation failed: {e_}")
        return None
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return e


def prescreen_bulk(bulk_idx, bulk_data, output_dir, top_n_slabs, calculator, slab_cache):
    """rank the slabs of one bulk and save the top_n_slabs most stable ones; returns a status dict"""
    bulk = Bulk(bulk_atoms=bulk_data['atoms'], bulk_id_from_db=bulk_idx)
    bulk.src_id = bulk_data['src_id']
    formula = bulk.atoms.get_chemical_formula()
    logging.info(f"Processing bulk {bulk_idx}: {bulk.src_id} ({formula})")
    status = dict(bulk_idx=bulk_idx, bulk_id=bulk.src_id)
    e_bulk = energy(bulk.atoms, calculator)
    if e_bulk is None:
        return dict(status, status='failed')
    e_bulk /= len(bulk.atoms)
    cached = Path(slab_cache) / f"{bulk_idx}.pkl"
    slabs = pickle.load(open(cached, 'rb'))['slabs'] if cached.exists() else bulk.get_slabs(max_miller=1)
    ranked = []
    for slab in slabs:
        e = energy(slab.atoms, calculator)
        if e is None:                       # a dropped slab would change the ranking: fail the bulk, rerun it later
            return dict(status, status='failed')
        cell = slab.atoms.get_cell()
        area = np.linalg.norm(np.cross(cell[0], cell[1]))
        ranked.append(dict(slab=slab, surface_energy=(e - len(slab.atoms) * e_bulk) / (2 * area), slab_energy=e))
    ranked.sort(key=lambda x: x['surface_energy'])
    top = ranked[:top_n_slabs]
    out = Path(output_dir) / "precomputed_slabs"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{bulk_idx}.pkl", 'wb') as f:
        pickle.dump({
            'bulk_id': bulk_idx, 'bulk_src_id': bulk.src_id, 'formula': formula, 'slabs': [x['slab'] for x in top],
            'bulk_energy_per_atom': e_bulk,
            'slab_metadata': [dict(miller=x['slab'].millers, shift=x['slab'].shift, top=x['slab'].top,
                                   surface_energy=x['surface_energy'], slab_energy=x['slab_energy']) for x in top],
            'prescreening_info': {'total_slabs_generated': len(slabs), 'top_n_selected': len(top), 'max_miller': 1,
                                  'timestamp': datetime.now().isoformat()},
        }, f)
    logging.info(f"Saved top {len(top)}/{len(slabs)} slabs for bulk {bulk_idx}")
    return dict(status, status='success')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--bulk_db_path', type=str, default='input/bulks.pkl')
    parser.add_argument('--bulk_ids', type=str, required=True, help='file of OC20 bulk src_ids to prescreen')
    parser.add_argument('--slab_cache', type=str, default='Prescreened_structure_orr/slab_cache', help='step0 cache dir')
    parser.add_argument('--output_dir', type=str, default='Prescreened_structure_orr')
    parser.add_argument('--top_n_slabs', type=int, default=5)
    parser.add_argument('--resume', action='store_true', help='skip bulks whose precomputed_slabs/<idx>.pkl exists')
    parser.add_argument('--checkpoint', type=str, default=os.environ.get('ESEN_CKPT', 'model/esen_30m_oam.pt'))
    parser.add_argument('--cpu', action='store_true')
    args = parser.parse_args()

    if not os.path.exists(args.checkpoint):
        from huggingface_hub import hf_hub_download
        args.checkpoint = hf_hub_download(*ESEN_HF)
    device = 'cpu' if args.cpu or not torch.cuda.is_available() else 'cuda'
    calculator = OCPCalculator(checkpoint_path=args.checkpoint, cpu=device == 'cpu')
    calculator.trainer.model.to(device)

    bulk_db = pickle.load(open(args.bulk_db_path, 'rb'))
    allow = {t for t in open(args.bulk_ids).read().split() if t}
    todo = [i for i in range(len(bulk_db)) if bulk_db[i]['src_id'] in allow]
    logging.info(f"bulk_ids {args.bulk_ids}: {len(todo)} bulks ({len(allow)} in list)")
    n_ok = fails = 0
    for n, i in enumerate(todo):
        if args.resume and (Path(args.output_dir) / "precomputed_slabs" / f"{i}.pkl").exists():
            continue
        logging.info(f"Progress: {n + 1}/{len(todo)} bulks")
        try:
            r = prescreen_bulk(i, bulk_db[i], args.output_dir, args.top_n_slabs, calculator, args.slab_cache)
        except Exception as e:
            logging.error(f"bulk {i} failed: {e}")
            r = dict(status='failed')
        if r['status'] == 'success':
            n_ok, fails = n_ok + 1, 0
            continue
        # a CUDA OOM poisons the context for the rest of the process: stop and let the caller restart with --resume
        fails += 1
        if fails >= 3:
            logging.error(f"Aborting after {fails} consecutive failures at bulk {i}: restart with --resume")
            break
    print(f"step1: {n_ok} bulks prescreened in this run")


if __name__ == "__main__":
    main()
