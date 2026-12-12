#!/usr/bin/env python3
"""Step 0 of the ORR host screen (Fig. 4a): enumerate the OC20 slabs (Miller index <= 1) of every listed bulk on the CPU.

pymatgen slab generation dominates step1's wall clock and never touches the GPU, so it runs here in parallel and is cached:
<cache_dir>/<bulk_idx>.pkl -> {'bulk_idx', 'src_id', 'formula', 'slabs'}. Re-running skips bulks that already have a cache file.

    python step0_enumerate_slabs.py --bulk_ids input/bulk_ids_orr_hull0p1.txt --cache_dir Prescreened_structure_orr/slab_cache
"""
import argparse
import logging
import os
import pickle
import time
from multiprocessing import Pool
from pathlib import Path

from fairchem.data.oc.core import Bulk

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s',
                    handlers=[logging.FileHandler('slab_enumeration.log'), logging.StreamHandler()])


def enumerate_one(args):
    """Worker: enumerate slabs for one bulk and write its cache file."""
    bulk_idx, bulk_data, cache_dir, max_miller = args
    out = Path(cache_dir) / f"{bulk_idx}.pkl"
    try:
        t0 = time.time()
        bulk = Bulk(bulk_atoms=bulk_data['atoms'], bulk_id_from_db=bulk_idx)
        bulk.src_id = bulk_data['src_id']
        slabs = bulk.get_slabs(max_miller=max_miller)
        tmp = out.with_suffix('.tmp')
        with open(tmp, 'wb') as f:
            pickle.dump({'bulk_idx': bulk_idx, 'src_id': bulk.src_id, 'formula': bulk.atoms.get_chemical_formula(),
                         'slabs': slabs}, f)
        os.replace(tmp, out)   # atomic: a cache file is never half-written
        return {'bulk_idx': bulk_idx, 'status': 'success', 'n_slabs': len(slabs), 'seconds': time.time() - t0}
    except Exception as e:
        logging.warning(f"bulk {bulk_idx} ({bulk_data['src_id']}) failed: {e}")
        return {'bulk_idx': bulk_idx, 'status': 'error', 'error': str(e), 'n_slabs': 0, 'seconds': 0.0}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--bulk_db_path', type=str, default='input/bulks.pkl')
    parser.add_argument('--bulk_ids', type=str, required=True, help='file of OC20 bulk src_ids (mp-...) to enumerate')
    parser.add_argument('--cache_dir', type=str, default='Prescreened_structure_orr/slab_cache')
    parser.add_argument('--max_miller', type=int, default=1)
    parser.add_argument('--num_workers', type=int, default=8)
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    with open(args.bulk_db_path, 'rb') as f:
        bulk_db = pickle.load(f)
    allow = {t for t in open(args.bulk_ids).read().split() if t}
    todo = [i for i in range(len(bulk_db)) if bulk_db[i]['src_id'] in allow]
    logging.info(f"bulk_ids {args.bulk_ids}: {len(todo)}/{len(allow)} bulks matched")
    cached = {i for i in todo if (cache_dir / f"{i}.pkl").exists()}
    todo = [i for i in todo if i not in cached]
    logging.info(f"Already cached: {len(cached)}. To enumerate: {len(todo)} with {args.num_workers} workers")

    work = [(i, bulk_db[i], str(cache_dir), args.max_miller) for i in todo]
    results, t0 = [], time.time()
    with Pool(processes=args.num_workers) as pool:
        for r in pool.imap_unordered(enumerate_one, work, chunksize=1):
            results.append(r)
            if len(results) % 25 == 0:
                done, el = len(results), time.time() - t0
                logging.info(f"Progress: {done}/{len(work)} bulks, {el / 60:.1f} min elapsed, "
                             f"ETA {(el / done * (len(work) - done)) / 60:.0f} min")
    ok = [r for r in results if r['status'] == 'success']
    print(f"\nEnumerated {len(ok)}/{len(work)} bulks in {(time.time() - t0) / 60:.1f} min ({len(results) - len(ok)} failed), "
          f"{sum(r['n_slabs'] for r in ok)} slabs")


if __name__ == "__main__":
    main()
