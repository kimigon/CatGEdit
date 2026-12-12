"""Primitive-slab atom-count histogram for de novo (dng) sampling.

`EffCatModule.forward` samples the number of primitive slab atoms from this
histogram whenever it generates (the training loss uses the real batch, so this
only affects sampling — validation sampling and save_samples.py). Build it from
the fine-tuning train subset so generated cells follow that subset's sizes.

    python training/build_atom_histogram.py <train.lmdb> --out <json>

Output matches the schema the module expects:
    {"prim_slab_num_atoms_hist": [p_0, p_1, ..., p_max]}   # index == atom count
"""
import argparse
import json
import os
import pickle

import lmdb
import numpy as np


def atom_counts(lmdb_path):
    env = lmdb.open(lmdb_path, readonly=True, lock=False, subdir=False)
    counts = []
    with env.begin() as txn:
        for key, value in txn.cursor():
            if key == b"length":
                continue
            counts.append(len(pickle.loads(value)["primitive_slab"]))
    env.close()
    return np.asarray(counts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("train_lmdb")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    counts = atom_counts(args.train_lmdb)
    if counts.size == 0:
        raise SystemExit(f"no records in {args.train_lmdb}")
    length = int(counts.max()) + 1

    hist = np.zeros(length, dtype=float)
    for c in counts:
        hist[c] += 1.0
    hist /= hist.sum()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    tmp = args.out + ".tmp"
    with open(tmp, "w") as fh:
        json.dump({"prim_slab_num_atoms_hist": hist.tolist()}, fh)
    os.replace(tmp, args.out)

    idx = np.arange(length)
    mean = float((idx * hist).sum())
    cum = np.cumsum(hist)
    q = lambda p: int(np.searchsorted(cum, p))
    print(f"[hist] {args.train_lmdb}")
    print(f"[hist]   n={counts.size}  length={length}  nonzero_bins={(hist > 0).sum()}")
    print(f"[hist]   mean={mean:.1f}  median={q(0.5)}  p90={q(0.90)}  p99={q(0.99)}  max={counts.max()}")
    print(f"[hist]   wrote {args.out}")


if __name__ == "__main__":
    main()
