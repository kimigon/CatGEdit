"""Filter a CatFlow OC20 LMDB by adsorbate set AND OC20 material class.

Builds the fine-tuning subsets (Methods: CatFlow fine-tuning; paper set =
O/OH/H/CH3/C/NNH/N on classes 0+1). Entries are copied verbatim, joined to
oc20_data_mapping.pkl via `sid` (classes: 0=intermetallics, 1=metalloids,
2=non-metals, 3=halides). Entries missing `ref_ads_pos` (the OC20 test_id
LMDB) are backfilled from --ref_lmdb gas-phase templates. A
<out>.report.json with counts and energy mean/std is written next to the LMDB.

    python training/subset_lmdb_by_class.py \
        --src $DATA_ROOT/dataset/train/dataset.lmdb \
        --out $DATA_ROOT/dataset/<tag>/train/dataset.lmdb \
        --mapping $DATA_ROOT/oc20_data_mapping.pkl \
        --allowed '[[8],[1,8],[1],[1,1,1,6],[6],[1,7,7],[7]]' --classes 0,1
"""
import argparse
import json
import os
import pickle
import sys
from collections import Counter

import lmdb
import numpy as np

# H / O / OH / OH2 — canonical sorted atomic-number tuples
DEFAULT_ALLOWED = [[1], [8], [1, 8], [1, 1, 8]]


def load_ads_templates(ref_lmdb, scan=60000):
    """Gas-phase adsorbate geometries (`ref_ads_pos`) keyed by sorted atomic numbers."""
    env = lmdb.open(str(ref_lmdb), subdir=False, readonly=True, lock=False, readahead=False)
    templates = {}
    with env.begin() as txn:
        for i in range(scan):
            raw = txn.get(str(i).encode("ascii"))
            if raw is None:
                break
            rec = pickle.loads(raw)
            nums = np.asarray(rec["ads_atomic_numbers"]).astype(int)
            templates.setdefault(tuple(sorted(nums)), (nums, np.asarray(rec["ref_ads_pos"], float)))
    env.close()
    return templates


def template_for(templates, numbers):
    """Template positions permuted onto ``numbers``' element order."""
    key = tuple(sorted(np.asarray(numbers).astype(int)))
    if key not in templates:
        return None
    t_nums, t_pos = templates[key]
    used, rows = set(), []
    for z in numbers:
        j = next(k for k, tz in enumerate(t_nums) if tz == z and k not in used)
        used.add(j)
        rows.append(t_pos[j])
    return np.asarray(rows, dtype=np.float32)


def _atomic_json(obj, path):
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def write_lmdb(records, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    env = lmdb.open(path, map_size=1 << 40, subdir=False, meminit=False, map_async=True)
    with env.begin(write=True) as txn:
        for i, rec in enumerate(records):
            txn.put(str(i).encode("ascii"), pickle.dumps(rec, protocol=-1))
        txn.put("length".encode("ascii"), pickle.dumps(len(records), protocol=-1))
    env.sync()
    env.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="source LMDB (subdir=False)")
    ap.add_argument("--out", required=True, help="output LMDB path")
    ap.add_argument("--mapping", required=True, help="oc20_data_mapping.pkl")
    ap.add_argument("--classes", default="0,1", help="OC20 classes to keep, comma-separated")
    ap.add_argument("--allowed", default=json.dumps(DEFAULT_ALLOWED),
                    help='adsorbate filter as JSON list of atomic-number lists, or "null"')
    ap.add_argument("--ref_lmdb", default=None,
                    help="LMDB to copy ref_ads_pos templates from (needed only if --src lacks ref_ads_pos)")
    ap.add_argument("--expect", type=int, default=None,
                    help="fail unless exactly this many entries are kept")
    a = ap.parse_args()

    classes = {int(c) for c in a.classes.split(",")}
    allowed = json.loads(a.allowed)
    allowed_set = None if allowed is None else {tuple(sorted(x)) for x in allowed}

    print(f"loading class mapping from {a.mapping} ...", flush=True)
    mapping = pickle.load(open(a.mapping, "rb"))
    class_of = {k: v["class"] for k, v in mapping.items()}
    sym_of = {k: v.get("ads_symbols") for k, v in mapping.items()}  # composition -> OC20 name audit
    del mapping

    templates = None  # loaded lazily: only the test_id split lacks ref_ads_pos
    kept, energies = [], []
    n_src = n_ads = n_backfilled = n_unmapped = 0
    by_class, by_ads, by_sym = Counter(), Counter(), Counter()

    env = lmdb.open(a.src, subdir=False, readonly=True, lock=False, readahead=False)
    with env.begin() as txn:
        for k, v in txn.cursor():
            if k == b"length":
                continue
            d = pickle.loads(v)
            n_src += 1
            ads = tuple(sorted(int(z) for z in np.asarray(d["ads_atomic_numbers"]).ravel()))
            if allowed_set is not None and ads not in allowed_set:
                continue
            n_ads += 1
            cls = class_of.get(f"random{d['sid']}")
            if cls is None:
                n_unmapped += 1
                continue
            if cls not in classes:
                continue
            if "ref_ads_pos" not in d:
                if templates is None:
                    assert a.ref_lmdb, f"{a.src} lacks ref_ads_pos: pass --ref_lmdb"
                    templates = load_ads_templates(a.ref_lmdb, scan=10**7)  # full scan; new adsorbates are rare
                ref = template_for(templates, d["ads_atomic_numbers"])
                assert ref is not None, f"no ref_ads_pos template for adsorbate {ads}"
                d["ref_ads_pos"] = ref
                n_backfilled += 1
            by_class[cls] += 1
            by_ads[ads] += 1
            by_sym[f"{ads} {sym_of.get('random%s' % d['sid'])}"] += 1
            if d.get("ref_energy") is not None and np.isfinite(d["ref_energy"]):
                energies.append(float(d["ref_energy"]))
            kept.append(d)
    env.close()

    print(f"{a.src}: {n_src} entries -> {n_ads} adsorbate-matched -> {len(kept)} kept "
          f"(classes {sorted(classes)}), backfilled ref_ads_pos: {n_backfilled}, "
          f"sid not in mapping: {n_unmapped}", flush=True)
    if a.expect is not None and len(kept) != a.expect:
        sys.exit(f"ERROR: expected {a.expect} kept entries, got {len(kept)}")

    write_lmdb(kept, a.out)
    e = np.asarray(energies)
    report = {
        "src": a.src, "classes": sorted(classes),
        "allowed_adsorbates": allowed,
        "n_src": n_src, "n_adsorbate_matched": n_ads, "n_kept": len(kept),
        "n_backfilled_ref_ads_pos": n_backfilled, "n_sid_unmapped": n_unmapped,
        "by_class": {str(k): v for k, v in sorted(by_class.items())},
        "by_adsorbate": {str(k): v for k, v in sorted(by_ads.items())},
        "by_adsorbate_symbol": dict(sorted(by_sym.items())),
        "energy_mean": float(e.mean()) if e.size else None,
        "energy_std": float(e.std()) if e.size else None,
        "energy_min": float(e.min()) if e.size else None,
        "energy_max": float(e.max()) if e.size else None,
    }
    _atomic_json(report, a.out + ".report.json")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
