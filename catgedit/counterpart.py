"""Swap the adsorbate of valid edited structures for its twin at the same site.

Walks structural_validity_results.json under --src and rewrites every valid CIF
into --dst with the twin adsorbate (O <-> OH, C <-> CH3):

  python -m catgedit.counterpart --src <tree>/O --dst <tree>/swapOH --to OH --target 0.51

- Path mapping (the adsorbate token is inferred from file names, so it is replaced):
    src/.../ads_O/E_Y/<sid>_O_adslab/<sid>_O_adslab_edited_3.cif
 -> dst/.../ads_OH/E_Y/<sid>_OH_adslab_fromO/<sid>_OH_adslab_fromO_edited_3.cif
  --target T replaces E_Y with E_<T>, the twin's target, which evaluate_edits
  parses for success. Without --target, E_Y is kept.
- O -> OH: adds H (tag 2) 0.97 A from O along the outward surface normal.
- C -> CH3: adds three H (C-H 1.09 A) tilted 70 deg from the outward normal at
  azimuths 0/120/240 deg (0 deg = a axis).
- OH -> O, CH3 -> C: removes the H atoms.
- Existing dst files are skipped (resume); provenance goes to dst/swap_manifest.json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from ase import Atom

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from catgedit.cif_utils import read_cif_with_tags, write_cif_with_tags  # noqa: E402
from src.models.loss.validation import _surface_normal_and_height  # noqa: E402

TWIN = {"O": "OH", "OH": "O", "C": "CH3", "CH3": "C"}
NEED = {"OH": ["O"], "O": ["H", "O"], "CH3": ["C"], "C": ["C", "H", "H", "H"]}  # sorted source adsorbate
OH_BOND = 0.97
CH_BOND, CH_TILT = 1.09, np.deg2rad(70.0)


def swap(atoms, to):
    tags = np.asarray(atoms.get_tags())
    ads = np.flatnonzero(tags == 2)
    sym = np.array(atoms.get_chemical_symbols())
    need = NEED[to]
    if sorted(sym[ads].tolist()) != need:
        raise ValueError(f"adsorbate {sorted(sym[ads].tolist())} != {need}")
    out = atoms.copy()
    if to in ("O", "C"):                          # remove the H atoms only
        del out[[int(i) for i in ads if sym[i] == "H"]]
        return out
    i = int(ads[0])
    n, _ = _surface_normal_and_height(atoms)
    if n is None:
        raise ValueError("degenerate cell")
    slab_center = atoms.positions[tags != 2].mean(axis=0)
    if np.dot(atoms.positions[i] - slab_center, n) < 0:
        n = -n
    if to == "OH":
        out.append(Atom("H", atoms.positions[i] + OH_BOND * n, tag=2))
        return out
    u = atoms.cell[0] - np.dot(atoms.cell[0], n) * n
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    for phi in np.deg2rad([0.0, 120.0, 240.0]):
        d = np.sin(CH_TILT) * (np.cos(phi) * u + np.sin(phi) * v) + np.cos(CH_TILT) * n
        out.append(Atom("H", atoms.positions[i] + CH_BOND * d, tag=2))
    return out


def map_path(rel, frm, to, target=None):
    """Map a src-relative path to dst (ads_ segment, stem dir, file name, optional E_ label)."""
    parts = list(rel.parts)
    parts = [f"ads_{to}" if p == f"ads_{frm}" else p for p in parts]
    if target is not None:
        if not parts[-3].startswith("E_"):
            raise ValueError(f"no E_ dir above the stem dir: {rel}")
        parts[-3] = "E_" + str(target).replace(".", "p").replace("-", "n")   # same label as the sweep
    stem_dir = parts[-2]
    toks = stem_dir.split("_")
    if frm not in toks:
        raise ValueError(f"stem dir has no '{frm}' token: {stem_dir}")
    toks[toks.index(frm)] = to           # first adsorbate token only (`_O_adslab` or a trailing `_O`)
    new_dir = "_".join(toks) + f"_from{frm}"
    parts[-2] = new_dir
    parts[-1] = parts[-1].replace(stem_dir, new_dir, 1)
    return Path(*parts)


def main():
    p = argparse.ArgumentParser(description="Swap the adsorbate of valid edited structures for its twin.")
    p.add_argument("--src", required=True)
    p.add_argument("--dst", required=True)
    p.add_argument("--to", choices=sorted(TWIN), required=True)
    p.add_argument("--target", default=None,
                   help="twin adsorbate target, the same string the sweep uses in E_<label> (e.g. 0.51, -2.6070)")
    a = p.parse_args()
    src, dst = Path(a.src), Path(a.dst)
    frm = TWIN[a.to]

    manifest, skipped, n_new, n_exist = [], [], 0, 0
    for rf in sorted(src.rglob("structural_validity_results.json")):
        for r in json.load(open(rf)):
            if not r.get("is_valid"):
                continue
            s_cif = rf.parent / r["path"]
            rel = s_cif.relative_to(src)
            try:
                d_rel = map_path(rel, frm, a.to, a.target)
            except ValueError as e:
                skipped.append({"source": str(rel), "reason": str(e)})
                continue
            d_cif = dst / d_rel
            if d_cif.exists():
                n_exist += 1
            else:
                try:
                    out = swap(read_cif_with_tags(s_cif), a.to)
                except Exception as e:  # noqa: BLE001
                    skipped.append({"source": str(rel), "reason": str(e)})
                    continue
                d_cif.parent.mkdir(parents=True, exist_ok=True)
                write_cif_with_tags(out, d_cif)
                n_new += 1
            manifest.append({"path": str(d_rel), "source": str(rel),
                             "direction": f"{frm}->{a.to}", "pair_key": s_cif.stem})
    dst.mkdir(parents=True, exist_ok=True)
    json.dump({"src": str(src), "to": a.to, "target": a.target, "n": len(manifest), "skipped": skipped,
               "entries": manifest}, open(dst / "swap_manifest.json", "w"), indent=1)
    print(f"[swap {frm}->{a.to}] {len(manifest)} structures ({n_new} new, {n_exist} existed), "
          f"{len(skipped)} skipped -> {dst}")


if __name__ == "__main__":
    main()
