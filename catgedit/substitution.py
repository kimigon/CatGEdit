#!/usr/bin/env python3
"""Substitutional doping of an adslab CIF and the UMA evaluation of the doped structures (Random, GA and CatGEdit+Random
baselines of Fig. 2 / Fig. 3; Methods "Baselines").

Only the element symbol of chosen slab atoms changes: positions, tags (``_atom_site_description``), the cell and every other
line are kept byte for byte, so the output feeds catgedit/validate.py -> evaluate_edits.py directly.
Site pool = the slab atoms in the top 1/3 of the slab thickness (= CatGEdit's top:1/3 edit mask on the Fig. 2 inputs).
    python -m catgedit.substitution selftest
"""
import math
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter, OrderedDict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ATOM_LOOP_PREFIX = "_atom_site_"
ELEMENTS = frozenset("""
H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn
Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La
Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po
At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr
""".split())


class AdslabCif:
    """The atom_site loop of a CIF, kept as source lines plus parsed fields."""

    def __init__(self, path):
        self.path = Path(path)
        self.lines = self.path.read_text().splitlines()
        self.headers, self.atom_rows = self._parse_atom_loop()

    def _parse_atom_loop(self):
        headers, first_data = [], None
        for i, line in enumerate(self.lines):
            s = line.strip()
            if s.startswith(ATOM_LOOP_PREFIX):
                if first_data is not None:
                    break
                headers.append(s)
            elif headers and s and not s.startswith("_") and not s.startswith("loop_"):
                first_data = i
                break
        if not headers or first_data is None:
            raise ValueError(f"{self.path}: no _atom_site_ loop found")
        rows = []
        for i in range(first_data, len(self.lines)):
            s = self.lines[i].strip()
            if not s or s.startswith(("_", "loop_", "#", "data_")):
                break
            fields = s.split()
            if len(fields) != len(headers):
                break
            rows.append({"line": i, "fields": fields})
        if not rows:
            raise ValueError(f"{self.path}: atom loop has no data rows")
        return headers, rows

    def _col(self, name):
        key = ATOM_LOOP_PREFIX + name
        return self.headers.index(key) if key in self.headers else None

    def symbols(self):
        return [r["fields"][self._col("type_symbol")] for r in self.atom_rows]

    def descriptions(self):
        """surface / subsurface / adsorbate per atom, or None if the CIF is untagged"""
        c = self._col("description")
        return [r["fields"][c] for r in self.atom_rows] if c is not None else None

    def fract_z(self):
        return [float(r["fields"][self._col("fract_z")]) for r in self.atom_rows]

    def labels(self):
        c = self._col("label")
        return [r["fields"][c] for r in self.atom_rows] if c is not None else None

    def cell(self):
        """3x3 cell vectors from the _cell_length_* / _cell_angle_* header"""
        v = {}
        for line in self.lines:
            parts = line.split()
            if len(parts) == 2 and parts[0].startswith(("_cell_length_", "_cell_angle_")):
                v[parts[0]] = float(parts[1])
        a, b, c = (v["_cell_length_" + x] for x in "abc")
        al, be, ga = (math.radians(v["_cell_angle_" + x]) for x in ("alpha", "beta", "gamma"))
        cx = c * math.cos(be)
        cy = c * (math.cos(al) - math.cos(be) * math.cos(ga)) / math.sin(ga)
        return [[a, 0.0, 0.0], [b * math.cos(ga), b * math.sin(ga), 0.0], [cx, cy, math.sqrt(max(c * c - cx * cx - cy * cy, 0.0))]]

    def cartesian(self):
        cell = self.cell()
        fx = [float(r["fields"][self._col("fract_x")]) for r in self.atom_rows]
        fy = [float(r["fields"][self._col("fract_y")]) for r in self.atom_rows]
        return [[sum(f[i] * cell[i][d] for i in range(3)) for d in range(3)] for f in zip(fx, fy, self.fract_z())]


def classify_atoms(cif, layer_tol=0.02):
    """(is_adsorbate, layers): adsorbate from the description column (untagged CIFs: light elements above the top slab atom);
    layers = slab atom indices grouped by fract_z, topmost first"""
    zs, syms, desc = cif.fract_z(), cif.symbols(), cif.descriptions()
    if desc is not None:
        is_ads = [d == "adsorbate" for d in desc]
    else:
        light = {"H", "C", "N", "O", "S", "F", "Cl"}
        slab_zmax = max((z for z, s in zip(zs, syms) if s not in light), default=max(zs))
        is_ads = [s in light and z > slab_zmax - layer_tol for z, s in zip(zs, syms)]
    layers = []
    for i in sorted((i for i, a in enumerate(is_ads) if not a), key=lambda i: -zs[i]):
        if layers and abs(zs[layers[-1][0]] - zs[i]) <= layer_tol:
            layers[-1].append(i)
        else:
            layers.append([i])
    return is_ads, layers


def candidate_sites_top_frac(cif, is_ads, frac=1.0 / 3.0):
    """slab atoms (all elements) within the top `frac` of the slab's z extent, sorted indices"""
    cart = cif.cartesian()
    slab = [i for i, a in enumerate(is_ads) if not a]
    zs = [cart[i][2] for i in slab]
    cut = max(zs) - frac * (max(zs) - min(zs))
    return sorted(i for i in slab if cart[i][2] >= cut - 1e-9)


def _replace_field(line, col, new_value):
    """replace whitespace-separated field `col`, padding so later columns do not shift"""
    pos, idx, out = 0, 0, []
    for m in re.finditer(r"(\s*)(\S+)", line):
        if idx == col:
            gap, old = m.group(1), m.group(2)
            out.append(line[pos:m.start()] + gap + new_value)
            out.append(" " * max(0, len(old) - len(new_value)))
            pos = m.end()
        idx += 1
    out.append(line[pos:])
    return "".join(out)


def _update_formula_headers(lines, symbols):
    """refresh _chemical_formula_sum / _structural to the doped composition"""
    counts = OrderedDict()
    for s in symbols:
        counts[s] = counts.get(s, 0) + 1
    formula_sum = " ".join(f"{s}{n}" for s, n in counts.items())
    structural = "".join(f"{s}{n if n > 1 else ''}" for s, n in counts.items())
    out = []
    for line in lines:
        s = line.strip()
        if s.startswith("_chemical_formula_sum"):
            out.append(f'_chemical_formula_sum              "{formula_sum}"')
        elif s.startswith("_chemical_formula_structural"):
            out.append(f"_chemical_formula_structural       {structural}")
        else:
            out.append(line)
    return out


def write_doped_cif(cif, assignment, out_path):
    """copy of the CIF with `assignment` ({atom index: element}) substituted; labels continue per element (Au10, Au11, Pd10)"""
    lines = list(cif.lines)
    sym_col, label_col = cif._col("type_symbol"), cif._col("label")
    used = {re.match(r"([A-Za-z]+)(\d*)", l).groups() for l in cif.labels() or []}
    next_idx = {el: 1 + max([int(num) for sym, num in used if sym == el and num] or [0]) for el in set(assignment.values())}
    new_symbols = list(cif.symbols())
    for i in sorted(assignment):
        el, row = assignment[i], cif.atom_rows[i]
        line = _replace_field(lines[row["line"]], sym_col, el)
        if label_col is not None:
            line = _replace_field(line, label_col, f"{el}{next_idx[el]}")
            next_idx[el] += 1
        lines[row["line"]] = line
        new_symbols[i] = el
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(_update_formula_headers(lines, new_symbols)) + "\n")


def target_segment(target_energy):
    """0.5 -> 'E_0p5', -0.5 -> 'E_n0p5' (the path convention evaluate_edits parses)"""
    return "E_" + ("n" if target_energy < 0 else "") + f"{abs(target_energy):g}".replace(".", "p")


def composition_label(assignment):
    """{i: 'Au', j: 'Au', k: 'Pd'} -> 'Au2Pd1'"""
    counts = Counter(assignment.values())
    return "".join(f"{el}{counts[el]}" for el in sorted(counts))


def random_assignment(candidates, cap, rng, element_pool, max_species=3):
    """the Random arm's draw: n_dope ~ U[1, cap] sites, 1..max_species species, each site one of them"""
    n_dope = rng.randint(1, cap)
    k = rng.randint(1, min(max_species, len(element_pool)))
    els = rng.sample(list(element_pool), k)
    sites = rng.sample(list(candidates), n_dope)
    return {i: rng.choice(els) for i in sites}


def dope_assignments(cif_path, assignments, output_dir, target_energy=None, file_tag=None):
    """one CIF per {site index: element} -> <output_dir>/<composition>[/E_<target>]/<stem>_<composition>[_<tag>]_s<j>.cif;
    returns the written paths in input order"""
    cif = AdslabCif(cif_path)
    is_ads, _ = classify_atoms(cif)
    pool = set(candidate_sites_top_frac(cif, is_ads))
    stem, tag = Path(cif_path).stem, f"_{file_tag}" if file_tag else ""
    out = []
    for j, a in enumerate(assignments):
        assert a and set(a) <= pool and set(a.values()) <= ELEMENTS, f"{stem}: assignment {j} outside the top-1/3 pool: {a}"
        comp = composition_label(a)
        d = Path(output_dir) / comp / (target_segment(target_energy) if target_energy is not None else "")
        out.append(d / f"{stem}_{comp}{tag}_s{j}.cif")
        write_doped_cif(cif, a, out[-1])
    return out


def eval_round(round_dir, workers=None):
    """catgedit.validate over the tree, then UMA E_ads (uma-s-1p1, adsorbate kept at its site, fmax 0.05, 500 steps) sharded
    over `workers` processes (EVAL_WORKERS, default 2); evaluate_edits skips computed structures, so a rerun resumes"""
    py = os.environ.get("PYTHON", "python")
    workers = workers or int(os.environ.get("EVAL_WORKERS", 2))
    env = {**os.environ, "PYTHONPATH": str(REPO), "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
           "NUMEXPR_NUM_THREADS": "1", "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE", "1"),
           "TRANSFORMERS_OFFLINE": os.environ.get("TRANSFORMERS_OFFLINE", "1")}
    log = open(Path(round_dir) / "eads.log", "a")
    subprocess.run([py, str(REPO / "catgedit/validate.py"), str(round_dir)], cwd=REPO, env=env, check=True,
                   text=True, capture_output=True)
    base = [py, str(REPO / "catgedit/evaluate_edits.py")]
    tail = ["--device", "cuda", "--model", "uma-s-1p1", "--fmax", "0.05", "--max_steps", "500", "--tolerance", "0.3"]
    dirs = sorted(p.parent for p in Path(round_dir).rglob("structural_validity_results.json"))
    procs = []
    for shard in ([dirs[i::workers] for i in range(workers)] if workers > 1 and len(dirs) > 1 else []):
        if shard:                    # one process per shard; each reloads the model per directory, the shards run concurrently
            script = "; ".join(f"subprocess.run({base + [str(d)] + tail!r}, check=False)" for d in shard)
            procs.append(subprocess.Popen([sys.executable, "-c", f"import subprocess; {script}"], cwd=REPO, env=env,
                                          stdout=log, stderr=subprocess.STDOUT))
    for p in procs:
        p.wait()
    # whole tree in one call: computes everything when not sharded, else only writes the round's e_ads.json
    subprocess.run(base + [str(round_dir)] + tail, cwd=REPO, env=env, check=False, stdout=log, stderr=subprocess.STDOUT)


_TEST_CIF = """data_image0
_chemical_formula_structural       Ni9OH
_chemical_formula_sum              "Ni9 O1 H1"
_cell_length_a       5.0
_cell_length_b       5.0
_cell_length_c       20.0
_cell_angle_alpha    90.0
_cell_angle_beta     90.0
_cell_angle_gamma    90.0

loop_
  _atom_site_type_symbol
  _atom_site_label
  _atom_site_symmetry_multiplicity
  _atom_site_fract_x
  _atom_site_fract_y
  _atom_site_fract_z
  _atom_site_occupancy
  _atom_site_description
  Ni  Ni1       1.0  0.0  0.0  0.20  1.0000  subsurface
  Ni  Ni2       1.0  0.5  0.0  0.20  1.0000  subsurface
  Ni  Ni3       1.0  0.0  0.5  0.20  1.0000  subsurface
  Ni  Ni4       1.0  0.0  0.0  0.30  1.0000  subsurface
  Ni  Ni5       1.0  0.5  0.0  0.30  1.0000  subsurface
  Ni  Ni6       1.0  0.0  0.5  0.30  1.0000  subsurface
  Ni  Ni7       1.0  0.0  0.0  0.40  1.0000  surface
  Ni  Ni8       1.0  0.5  0.0  0.40  1.0000  surface
  Ni  Ni9       1.0  0.0  0.5  0.40  1.0000  surface
  O   O1        1.0  0.0  0.0  0.45  1.0000  adsorbate
  H   H1        1.0  0.0  0.0  0.50  1.0000  adsorbate
"""


def selftest():
    import random
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "test_adslab.cif"
        src.write_text(_TEST_CIF)
        c = AdslabCif(src)
        is_ads, layers = classify_atoms(c)
        assert is_ads == [False] * 9 + [True] * 2 and [len(l) for l in layers] == [3, 3, 3]
        pool = candidate_sites_top_frac(c, is_ads)
        assert pool == [6, 7, 8], pool
        out = dope_assignments(src, [{6: "Au", 7: "Pd"}, {6: "Au", 7: "Au", 8: "Au"}], Path(tmp) / "mix", 0.51, "r2")
        assert [p.relative_to(Path(tmp) / "mix").as_posix() for p in out] == [
            "Au1Pd1/E_0p51/test_adslab_Au1Pd1_r2_s0.cif", "Au3/E_0p51/test_adslab_Au3_r2_s1.cif"], out
        d = AdslabCif(out[0])
        assert d.symbols()[6:] == ["Au", "Pd", "Ni", "O", "H"] and d.descriptions() == c.descriptions()
        assert len(set(d.labels())) == 11 and '"Ni7 Au1 Pd1 O1 H1"' in out[0].read_text()
        new, old = out[0].read_text().splitlines(), _TEST_CIF.splitlines()
        for i, row in enumerate(d.atom_rows):          # geometry untouched; only symbol / label of the doped lines change
            n, o = new[row["line"]], old[row["line"]]
            assert n.split()[2:] == o.split()[2:] if i in (6, 7) else n == o, (n, o)
        try:
            dope_assignments(src, [{0: "Au"}], Path(tmp) / "bad")
            raise SystemExit("a site outside the pool was accepted")
        except AssertionError:
            pass
        a = [random_assignment(pool, 3, random.Random("x"), ["Cu", "Pd", "Au"]) for _ in range(2)]
        assert a[0] == a[1] and set(a[0]) <= set(pool)
    print("[substitution] selftest ok")


if __name__ == "__main__":
    if sys.argv[1:] == ["selftest"]:
        selftest()
    else:
        sys.exit(__doc__)
