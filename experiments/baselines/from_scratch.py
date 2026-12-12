#!/usr/bin/env python3
"""From-scratch baseline of Fig. 2 and Fig. 3 (Methods "Baselines"): the CatGEdit checkpoint, energy condition, guidance scale and
particle guidance of each task, but de novo sampling instead of editing an input structure.

  host-fixed  per sample, N primitive-slab atoms are drawn from the checkpoint's atom-count histogram and k = floor(0.6667 N + 0.5)
              of them (= the unedited lower 2/3 of a CatGEdit input) have their ELEMENT fixed to the host from t = 0
              (flow.host_element_prompt; host split = the input slab's host counts, largest remainder, ties rotated per sample).
              The model generates the free 1/3 elements and every position, the lattice, supercell and adsorbate placement.
  CFG         on the element channel only (cfg_skip = supercell, lattice, scaling, coords, ads), gs 10; PG alpha 30, presence,
              sigma 1; 120 steps -- all from the task's CatGEdit config (tasks.config / adsorbate_transfer/configs/<ads>.yaml)
  batch       Fig. 2: 100 accepted per task and seed; Fig. 3: 50 per input and seed (seeds 777 / 778 / 779 via DENOVO_SEED).
              Accepted = the sample contains every host element (sanity check); an accepted sample that does not assemble stays
              in the denominator as invalid.
  adsorbate   identity and internal geometry from the task's input CIF
    python experiments/baselines/from_scratch.py gen <out> Ni:O NiPt:O ...       # GPU (loads CATGEDIT_CKPT); Fig. 3 specs from `exp2specs <ads>`
    python experiments/baselines/from_scratch.py score <out> <report.json>       # CPU, after validation + E_ads (run_from_scratch.sh)
    python experiments/baselines/from_scratch.py exp2specs <ads>                 # the 30 Fig. 3 inputs of one adsorbate as specs
    python experiments/baselines/from_scratch.py selftest                        # CPU, no model (fake sampler)
Output: <out>/<sys>/gs_10p0__denovo/ads_<A>/E_<t>/<stem>/<stem>_denovo_<k>.cif + <out>/<sys>/gs_10p0__denovo/denovo_manifest.json
"""
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO), str(HERE), str(REPO / "experiments/editing_benchmark")]
import tasks as G                                      # noqa: E402
import random_substitution as RM                                   # noqa: E402

COND = "gs_10p0__denovo"
STEPS, SEED, MAX_ATTEMPTS, FIX_FRAC = 120, 777, 2000, 0.6667
CFG_SKIP = ("supercell", "lattice", "scaling", "coords", "ads")


def exp2_specs(ads):
    """the Fig. 3 inputs of one adsorbate: 'exp2:<ads>:<stem>' (absolute target) or 'exp2:<ads>:<stem>:m|p' (E0 -/+ 0.5)"""
    sfx = {"abs": "", "m0p5": ":m", "p0p5": ":p"}[RM.FIG3_SIGN[ads]]
    return [f"exp2:{ads}:{stem}{sfx}" for stem in RM.fig3_inputs(ads)]


def cell(spec):
    """'NiPt:O' (Fig. 2) or 'exp2:O:<stem>[:m|p]' (Fig. 3) -> dict(host, ads, sys, stem, cif, e0, target, elabel, required Z,
    host_z (majority slab element), host_split {Z: count}, cfg, batch)"""
    import yaml
    from ase.data import atomic_numbers, chemical_symbols
    from catgedit.cif_utils import read_cif_with_tags
    if spec.startswith("exp2:"):
        _, a, stem, *pm = spec.split(":")
        rec = RM.fig3_inputs(a)[stem]
        cif = RM.FIG3_INP / a / rec["cif_file"]
        at = read_cif_with_tags(str(cif))
        slab_z = [int(z) for z, t in zip(at.numbers, at.get_tags()) if t != 2]
        required = sorted(set(slab_z))
        cfg = yaml.safe_load(open(REPO / "experiments/adsorbate_transfer/configs" / f"{a}.yaml"))
        cfg["input"].update(n_slab=rec["n_slab"], n_vac=rec["n_vac"])
        e0 = rec["e_ads"]
        t = RM.FIG3_ABS[a] if not pm else round(e0 + (0.5 if pm == ["p"] else -0.5), 4)
        host, sysn, batch = "".join(chemical_symbols[z] for z in required), f"{a}/{stem}" + (f"_{pm[0]}" if pm else ""), 50
    else:
        from ase.io import read
        h, a = spec.split(":")
        sign, = [s for hh, aa, s in G.CELLS if (hh, aa) == (h, a)]
        _, stem, cif, e0 = G.inp(h, a)
        at = read(cif)
        slab_z = [int(z) for z, s in zip(at.numbers, at.get_chemical_symbols()) if s not in G.ADS_ELEMENTS[a]]
        required = sorted(atomic_numbers[s] for s in re.findall(r"[A-Z][a-z]?", h))
        cfg = yaml.safe_load(open(G.config(h, a)))
        host, sysn, t, batch = h, G.sysname(h, a), G.target(h, a, sign), 100
    return dict(host=host, ads=a, sys=sysn, stem=stem, cif=str(cif), e0=e0, target=t, batch=batch,
                elabel="E_" + str(t).replace(".", "p").replace("-", "n"), required=required,
                host_z=int(np.bincount(slab_z).argmax()), host_split={z: slab_z.count(z) for z in required}, cfg=cfg)


def has_required(z_row, mask_row, required):
    return set(required) <= set(np.asarray(z_row)[np.asarray(mask_row, bool)].tolist())


def fake_sampler(feats, n, elem_fix):
    """selftest stand-in for the model: the input itself n times, every 2nd sample unary, the fixed prompt tokens written over
    the elements (what sample() guarantees)"""
    from src.module.flow import host_element_prompt
    o = {k: feats[k].repeat_interleave(n, 0) for k in ("prim_slab_cart_coords", "lattice", "supercell_matrix", "scaling_factor")}
    el = feats["ref_prim_slab_element"].repeat_interleave(n, 0).clone()
    el[1::2] = el[0, 0]
    pm = feats["prim_slab_atom_pad_mask"].bool().repeat_interleave(n, 0)
    p = host_element_prompt(pm.sum(1).tolist(), pm.shape[1], **elem_fix)
    return {"sampled_elem_prompt": p, "sampled_prim_slab_coords": o["prim_slab_cart_coords"], "sampled_lattice": o["lattice"],
            "sampled_supercell_matrix": o["supercell_matrix"], "sampled_scaling_factor": o["scaling_factor"],
            "sampled_ads_coords": (feats["ads_center"].unsqueeze(1) + feats["ads_rel_pos"]).repeat_interleave(n, 0),
            "sampled_prim_slab_element": el.where(p <= 0, p), "sampled_prim_slab_atom_mask": pm,
            "sampled_ads_atom_mask": feats["ads_atom_pad_mask"].repeat_interleave(n, 0)}


def gen(out, specs, dry=False, seed=SEED, batch=None, n_accept=None, max_attempts=MAX_ATTEMPTS):
    import torch
    from ase.data import chemical_symbols
    from scripts.sampling.assemble import assemble
    from catgedit.cif_utils import cif_to_factorized, write_cif_with_tags
    dev = torch.device("cpu" if dry else "cuda")
    model, ckpt = None, os.environ.get("CATGEDIT_CKPT", "")
    if not dry:
        from scripts.sampling.save_samples import load_model
        model = load_model(ckpt, "cuda")
        assert model.dng, "de novo needs a dng checkpoint"
    npy = lambda x: x.detach().cpu().numpy()
    for spec in specs:
        c = cell(spec)
        nb, na = batch or c["batch"], n_accept or c["batch"]
        root = Path(out) / c["sys"] / COND
        d = root / f"ads_{c['ads']}" / c["elabel"] / c["stem"]
        man = root / "denovo_manifest.json"
        if man.exists():
            print(f"[denovo] {spec}: done already ({man})", flush=True)
            continue
        if d.exists():
            raise SystemExit(f"[denovo] {d} exists without a manifest (crashed run?) -- remove it by hand, never overwritten")
        d.mkdir(parents=True)
        e, s = c["cfg"]["edit"], c["cfg"]["sweep"]
        gs = float(s["guidance_scales"][0])
        pg = dict(pg_alpha=float(e["pg_alpha"]), pg_sigma=float(e["pg_sigma"]), pg_feature=e["pg_feature"], pg_host_z=c["host_z"],
                  cfg_skip=CFG_SKIP)                    # pg rides into flow.sample() as kwargs
        elem_fix = dict(frac=FIX_FRAC, host=c["host_split"])
        feats = cif_to_factorized(c["cif"], n_slab=c["cfg"]["input"]["n_slab"], n_vac=c["cfg"]["input"]["n_vac"],
                                  device=dev, factorization="tight")
        feats["ref_energy"] = torch.tensor([c["target"]], dtype=torch.float, device=dev)
        feats["ref_energy_mask"] = torch.tensor([True], device=dev)
        torch.manual_seed(seed)
        np.random.seed(seed)                                  # the forward draws the atom counts with np.random
        print(f"[denovo] {spec}: target {c['target']} (E0 {c['e0']:.3f}), gs {gs}, {pg}, batch {nb} -> {d}", flush=True)
        recs, rounds = [], []
        n_sampled = n_req = 0
        t_start = time.time()
        while len(recs) < na and n_sampled < max_attempts:
            t1 = time.time()
            if dry:
                o = fake_sampler(feats, nb, elem_fix)
            else:
                with torch.no_grad():
                    o = model(feats, num_sampling_steps=STEPS, multiplicity_flow_sample=nb, guidance_scale=gs, pg=pg, elem_fix=elem_fix)
            el, pm, am = npy(o["sampled_prim_slab_element"]), npy(o["sampled_prim_slab_atom_mask"]), npy(o["sampled_ads_atom_mask"])
            fx = npy(o["sampled_elem_prompt"])
            ads_el = npy(feats["ref_ads_element"])[0]
            n_ok = 0
            for i in range(el.shape[0]):
                if not has_required(el[i], pm[i], c["required"]):
                    continue
                n_ok += 1
                if len(recs) >= na:
                    continue
                k = len(recs)
                rec = dict(k=k, round=len(rounds), n_prim=int(pm[i].sum()),
                           prim_comp=dict(Counter(chemical_symbols[z] for z in el[i][pm[i].astype(bool)])),
                           n_fixed=int((fx[i] > 0).sum()), fixed=dict(Counter(chemical_symbols[z] for z in fx[i] if z > 0)))
                try:
                    system, _ = assemble(
                        generated_prim_slab_coords=npy(o["sampled_prim_slab_coords"])[i], generated_ads_coords=npy(o["sampled_ads_coords"])[i],
                        generated_lattice=npy(o["sampled_lattice"])[i], generated_supercell_matrix=npy(o["sampled_supercell_matrix"])[i].reshape(3, 3),
                        generated_scaling_factor=float(npy(o["sampled_scaling_factor"])[i]), prim_slab_atom_types=el[i],
                        ads_atom_types=ads_el, prim_slab_atom_mask=pm[i], ads_atom_mask=am[i], strict=True)
                except Exception as ex:                       # stays accepted (denominator) as invalid
                    rec["assemble_error"] = str(ex)
                    recs.append(rec)
                    continue
                rec["file"] = f"{c['stem']}_denovo_{k}.cif"
                write_cif_with_tags(system, d / rec["file"])
                recs.append(rec)
            n_sampled += el.shape[0]
            n_req += n_ok
            rounds.append(dict(sampled=int(el.shape[0]), with_required=n_ok, seconds=round(time.time() - t1, 1)))
            print(f"[denovo] {spec} round {len(rounds)}: required {n_ok}/{el.shape[0]}, accepted {len(recs)}/{na}", flush=True)
        res = dict(cell=spec, host=c["host"], ads=c["ads"], sys=c["sys"], stem=c["stem"], input_cif=str(Path(c["cif"]).relative_to(REPO)),
                   e0=c["e0"], target=c["target"], elabel=c["elabel"], required_z=c["required"], ckpt=Path(ckpt).name,
                   guidance_scale=gs, pg=pg, elem_fix=elem_fix, steps=STEPS, seed=seed, batch=nb, n_accept=na,
                   max_attempts=max_attempts, dry_run=dry, n_sampled=n_sampled, n_with_required=n_req,
                   acceptance_rate=round(n_req / n_sampled, 4) if n_sampled else None, n_accepted=len(recs),
                   reached=len(recs) >= na, n_assemble_failed=sum("assemble_error" in r for r in recs),
                   seconds=round(time.time() - t_start, 1), rounds=rounds, records=recs)
        man.write_text(json.dumps(res, indent=1))
        print(f"[denovo] {spec}: accepted {len(recs)}, assemble failed {res['n_assemble_failed']} -> {man}", flush=True)


def manifests(out):
    return [json.loads(p.read_text()) for p in sorted(Path(out).rglob(f"{COND}/denovo_manifest.json"))]


def series_key(m):
    return f"{m['host']}_{m['ads']}|denovo|{m['sys']}|{m['stem']}|{m['elabel']}"


def runs(out):
    """scoring series: one per task (Fig. 2) or input (Fig. 3)"""
    r = {series_key(m): [str((Path(out) / m["sys"]).resolve()), m["host"], m["target"], m["ads"],
                         f"ads_{m['ads']}/{m['elabel']}/{m['stem']}/"] for m in manifests(out)}
    assert r, f"no manifests under {out}"
    return r


def score(out, report):
    """hit counts per task over the accepted batch (n_accepted = denominator): scoring -> <out>/scoring.json, then
    one row per series in `report` (n_hit, hit_per100, validity / convergence counts, acceptance, settings)"""
    from catgedit import scoring as SG
    SG.score(runs(out), [[0.0, COND]], Path(out) / "scoring.json")
    cond = json.loads((Path(out) / "scoring.json").read_text())["conditions"]
    res = {}
    for m in manifests(out):
        key, n = series_key(m), m["n_accepted"]
        rows = [r for rf in (Path(out) / m["sys"] / COND).rglob("structural_validity_results.json")
                if not {"relaxed", "success"} & set(rf.relative_to(Path(out)).parts) for r in json.loads(rf.read_text())]
        c = cond[f"{key}|t0{0.0}"]
        res[key] = dict(cell=m["cell"], target=m["target"], e0=m["e0"], n_sampled=m["n_sampled"], acceptance_rate=m["acceptance_rate"],
                        n_accepted=n, reached=m["reached"], n_assemble_failed=m["n_assemble_failed"], n_cif=len(rows),
                        n_valid=sum(bool(r.get("is_valid")) for r in rows), n_eads=sum(r.get("e_ads") is not None for r in rows),
                        n_converged=sum(bool(r.get("converged_adslab") and r.get("converged_slab")) for r in rows),
                        n_hit_raw=c["n_hit_raw"], n_buried=c["n_buried_relaxed"], n_disconnected=c["n_disconnected_relaxed"],
                        n_hit=c["n_hit"], hit_per100=round(100 * c["n_hit"] / n, 2) if n else None,
                        settings={k: m.get(k) for k in ("ckpt", "guidance_scale", "pg", "elem_fix", "steps", "seed", "batch")})
        print(f"[denovo] {m['cell']:8s} accepted {n}: valid {res[key]['n_valid']}, hit {c['n_hit']}", flush=True)
    Path(report).parent.mkdir(parents=True, exist_ok=True)
    Path(report).write_text(json.dumps(res, indent=1))
    print(f"[denovo] -> {report}")


def selftest():
    """CPU: task definitions, gen with the fake sampler (host-fixed prompt, filter, assembly, CIFs, manifest), validation, runs"""
    import subprocess
    import tempfile
    import torch
    torch.set_num_threads(1)
    assert has_required([28, 78, 28, 0], [1, 1, 1, 0], [28, 78]) and not has_required([28, 28, 78], [1, 1, 0], [28, 78])
    for spec, t, req in (("Ni:O", 1.67, [28]), ("NiPt:O", 1.67, [28, 78]), ("Ni:CH3", None, [28]), ("NiCu:OH", 0.51, [28, 29])):
        c = cell(spec)
        assert c["required"] == req and c["host_z"] == 28 and (t is None or c["target"] == t), (spec, c["target"])
        assert c["cfg"]["edit"]["pg_alpha"] == 30.0 and c["cfg"]["sweep"]["guidance_scales"] == [10.0], spec
    c = cell("Ni:CH3")
    assert abs(c["target"] - (c["e0"] - 0.5)) < 1e-3 and c["elabel"].startswith("E_n"), c["target"]
    assert len(exp2_specs("CH3")) == 30 and exp2_specs("CH3")[0].endswith(":m") and cell(exp2_specs("O")[0])["batch"] == 50
    with tempfile.TemporaryDirectory() as tmp:
        gen(tmp, ["NiPt:O"], dry=True, batch=4, n_accept=3, max_attempts=8)
        m = manifests(tmp)[0]
        assert m["n_sampled"] == 4 and m["n_with_required"] == 4 and m["n_accepted"] == 3, m    # the prompt holds both hosts
        assert m["elem_fix"] == {"frac": 0.6667, "host": {"28": 36, "78": 36}}, m["elem_fix"]
        r0 = m["records"][0]
        k = int(0.6667 * r0["n_prim"] + 0.5)
        assert r0["n_fixed"] == k and r0["fixed"] == {"Ni": k // 2, "Pt": k - k // 2}, r0
        gen(tmp, ["NiPt:O"], dry=True)                          # manifest present -> skipped
        base = Path(tmp) / "nipt111_O" / COND
        subprocess.run([sys.executable, str(REPO / "catgedit/validate.py"), str(base)], check=True,
                       env={**os.environ, "PYTHONPATH": str(REPO)}, stdout=subprocess.DEVNULL)
        rows = json.loads(next(base.rglob("structural_validity_results.json")).read_text())
        assert len(rows) == 3, rows
        assert list(runs(tmp)) == ["NiPt_O|denovo|nipt111_O|NiPt111_O_fccNi2Pt|E_1p67"]
    print("[denovo] selftest ok")


if __name__ == "__main__":
    cmd, args = (sys.argv[1:2] or [""])[0], sys.argv[2:]
    if cmd == "gen" and len(args) > 1:
        gen(args[0], args[1:], seed=int(os.environ.get("DENOVO_SEED", SEED)))
    elif cmd == "score" and len(args) == 2:
        score(*args)
    elif cmd == "exp2specs" and len(args) == 1:
        print(" ".join(exp2_specs(args[0])))
    elif cmd == "selftest":
        selftest()
    else:
        sys.exit(__doc__)
