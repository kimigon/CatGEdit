#!/bin/bash
# FlowEdit sweep for one YAML config: queue every (input CIF x target x gs x t0) edit into one manifest,
# run catgedit/edit.py once, then structural validation and, if energy_eval.enabled, UMA E_ads.
# Helper called by experiments/submit_edits.sh and scripts/edit_chain.sh (inside the catgedit env):
#   CATGEDIT_CKPT=<ckpt> OUTPUT_BASE=<dir> bash scripts/edit_sweep.sh <config.yaml>
# An env var named in KEYS below overrides that config key. Re-running resumes (.edit_done markers).
set -euo pipefail
CONFIG_YAML="${1:?usage: edit_sweep.sh <config.yaml>}"
PY="${PYTHON:-python}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

EXPORTS=$("$PY" - "$CONFIG_YAML" <<'PY'
import os, shlex, sys, yaml
cfg = yaml.safe_load(open(sys.argv[1])) or {}
KEYS = {  # env var -> config key
    "CIF_DIR": "input.cif_dir", "ADS_ELEMENTS": "input.ads_elements", "N_SLAB": "input.n_slab", "N_VAC": "input.n_vac",
    "RELAX_OUTPUT_DIR": "relax.output_dir", "RELAX_OUTPUT_GROUP": "relax.output_group",
    "TARGET_ENERGIES_BY_ADSORBATE": "sweep.target_energies_by_adsorbate", "GUIDANCE_SCALES": "sweep.guidance_scales",
    "T0_NUMSTEPS_PAIRS": "edit.t0_numsteps_pairs", "SOURCE_GUIDANCE_SCALE": "edit.source_guidance_scale",
    "ELEM_SOURCE_CONTRAST_W": "edit.elem_source_contrast_w", "GEOM_GUIDANCE_SCALE": "edit.geom_guidance_scale",
    "ELEM_RESTRICT": "edit.elem_restrict", "ELEM_BIAS_SET": "edit.elem_bias_set",
    "PG_ALPHA": "edit.pg_alpha", "PG_SIGMA": "edit.pg_sigma", "PG_FEATURE": "edit.pg_feature",
    "MASK_LAYERS": "edit.mask_layers", "MASK_LAYERS_MODE": "edit.mask_layers_mode", "EDIT_SEED": "edit.seed",
    "ADS_RETRY_MAX": "edit.ads_retry_max", "NUM_EDITS": "edit.num_edits", "BATCH_SIZE": "edit.batch_size",
    "VALIDATE_NUM_WORKERS": "output.validate_num_workers", "EVAL_ENERGY": "energy_eval.enabled",
}
for env, key in KEYS.items():
    v = cfg
    for k in key.split("."):
        v = v.get(k) if isinstance(v, dict) else None
    if os.environ.get(env) or v is None or v == "":
        continue
    if isinstance(v, bool):
        v = int(v)
    elif isinstance(v, dict):   # {O: [1.67], C: ["rel:+0.5"]} -> "O:1.67;C:rel:+0.5"
        v = ";".join(f"{a}:" + ",".join(map(str, t if isinstance(t, list) else [t])) for a, t in v.items())
    elif isinstance(v, list):
        v = ",".join(map(str, v))
    print(f"export {env}={shlex.quote(str(v))}")
PY
)
eval "$EXPORTS"
: "${CATGEDIT_CKPT:?set CATGEDIT_CKPT to the CatGEdit checkpoint}"
: "${OUTPUT_BASE:?set OUTPUT_BASE}"
: "${CIF_DIR:?set input.cif_dir or CIF_DIR}"
: "${TARGET_ENERGIES_BY_ADSORBATE:?set sweep.target_energies_by_adsorbate}"
export DEVICE="${DEVICE:-cuda}" GUIDANCE_SCALES="${GUIDANCE_SCALES:-10.0}" T0_NUMSTEPS_PAIRS="${T0_NUMSTEPS_PAIRS:-0.6:120}"
export RELAX_OUTPUT_DIR="${RELAX_OUTPUT_DIR:-}" RELAX_OUTPUT_GROUP="${RELAX_OUTPUT_GROUP:-}" OUTPUT_BASE CIF_DIR TARGET_ENERGIES_BY_ADSORBATE
echo "[sweep] $CONFIG_YAML -> $OUTPUT_BASE (ckpt $CATGEDIT_CKPT, $(date))"

# 1) Manifest: <OUTPUT_BASE>/gs_<gs>__t0_<t0>/ads_<ads>/E_<target>/<stem>/ per input CIF; skips entries with .edit_done.
mkdir -p "$OUTPUT_BASE"
MANIFEST="$OUTPUT_BASE/.flowedit_manifest.json"
rm -f "$OUTPUT_BASE/.flowedit_manifest.jsonl" "$MANIFEST" "$OUTPUT_BASE/.flowedit_manifest.result.json"
N_QUEUED=$("$PY" - "$MANIFEST" <<'PY'
import glob, json, os, re, sys
E = os.environ
tmap = [(a.strip(), [t.strip() for t in v.split(",")])
        for a, v in (item.split(":", 1) for item in E["TARGET_ENERGIES_BY_ADSORBATE"].split(";") if ":" in item)]
relax_json = f"{E['RELAX_OUTPUT_DIR']}/{E['RELAX_OUTPUT_GROUP']}/adsorption_energies.json"
records = json.load(open(relax_json)).get("results", []) if E["RELAX_OUTPUT_GROUP"] and os.path.isfile(relax_json) else []
label = lambda x: str(x).replace(".", "p").replace("-", "n")


def matches(stem):   # relax json rows of this input (names with or without the _adslab suffix)
    for r in records:
        rstem = os.path.splitext(r.get("cif_file", ""))[0]
        if stem in (rstem, rstem + "_adslab") or rstem == stem + "_adslab":
            yield r


def ads_key(stem):   # longest config adsorbate key that is a token of the file name, else "default"
    tokens = [t for t in re.split(r"[_\-.]+", stem) if t]
    keys = sorted((a for a, _ in tmap if a != "default"), key=len, reverse=True)
    for k in keys:
        if k in tokens:
            return k
    if any(a == "default" for a, _ in tmap):
        return "default"
    sys.exit(f"[ERROR] cannot infer adsorbate of '{stem}' from keys {keys}")


entries = []
for gs in E["GUIDANCE_SCALES"].split(","):
    for pair in E["T0_NUMSTEPS_PAIRS"].split(","):
        t0, ns = (x.strip() for x in pair.split(":"))
        for cif in sorted(glob.glob(f"{E['CIF_DIR']}/*.cif")):
            if not os.path.isfile(cif):
                continue
            stem = os.path.basename(cif)[:-4]
            key = ads_key(stem)
            src = next((r["e_ads"] for r in matches(stem) if r.get("e_ads") is not None), None)
            if src is None:
                print(f"[WARN] no source E_ads for {stem} in {relax_json}; source branch stays unconditional", file=sys.stderr)
            nsnv = next(matches(stem), {})
            for t in next(v for a, v in tmap if a == key):
                if t.startswith("rel:"):   # target = source E_ads + dx
                    if src is None:
                        sys.exit(f"[ERROR] rel: target for {stem} needs e_ads in {relax_json}")
                    t = "%.4f" % (float(src) + float(t[4:]))
                out = f"{E['OUTPUT_BASE']}/gs_{label(gs.strip())}__t0_{label(t0)}/ads_{key}/E_{label(t)}/{stem}"
                if os.path.exists(f"{out}/.edit_done"):
                    continue
                e = dict(cif_path=cif, target_energy=float(t), guidance_scale=float(gs), t0=float(t0), num_steps=int(ns),
                         output_dir=out, output_name=f"{stem}_edited.cif")
                if src is not None:
                    e["source_energy"] = float(src)
                if nsnv.get("n_slab") is not None and nsnv.get("n_vac") is not None:   # per-input slab factorization
                    e["n_slab"], e["n_vac"] = int(nsnv["n_slab"]), int(nsnv["n_vac"])
                entries.append(e)
if entries:
    json.dump(entries, open(sys.argv[1], "w"), indent=1)
print(len(entries))
PY
)
echo "[sweep] $N_QUEUED edit job(s) queued"

# 2) One catgedit/edit.py call for the whole manifest, then .edit_done for each successful entry.
if (( N_QUEUED > 0 )); then
    ARGS=(--checkpoint "$CATGEDIT_CKPT" --device "$DEVICE" --cif_manifest "$MANIFEST")
    opt() { if [[ -n "${!2:-}" ]]; then ARGS+=("$1" "${!2}"); fi; }
    opt --ads_elements ADS_ELEMENTS; opt --n_slab N_SLAB; opt --n_vac N_VAC
    opt --mask_layers MASK_LAYERS; opt --mask_layers_mode MASK_LAYERS_MODE; opt --seed EDIT_SEED
    opt --num_edits NUM_EDITS; opt --batch_size BATCH_SIZE; opt --ads_retry_max ADS_RETRY_MAX
    opt --source_guidance_scale SOURCE_GUIDANCE_SCALE; opt --elem_source_contrast_w ELEM_SOURCE_CONTRAST_W
    opt --geom_guidance_scale GEOM_GUIDANCE_SCALE; opt --elem_bias_set ELEM_BIAS_SET
    opt --pg_alpha PG_ALPHA; opt --pg_sigma PG_SIGMA; opt --pg_feature PG_FEATURE
    if [[ "${ELEM_RESTRICT:-0}" == 1 || "${ELEM_RESTRICT:-0}" == true ]]; then ARGS+=(--elem_restrict); fi
    "$PY" -u -m catgedit.edit "${ARGS[@]}" || echo "[WARN] catgedit/edit.py exited non-zero; see log above" >&2
    RESULT="$OUTPUT_BASE/.flowedit_manifest.result.json"
    if [[ -f "$RESULT" ]]; then
        "$PY" - "$RESULT" <<'PY'
import json, os, sys
for r in json.load(open(sys.argv[1])):
    if r.get("ok"):
        os.makedirs(r["output_dir"], exist_ok=True)
        open(os.path.join(r["output_dir"], ".edit_done"), "w").close()
    else:
        print(f"[WARN] edit failed: {r.get('cif_path')} -> {r.get('output_dir')}: {r.get('error')}", file=sys.stderr)
PY
    fi
fi

# 3) Evaluation: structural validation (+ buried-adsorbate filter), then UMA E_ads of the valid structures.
"$PY" -u -m catgedit.validate "$OUTPUT_BASE" --num_workers "${VALIDATE_NUM_WORKERS:-1}" --check_ads_site
if [[ "${EVAL_ENERGY:-0}" == 1 ]]; then
    "$PY" -u -m catgedit.evaluate_edits "$OUTPUT_BASE" --fmax 0.05 --max_steps 500 --model uma-s-1p1 \
        --device "$DEVICE" ${ADS_ELEMENTS:+--ads_elements "$ADS_ELEMENTS"}
fi
echo "[sweep] done $(date)"
