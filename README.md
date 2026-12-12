# CatGEdit

Code for **"Generative editing framework for property-guided heterogeneous catalyst discovery"**
(Igon Kim, Seokhyun Choung, Jeong Woo Han).

CatGEdit edits an existing adsorbate–slab structure toward a target adsorption energy (E_ads). A flow-matching
generator fine-tuned with an E_ads condition re-samples the elements of the upper third of the slab along a
source-to-target (FlowEdit-style) trajectory. Every edited structure is then checked, relaxed and scored with the
UMA machine-learning interatomic potential. This repository contains the editing tools, the fine-tuning code, the
ORR host screening and the experiment scripts behind main Figs. 2–5. It also ships compact result tables from
which every number in those figures can be recomputed without a GPU.

<p align="center">
  <a href="docs/media/catgedit_overview.mp4">
    <img src="docs/media/catgedit_framework.gif" width="900" alt="CatGEdit: the top third of a Ni(111)-O* slab is perturbed to the starting noise level t0 = 0.4 and rebuilt toward the target E_ads(O*) = 1.67 eV; the ORR volcano point moves from Ni(111) (0.09 eV) into the target window (1.59 eV).">
  </a>
  <br>
  <sub>Framework in 9 s (click for the 30 s overview video, mp4). The trajectory is an illustration interpolated between the real Ni(111)–O* input and a real CatGEdit output; E<sub>ads</sub> values are UMA.</sub>
</p>

## Built on CatFlow

CatGEdit is built on **CatFlow** (https://github.com/minkyu1022/CatFlow; arXiv:2602.05372) and fine-tunes its
pretrained 430M-parameter de novo generation (dng) model. The CatFlow source files we use are **not
redistributed** here. `setup_upstream.sh` clones CatFlow at commit `a40d57e`, copies the files listed in
`patches/upstream_files.txt` into this tree and applies `patches/catflow_upstream.patch` (our modifications:
E_ads conditioning, classifier-free guidance, the editing sampler, structural diagnostics, ...).

```bash
git clone https://github.com/kimigon/CatGEdit.git && cd CatGEdit
bash setup_upstream.sh          # required once before anything else
```

No model weights are included. The pretrained CatFlow dng checkpoint is obtained from the CatFlow authors.
The fine-tuned CatGEdit checkpoint is available from the corresponding author on reasonable request.

## Installation

Tested with Python 3.10, CUDA 12.8 and one NVIDIA L40S (48 GB).

```bash
conda create -n catgedit python=3.10 -y && conda activate catgedit
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
pip install torch_scatter -f https://data.pyg.org/whl/torch-2.8.0+cu128.html
pip install -r requirements.txt
```

UMA (`uma-s-1p1`, OC20 task) is downloaded from the gated Hugging Face repository `facebook/UMA`
(accept the license, then `huggingface-cli login`). The ORR host screening also uses eSEN
(`esen_30m_oam.pt` from `facebook/OMAT24`; set `ESEN_CKPT`).

## Quickstart: edit a structure toward a target E_ads

The input is an adsorbate+slab CIF in which the adsorbate atoms carry tag 2, plus the slab and vacuum layer
counts (`n_slab`, `n_vac`; inferred when omitted). The source condition is the UMA E_ads of the input.

```bash
export CATGEDIT_CKPT=<fine-tuned CatGEdit checkpoint>
# Ni(111)-O* (E_ads 0.09 eV) -> O* at 1.67 eV: 20 edits, structural validation, UMA E_ads of every edit
OUTPUT_BASE=runs/edited/demo/ni111_O bash scripts/edit_sweep.sh examples/edit_ni111_O.yaml
# hit = both relaxations converged, |E_ads - target| <= 0.3 eV, adsorbate still exposed, slab connected
SUN_T0=0.6 python experiments/score_runs.py intpos demo      # -> runs/reports/sun_intpos_demo_t00p6.json
```

To edit your own structures, compute their E_ads first, then point a copy of `examples/edit_ni111_O.yaml` at
them (`input.cif_dir`, `relax.output_dir` / `relax.output_group`, `sweep.target_energies_by_adsorbate`):

```bash
python -m catgedit.adsorption_energy --cif_dir my_inputs/O --ads_elements O --save_relaxed \
    --output_dir my_inputs --output_group O                  # -> my_inputs/O/adsorption_energies.json
```

The tools can also be run one by one:

| Tool | Does |
|---|---|
| `python -m catgedit.edit` | edits one CIF (`--cif_path`) or a manifest of CIFs toward `--target_energy` (defaults = paper settings) |
| `python -m catgedit.validate <dir>` | seven structural checks on every edited CIF under `<dir>` |
| `python -m catgedit.evaluate_edits <dir>` | UMA relaxation and E_ads of the valid edits (adsorbate kept at its site) |
| `python -m catgedit.adsorption_energy` | UMA E_ads of any adslab CIFs (OC20 references with UMA gas molecules) |
| `python -m catgedit.counterpart` | swaps the adsorbate of edited structures (O* ↔ OH*, C* ↔ CH3*) for the second E_ads |
| `python -m catgedit.scoring` | hit scoring of evaluated runs (every experiment script scores through it) |
| `scripts/edit_sweep.sh <config>` | edit → validate → E_ads for one YAML config (the form every experiment uses) |
| `scripts/edit_chain.sh` | relax inputs → edit → counterpart swap → E_ads (Figs. 4 and 5) |

### Conventions

- Run everything from the repository root. Scripts read `CATGEDIT_CKPT` (required for editing), `PYTHON`
  (default `python`) and, in SLURM jobs, `CONDA_SH` / `CATGEDIT_ENV` (default `catgedit`). The `#SBATCH`
  headers (partition, GPU type) are those of our cluster; adapt them to yours.
- **Time convention.** The code integrates from noise (t = 0) to data (t = 1), while the paper follows SDEdit /
  FlowEdit (t = 0 is the clean source). Code `t0 = 0.6` is the paper's t0 = 0.4 (all main edits) and code
  `t0 = 0.8` is the paper's t0 = 0.2 (CatGEdit-GA rounds 2–3). Output folders are named with the code value
  (`gs_10p0__t0_0p6`).
- Every run writes under `runs/` (`edited/`, `doped/`, `generated/`, `reports/`), which is not tracked.
- With the same checkpoint, seed and GPU type, the edited structures are reproducible file for file. UMA
  relaxations on GPU are not bit-deterministic, so recomputed E_ads values (and therefore hit labels near the
  window edge) can differ slightly from the shipped tables.
- `primitive_atom_distribution_ohmn_metal.json` (repository root) is the primitive-slab size histogram of the
  fine-tuning set. The paper checkpoint stores this path, so keep the file where it is.

## Training (Methods: CatFlow fine-tuning)

```bash
RAW_LMDB_PATH=<OC20 IS2RES lmdb> SPLIT=train sbatch training/preprocess.sh    # also val_id, test_id
DATA_ROOT=<dir with dataset/{train,val_id,test_id}/dataset.lmdb + oc20_data_mapping.pkl> \
INIT_FROM_CHECKPOINT=<CatFlow 430M dng_model.ckpt> sbatch training/finetune.sh
```

`training/finetune.sh` builds the Int+Met subset (OC20 classes 0/1, adsorbates O*, OH*, H*, CH3*, C*, NNH*, N*;
48,897 training structures) and the primitive-slab size histogram, then runs `src/run.py` through
`training/finetune_conditioned.sh` (150 epochs; the paper checkpoint is `epoch=149`).

## ORR host screening (Fig. 4a)

```bash
bash screening/run_screen.sh        # bulk stability filter, slabs, eSEN surface energies, O*/OH* placement
```

`screening/stability_filter.py` applies the hull and Greeley–Nørskov dissolution rules; `step0`–`step4` enumerate
slabs, rank them, place adsorbates and compute UMA E_ads. The screening needs the OC20 bulk database
(`screening/input/bulks.pkl`, from the `fairchem-data-oc` package). The Materials Project hull energies used in
the paper are shipped as `screening/input/stability/hull_mp.json`; `stability_filter.py hull --fetch` re-queries
them (`MP_API_KEY`).

## Reproducing the paper

### Numbers from the shipped tables (CPU, seconds)

```bash
python results/check_fig2_3.py      # Figs. 2-3: every hit rate quoted in the paper (exit 1 on mismatch)
python results/check_fig4_5.py      # Figs. 4-5: funnel counts, hit fractions, first-shell fractions, E_seg check
```

| Table | Content |
|---|---|
| `results/fig2/hits_by_batch.csv` | hits / edited structures per task × method × batch (CatGEdit, Random, From-scratch, GA rounds, CatGEdit+Random, CatGEdit-GA rounds) |
| `results/fig2/first_shell_counts.csv` | first-shell substituents of CatGEdit hits (Fig. 2e,g) |
| `results/fig2/eads_distributions.csv` | per-structure E_ads of Ni OH* and NiCu OH* (Fig. 2b,c) |
| `results/fig3/hits_by_input.csv` | hits / edited structures per adsorbate × input × method × batch |
| `results/fig4/{funnel,hosts,hits}.csv` | ORR screening funnel, per-host native/edited E_ads and overpotentials, hits with UMA E_seg |
| `results/fig5/{funnel,edits,eseg_cu111_validation}.csv` | Ni(111) edits with both E_ads (after bottom-atom recompute), quadrants, first shells; E_seg check on Cu(111) |

### From the raw runs

Input structures are in `data/` (`benchmark/` Fig. 2, `transfer/` Fig. 3, `orr/` Fig. 4, `coke/` Fig. 5). The
configs and scripts of each figure are in one folder under `experiments/`; the baselines shared by Figs. 2 and 3
are in `experiments/baselines/`.

| Figure | Folder | Run ids |
|---|---|---|
| 2 Controlled edits of unary and binary hosts | `experiments/editing_benchmark/` | `benchmark_grid` (10 tasks), `benchmark_ni_ch3`, `benchmark_nipt_o` |
| 3 Transfer across adsorption environments | `experiments/adsorbate_transfer/` | `transfer_<ads>` (output `runs/edited/transfer/<ads>_s<seed>/`) |
| 4 Acidic ORR screening | `experiments/orr_catalysts/` | `orr_set1` … `orr_set6` |
| 5 Coke-resistant Ni-based methane activation | `experiments/coke_resistance/` | `coke_ni111` |

**Fig. 2**

```bash
export CATGEDIT_CKPT=<fine-tuned checkpoint>
for id in benchmark_grid benchmark_ni_ch3 benchmark_nipt_o; do sbatch -J $id experiments/submit_edits.sh $id; done
python experiments/baselines/random_substitution.py build fig2                               # Random
for a in O OH C CH3; do sbatch scripts/uma_eval.sh experiments/baselines/random_substitution.py eval fig2 $a; done
for s in 777 778 779; do bash experiments/baselines/run_from_scratch.sh $s; done            # From-scratch
for g in "" 2 3; do bash experiments/baselines/run_ga.sh $g; done                           # GA (after Random)
python experiments/baselines/random_matched.py build                                        # CatGEdit+Random
sbatch scripts/uma_eval.sh experiments/baselines/random_matched.py eval
bash experiments/baselines/run_catgedit_ga.sh                                               # CatGEdit-GA
```

The Ni CH3* and NiPt O* configs (`ni111_CH3.yaml`, `nipt111_O_top13_1p67.yaml`) also run conditions that are not
in Fig. 2. The figure uses `Ni111_CH3_fcc` at the E_0 − 0.5 eV target and `NiPt111_O_fccNi2Pt` only
(`experiments/editing_benchmark/tasks.py` selects them).

**Fig. 3**

```bash
for a in O OH H C CH3 N NNH; do sbatch -J transfer_$a experiments/submit_edits.sh transfer_$a; done
python experiments/baselines/random_substitution.py build fig3
for a in O OH H C CH3 N NNH; do sbatch scripts/uma_eval.sh experiments/baselines/random_substitution.py eval fig3 $a; done
for a in O OH H C CH3 N NNH; do sbatch experiments/baselines/submit_from_scratch_transfer.sh $a; done
for a in O OH C CH3; do sbatch experiments/baselines/submit_ga_transfer.sh $a; done        # after the Random evaluation
```

Scoring of every Fig. 2/3 arm, export of the tables and the check: `bash experiments/score_benchmark.sh`.

**Fig. 4** (after `screening/run_screen.sh`)

```bash
for k in 1 2 3 4 5 6; do sbatch -J orr_set$k --export=ALL,SET=$k experiments/orr_catalysts/submit_set.sh; done
python experiments/orr_catalysts/analyze_runs.py                # hits, overpotentials
python experiments/orr_catalysts/build_eseg_hits.py
sbatch --export=ALL,RUNS=orr_set1+orr_set2+orr_set3,TAG=orr_a experiments/orr_catalysts/submit_segregation.sh
sbatch --export=ALL,RUNS=orr_set4+orr_set5+orr_set6,TAG=orr_b experiments/orr_catalysts/submit_segregation.sh
python experiments/orr_catalysts/candidates.py                  # shortlist of the examples in Fig. 4c
```

**Fig. 5**

```bash
bash experiments/coke_resistance/run_local.sh                    # 100 C* + 100 CH3* edits, counterpart E_ads
# or on SLURM: sbatch --export=ALL,EXP=coke_ni111 scripts/edit_chain.sh
python experiments/coke_resistance/coke_recheck.py list && python experiments/coke_resistance/coke_recheck.py run
python experiments/segregation.py validate                       # Cu(111) check of the E_seg protocol
python experiments/segregation.py coke                           # UMA E_seg of the fourth-quadrant edits
```

Tables for Figs. 4–5 from the run outputs: `python experiments/export_application_tables.py && python results/check_fig4_5.py`.

### DFT validation (Figs. 4c and 5b)

DFT values were computed with VASP and are reported in Supplementary Table S2; no VASP scripts are included.
Settings (Supplementary Table S1): RPBE, PAW (PBE 5.4, OC20 semicore choices), ENCUT 350 eV, EDIFF 1e-5 eV,
Methfessel–Paxton smearing (ISMEAR 1, SIGMA 0.2 eV), no spin polarization, Monkhorst–Pack k1 × k2 × 1 with
k_i = round(40 Å / ℓ_i), all atoms relaxed from the UMA geometries to 0.03 eV Å⁻¹ (IBRION 2, ISIF 0). Gas
references H2, H2O and CO in a 12 Å box at Γ (ISMEAR 0, SIGMA 0.01 eV). E_seg bulk references: 4 × 4 × 4
primitive supercells relaxed with ISIF 3 at ENCUT 455 eV.

## Repository layout

| Path | Content |
|---|---|
| `catgedit/` | the CatGEdit tools: editing, validation, UMA E_ads, counterpart swap, scoring, substitution, input builders |
| `scripts/` | `edit_sweep.sh`, `edit_chain.sh`, `uma_eval.sh`; upstream CatFlow sampling and preprocessing scripts |
| `training/` | OC20 preprocessing, Int+Met subset, atom-count histogram, fine-tuning launchers |
| `screening/` | ORR host screening (stability filter, slabs, adsorbate placement, UMA E_ads) |
| `experiments/` | per-figure configs and launchers, baselines, scoring and table export |
| `data/` | input structures of Figs. 2–5 with their UMA E_ads |
| `results/` | compact result tables and the paper-number checks |
| `examples/` | the quickstart config |
| `docs/media/` | overview video (mp4) and the framework animation (GIF) |
| `src/`, `configs/` | CatFlow model and Hydra training configs (patched upstream files) |
| `patches/`, `setup_upstream.sh` | the upstream file list and our patch |

## License

MIT for the code written for this work (see `LICENSE`). The CatFlow files fetched by `setup_upstream.sh` are
not covered by this license and remain subject to the terms of the CatFlow repository.
