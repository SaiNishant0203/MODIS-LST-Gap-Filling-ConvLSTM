#!/usr/bin/env bash
# Full pipeline. Run from the repository root on a machine with a CUDA GPU.
# Raw data must be in data/raw/ (see README, "Data").
set -euo pipefail
PY=${PY:-python}

$PY src/prep_data.py                       # -> data/cube.npz, results/data_facts.json

# 3 seeds x 3 model variants (runs in parallel on one GPU, ~25 min)
for s in 0 1 2; do
  $PY src/train.py --aux 1 --kernel 3 --seed $s --steps 500 --epochs 30 --out runs/aux_k3_s$s   > runs_aux_k3_s$s.log 2>&1 &
  $PY src/train.py --aux 0 --kernel 3 --seed $s --steps 500 --epochs 30 --out runs/noaux_k3_s$s > runs_noaux_k3_s$s.log 2>&1 &
  $PY src/train.py --aux 1 --kernel 5 --seed $s --steps 500 --epochs 30 --out runs/aux5_k5_s$s  > runs_aux5_k5_s$s.log 2>&1 &
done
wait

# follow-up experiment (not in the paper): also train on partly cloudy days with real cloud masks
for s in 0 1 2; do
  $PY src/train.py --aux 1 --kernel 3 --seed $s --steps 500 --epochs 30 --cloudy 0.5 --out runs/cloud_k3_s$s > runs_cloud_k3_s$s.log 2>&1 &
done
wait

$PY src/evaluate.py --out results/metrics.json   # all methods, all scenarios
$PY src/make_figures.py                           # figures/*.png
$PY src/gap_types_figure.py                       # figures/gap_types.png, figures/loss_eq.png
$PY scripts/results_tables.py readme               # README.md from docs/readme/template.md + results
