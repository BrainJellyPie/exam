#!/usr/bin/env bash
# Experiments of the revised paper, followed by the summaries and the figures.
set -e
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
bash fetch_data.sh ../data
python3 run_bench_rev.py --seeds 0-19      # main benchmark: 14 datasets x 20 splits, all mechanisms and missing rates
python3 run_natural_rev.py --seeds 0-19    # seven datasets with their natural missing values
python3 run_npi.py --seeds 0-19            # Nottingham Prognostic Index with its published points
python3 run_seq_real.py --seeds 0-2        # sequential cell model on the real datasets
python3 run_cellmodels.py --seeds 0-2      # logistic and gradient-boosted cell models
python3 run_extra.py --seeds 0-2           # delta-adjusted multiple imputation, per-item tilts, MNAR-tails, updated rule
python3 run_synth.py --reps 0-9            # synthetic data with controlled residual dependence
python3 run_scaling.py                     # cost of the convolution and of the next-item rule
python3 analyze_rev.py                     # results_rev/rev_summary.json and results_rev/paper_numbers.json
python3 figs_rev.py                        # figures 2 to 7 and the Supplementary figures
python3 fig_method.py                      # figure 1
