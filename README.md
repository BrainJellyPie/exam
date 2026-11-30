# EXAM: exhaustive additive marginalization for point-based risk scores with missing items

This repository contains the code of the experiments in the paper *Exhaustive additive marginalization of missing inputs for point-based risk scores in medicine and lending*.

EXAM keeps a point-based risk score (scorecard) unchanged and handles missing items through the distribution of the total score. A cell model, trained with randomly hidden values, predicts the cell probabilities of each missing item from all observed inputs, and discrete convolution combines them into the distribution of the total score without sampling. From this distribution EXAM returns the expected risk, a hard interval that certifies decisions the missing items cannot change, the flip probability, a tilt path for values missing not at random, and the next item to measure.

## Contents

```
code/
  exam.py               EXAM: cell model, score convolution, expected risk, hard interval, flip probability,
                        exponential tilt, and next-item selection
  revlib.py             missingness mechanisms (MAR, grouped, MNAR-N, MNAR-A, mixed, tails), variance ratio,
                        tilt path, sequential cell model, updated next-item rule
  cards.py              scorecard learners (FasterRisk and an AutoScore-style learner)
  baselines.py          zero points, mode cell, marginal points, mean/mode, kNN, MICE, MissForest-style imputation,
                        MICE multiple imputation, pattern submodels, and GBDT
  data.py               loaders for the 14 public datasets
  run_bench_rev.py      main benchmark, one dataset and split at a time
  run_natural_rev.py    seven datasets with their natural missing values
  run_npi.py            Nottingham Prognostic Index with its published points on the Rotterdam data
  run_seq_real.py       sequential cell model on the real datasets
  run_cellmodels.py     logistic and gradient-boosted cell models
  run_extra.py          delta-adjusted multiple imputation, per-item tilts, MNAR-tails, updated next-item rule
  run_synth.py          synthetic data with controlled residual dependence and a known joint distribution
  run_scaling.py        cost of the convolution and of the next-item rule
  revcommon.py          analysis helpers (ranks, tests, cross-fitted label adjustments, calibration)
  analyze_rev.py        summaries and statistical tests
  figs_rev.py           figures 2 to 7 and the Supplementary figures
  fig_method.py         figure 1
  fetch_data.sh         downloads the public datasets
  run_all_rev.sh        all experiments, summaries, and figures of the paper
  run_bench.py, run_tilt.py, run_natural.py, run_natural_tilt.py, case_study.py, aggregate.py, run_all.sh
                        experiments of the first version of the paper
results_rev/
  rev_summary.json, paper_numbers.json, scaling.json
                        summaries behind the numbers, tables, and figures of the paper
requirements.txt        package versions
```

The per-split result files are not included because of their size and are written to `results_rev/` by the experiments.

## Setup

Python 3.11 was used.

```
pip install -r requirements.txt
```

## Data

All 14 datasets are public. Stroke, Heart, Diabetes, Thyroid, Biopsy, Rotterdam, FLChain, CreditScoring, LendingClub, CardApproval, and HMDA are downloaded from the Rdatasets collection, and Pima, German, and HMEQ from public copies of the original sources.

```
cd code
bash fetch_data.sh ../data
```

The loaders read the CSV files from `data/` by default. Another directory can be set with the environment variable `RISK_DATA`.

## Experiments

```
cd code
bash run_all_rev.sh
```

A single dataset or split can be selected with, for example, `python3 run_bench_rev.py --datasets heart --seeds 0-0`.
