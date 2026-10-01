# EXAM: exact additive marginalization for point-based risk scores with missing items

This repository contains the code that runs the experiments of the paper *Applying point-based risk scores to records with missing items by exact additive marginalization*.

EXAM keeps a point-based risk score (a card) unchanged and handles blank items through the distribution of the total score. A cell model predicts the cell probabilities of each blank item from the observed inputs, and discrete convolution combines them exactly into the distribution of the total score. From this distribution EXAM returns the expected risk, a hard interval that certifies decisions the blank items cannot change, the flip probability, a tilt path for values missing not at random, and the next item to measure.

## Contents

```
code/
  exam.py              EXAM: cell model, exact convolution, expected risk, hard interval, flip probability,
                       exponential tilt, and next-item selection
  cards.py             card learners (FasterRisk and an AutoScore-style learner)
  baselines.py         zero points, mode cell, marginal points, mean/mode, kNN, MICE, MissForest-style
                       imputation, MICE multiple imputation, pattern submodels, and GBDT
  data.py              loaders for the 14 public datasets
  run_bench.py         main experiments (MCAR, MAR, MNAR, ablations, calibration, certificates,
                       measurement selection)
  run_tilt.py          tilt path and cross-fitted tilt under the four missingness mechanisms
  run_natural.py       seven datasets with their natural missing values
  run_natural_tilt.py  cross-fitted tilt on the natural missing values
  case_study.py        the Heart case study
  aggregate.py         summaries over splits and blocks (means, t-intervals, Friedman, Nemenyi, Wilcoxon, Holm)
  fetch_data.sh        downloads the public datasets
  run_all.sh           runs the whole pipeline
requirements.txt       package versions used for the paper
```

No data or results are included. `fetch_data.sh` downloads the datasets into `data/`, and the experiments write their results to `results/`.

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

## Running the experiments

```
cd code
bash run_all.sh
```

or step by step:

```
python3 run_bench.py --seeds 0-19          # writes results/raw/<dataset>_s<seed>.json
python3 run_tilt.py --seeds 0-19           # writes results/tilt/
python3 run_natural.py --seeds 0-19        # writes results/natural/
python3 run_natural_tilt.py --seeds 0-19   # writes results/natural_tilt/
python3 case_study.py                      # writes results/case_study.json
python3 aggregate.py                       # writes results/summary.json and the other summary files
```

Each run is one job per dataset and split seed, and finished jobs are skipped, so the experiments can be stopped and resumed. A single dataset or split can be run with, for example, `--datasets heart --seeds 0-0`, and `run_bench.py --quick` gives a short test run.
