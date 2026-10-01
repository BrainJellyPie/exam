#!/usr/bin/env bash
# Runs every experiment of the paper and writes the result files to ../results.
set -e
cd "$(dirname "$0")"
bash fetch_data.sh ../data
python3 run_bench.py --seeds 0-19          # MCAR, MAR, and MNAR experiments, ablations, calibration, certificates, measurement selection
python3 run_tilt.py --seeds 0-19           # tilt path and cross-fitted tilt under the four mechanisms
python3 run_natural.py --seeds 0-19        # seven datasets with natural missing values
python3 run_natural_tilt.py --seeds 0-19   # cross-fitted tilt on the natural missing values
python3 case_study.py                      # three records of the Heart case study
python3 aggregate.py                       # summary statistics and tests over splits and blocks
