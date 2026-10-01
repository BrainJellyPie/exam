#!/usr/bin/env bash
# Public data used in the experiments (all from GitHub raw mirrors).
set -e
D=${1:-"$(dirname "$0")/../data"}
mkdir -p "$D"
R=https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv
for p in MLDataR/stroke_classification MLDataR/heartdisease MLDataR/diabetes_data MLDataR/thyroid_disease MASS/biopsy \
         survival/rotterdam survival/flchain modeldata/credit_data modeldata/lending_club AER/CreditCard wooldridge/loanapp; do
  curl -sL -o "$D/$(basename $p).csv" "$R/$p.csv"
done
curl -sL -o "$D/pima-indians-diabetes.data.csv" https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv
curl -sL -o "$D/GermanCredit.csv" https://raw.githubusercontent.com/selva86/datasets/master/GermanCredit.csv
curl -sL -o "$D/hmeq.csv" https://raw.githubusercontent.com/sassoftware/sas-viya-dmml-pipelines/master/data/hmeq.csv
