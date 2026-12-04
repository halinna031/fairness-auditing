# Auditing Intersectional Groups with a Small Annotation Budget

This project studies how to identify intersectional groups with elevated model error rates under a limited annotation budget. It implements a two-stage auditing method that adaptively screens groups and uses fresh samples to statistically confirm suspected disparities. The method is compared with several sampling baselines through controlled simulations and experiments on ACSIncome, Adult, and COMPAS.

## Setup

```
conda create -n fairness-auditing python=3.10 -y
conda activate fairness-auditing
python -m pip install -r requirements.txt
```

## Datasets

### ACSIncome

The ACSIncome experiment uses the 2018 American Community Survey (ACS) 1-year person data for California, obtained through [Folktables](https://github.com/socialfoundations/folktables).

The data are downloaded automatically when the ACSIncome experiment is first run and stored under `data/2018/1-Year/`. No manual download is required.

### Adult

The Adult dataset ([OpenML dataset 1590, version 2](https://www.openml.org/search?id=1590&type=data)) is downloaded automatically using `sklearn.datasets.fetch_openml`. No manual download is required.

### COMPAS

Download `compas-scores-two-years.csv` from the [ProPublica COMPAS analysis repository](https://github.com/propublica/compas-analysis/blob/master/compas-scores-two-years.csv) and save it as `data/compas-scores-two-years.csv`.

After preparing the data, follow the experiment commands below to reproduce the results.

## All Experiments I Run

```
# Experiment A: Number of Problematic Groups
python run_simulations.py --only A --reps 500 --jobs 1 --seed 0

# Experiment B: Error Rate Gap
python run_simulations.py --only B --reps 500 --jobs 1 --seed 0

# Experiment C1-C4: Sensitivity Analysis
python run_simulations.py --only C --reps 500 --jobs 1 --seed 0

# ACSIncome
python run_real.py --dataset acsincome --reps 200 --jobs 1 --seed 0
python run_real.py --dataset acsincome --delta 0.03 --reps 200 --jobs 1 --seed 0 --out results/delta003
python run_real.py --dataset acsincome --delta 0.02 --reps 200 --jobs 1 --seed 0 --out results/delta002
python run_real.py --dataset acsincome --delta 0.01 --reps 200 --jobs 1 --seed 0 --out results/delta001

# Adult
python run_real.py --dataset adult --reps 200 --jobs 1 --seed 0
python run_real.py --dataset adult --delta 0.03 --reps 200 --jobs 1 --seed 0 --out results/delta003
python run_real.py --dataset adult --delta 0.02 --reps 200 --jobs 1 --seed 0 --out results/delta002
python run_real.py --dataset adult --delta 0.01 --reps 200 --jobs 1 --seed 0 --out results/delta001

# COMPAS
python run_real.py --dataset compas --path data/compas-scores-two-years.csv --reps 200 --jobs 1 --seed 0
python run_real.py --dataset compas --path data/compas-scores-two-years.csv --delta 0.03 --reps 200 --jobs 1 --seed 0 --out results/delta003
python run_real.py --dataset compas --path data/compas-scores-two-years.csv --delta 0.02 --reps 200 --jobs 1 --seed 0 --out results/delta002
python run_real.py --dataset compas --path data/compas-scores-two-years.csv --delta 0.01 --reps 200 --jobs 1 --seed 0 --out results/delta001
```

## Code

- `audit/stats.py`: one-sided score test, Holm correction
- `audit/oracle.py`: label sampling (simulated and finite pools)
- `audit/methods.py`: baselines and the two-stage audit
- `audit/metrics.py`: recall, FWER, screening recall, etc.
- `audit/simulate.py`: simulated group populations
- `audit/runner.py`: repeated trials and summaries
- `audit/realdata.py`: datasets, classifier, per-group error pools
- `audit/plotting.py`: plots
