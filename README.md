# Auditing Intersectional Groups with a Small Annotation Budget

The audit looks for groups whose error rate is more than`delta` (default 0.05) above the population error rate, using a small labeling budget.

## Setup

Python 3.10+.

```
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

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
