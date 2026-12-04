import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier


def age_bin(age):
    return pd.cut(age, [0, 30, 50, 200], labels=["young", "mid", "old"]).astype(str)


def group_names(df, attrs):
    return df[attrs].astype(str).agg("_".join, axis=1)


def load_acsincome(state="CA", year="2018", root="data", age_bins=False):
    from folktables import ACSDataSource, ACSIncome

    src = ACSDataSource(survey_year=year, horizon="1-Year", survey="person", root_dir=root)
    raw = src.get_data(states=[state], download=True)
    X, y, _ = ACSIncome.df_to_pandas(raw)
    X = X.reset_index(drop=True)
    y = y.iloc[:, 0].astype(int).reset_index(drop=True)
    attrs = ["SEX", "RAC1P"]
    if age_bins:
        X["AGE_BIN"] = age_bin(X["AGEP"])
        attrs.append("AGE_BIN")
    return X, y, group_names(X, attrs)


def load_adult(path=None, age_bins=False):
    if path:
        df = pd.read_csv(path, skipinitialspace=True)
    else:
        from sklearn.datasets import fetch_openml
        df = fetch_openml("adult", version=2, as_frame=True).frame
    label_col = "class" if "class" in df.columns else "income"
    y = df[label_col].astype(str).str.contains(">50K").astype(int)
    X = df.drop(columns=[label_col]).reset_index(drop=True)
    attrs = ["sex", "race"]
    if age_bins:
        X["age_bin"] = age_bin(X["age"])
        attrs.append("age_bin")
    return X, y.reset_index(drop=True), group_names(X, attrs)


def load_compas(path="data/compas-scores-two-years.csv", age_bins=False):
    df = pd.read_csv(path)
    y = df["two_year_recid"].astype(int)
    cols = ["sex", "age", "race", "priors_count", "c_charge_degree",
            "juv_fel_count", "juv_misd_count", "juv_other_count"]
    X = df[cols].reset_index(drop=True)
    attrs = ["sex", "race"]
    if age_bins:
        X["age_bin"] = age_bin(X["age"])
        attrs.append("age_bin")
    return X, y.reset_index(drop=True), group_names(X, attrs)


def load_synthetic(n=40000, seed=0):
    # offline stand-in for testing the pipeline, not for reporting results
    rng = np.random.default_rng(seed)
    sex = rng.integers(0, 2, n)
    race = rng.choice(5, n, p=[0.55, 0.2, 0.12, 0.08, 0.05])
    Z = rng.normal(size=(n, 4))
    w = np.array([1.0, -0.8, 0.6, 0.4])
    logit = Z @ w
    odd = ((sex == 1) & (race == 3)) | ((sex == 0) & (race == 4))
    logit = np.where(odd, -Z @ w * 0.6 + rng.normal(0, 1.0, n), logit)
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    X = pd.DataFrame(Z, columns=["f1", "f2", "f3", "f4"])
    X["sex"], X["race"] = sex, race
    return X, pd.Series(y), group_names(X, ["sex", "race"])


LOADERS = {
    "acsincome": load_acsincome,
    "adult": load_adult,
    "compas": load_compas,
    "synthetic": load_synthetic,
}


def error_pools(X, y, groups, min_size=200, seed=0):
    """Fit one classifier on half the data; return 0/1 error arrays per group on the other half."""
    X = X.copy()
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(X))
    cut = len(X) // 2
    train, test = order[:cut], order[cut:]

    cat = list(X.select_dtypes(include=["object", "category", "string"]).columns)
    for c in cat:
        levels = pd.Index(X[c].iloc[train].dropna().unique())
        X[c] = pd.Categorical(X[c], categories=levels).codes
    mask = np.array([c in cat for c in X.columns])

    clf = HistGradientBoostingClassifier(
        max_iter=150, random_state=seed,
        categorical_features=mask if mask.any() else None)
    clf.fit(X.iloc[train], y.iloc[train])
    err = (clf.predict(X.iloc[test]) != y.iloc[test].to_numpy()).astype(np.int8)
    g = groups.iloc[test].to_numpy()

    names, pools = [], []
    for name in sorted(set(g)):
        e = err[g == name]
        if len(e) >= min_size:
            names.append(name)
            pools.append(e)
    return names, pools, float(err.mean())
