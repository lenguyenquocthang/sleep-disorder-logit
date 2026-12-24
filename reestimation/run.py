"""Categorical-response models for sleep disorder (Sleep Health and Lifestyle Dataset, synthetic data).

Usage: python run.py [--data ../data/sleep_health_lifestyle.csv] [--out results]

The outcome is y = 1 for insomnia or sleep apnea and 0 for no disorder. Rows that share the same values on all
covariates form a profile. Profiles, not rows, are treated as independent: standard errors are clustered by profile and
cross-validation keeps every profile in a single fold.
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from scipy.optimize import linprog
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED, N_CV, N_BOOT = 2024, 50, 4000
COVARIATES = ["gender", "age", "occupation", "sleep_duration", "sleep_quality", "physical_activity", "stress", "bmi", "blood_pressure", "heart_rate", "daily_steps"]
FACTORS = {"duration": ["<=6h", "6-7h", "7-8h", ">8h"], "quality": ["fair", "good", "very good"], "stress_g": ["low", "medium", "high"], "bmi_g": ["normal", "overweight/obese"]}
OCC = {"Doctor": "health", "Nurse": "health", "Accountant": "office", "Salesperson": "office", "Teacher": "education", "Engineer": "engineering", "Software Engineer": "engineering"}


def load(path: str) -> pd.DataFrame:
    d = pd.read_csv(path, keep_default_na=False)
    for c in ("age", "sleep_duration", "sleep_quality", "physical_activity", "stress", "heart_rate", "daily_steps"):
        d[c] = pd.to_numeric(d[c], errors="raise")
    if set(d.disorder) != {"None", "Insomnia", "Sleep Apnea"} or (d == "").any().any():
        raise ValueError("unexpected outcome labels or empty cells")
    d["bmi"] = d.bmi.replace({"Normal Weight": "Normal"})
    d["y"] = (d.disorder != "None").astype(int)
    d["duration"] = pd.cut(d.sleep_duration, [0, 6, 7, 8, 24], labels=FACTORS["duration"])
    d["quality"] = pd.cut(d.sleep_quality, [0, 6, 8, 10], labels=FACTORS["quality"])
    d["stress_g"] = pd.cut(d.stress, [0, 4, 6, 10], labels=FACTORS["stress_g"])
    d["bmi_g"] = pd.Categorical(np.where(d.bmi == "Normal", "normal", "overweight/obese"), FACTORS["bmi_g"])
    d["occ_g"] = d.occupation.map(OCC).fillna("other")
    d["profile"] = d.groupby(COVARIATES, sort=False).ngroup()
    return d


def dummies(d: pd.DataFrame, factors: list[str], ref: dict[str, str]) -> pd.DataFrame:
    return pd.concat([pd.get_dummies(d[f], prefix=f, prefix_sep=":", dtype=float).drop(columns=f"{f}:{ref[f]}") for f in factors], axis=1)


REF = {"duration": "7-8h", "quality": "good", "stress_g": "medium", "bmi_g": "normal", "occ_g": "engineering"}


# ---------------------------------------------------------------- estimation
def separated(X: np.ndarray, y: np.ndarray) -> bool:
    """Quasi-complete or complete separation by linear programming (Konis, 2007)."""
    s = np.where(y == 1, 1.0, -1.0)[:, None] * X
    r = linprog(-s.sum(0), A_ub=-s, b_ub=np.zeros(len(y)), bounds=[(-1, 1)] * X.shape[1], method="highs")
    return bool(-r.fun > 1e-7)


def firth(X: np.ndarray, y: np.ndarray, groups: np.ndarray | None = None, tol: float = 1e-8, it: int = 200):
    """Firth (1993) penalised logit; standard errors clustered by group when groups are given."""
    b = np.zeros(X.shape[1])
    for _ in range(it):
        p = 1 / (1 + np.exp(-np.clip(X @ b, -35, 35))); w = p * (1 - p); inv = np.linalg.inv((X * w[:, None]).T @ X)
        h = np.einsum("ij,jk,ik->i", X, inv, X) * w; score = X * (y - p + h * (.5 - p))[:, None]; step = inv @ score.sum(0)
        m = np.abs(step).max(); b = b + (step if m <= 2 else step * 2 / m)
        if m < tol: break
    else:
        raise RuntimeError("Firth iterations did not converge")
    if groups is None: return b, np.sqrt(np.diag(inv)), p
    s = pd.DataFrame(score).groupby(groups).sum().to_numpy(); g = len(s)
    return b, np.sqrt(np.diag(inv @ (s.T @ s) @ inv) * g / (g - 1)), p


def penalised_ll(X: np.ndarray, y: np.ndarray, b: np.ndarray) -> float:
    eta = np.clip(X @ b, -35, 35); p = 1 / (1 + np.exp(-eta)); w = p * (1 - p)
    return float((y * eta - np.log1p(np.exp(eta))).sum() + .5 * np.linalg.slogdet((X * w[:, None]).T @ X)[1])


def table(names, b, se, df=None):
    p = 2 * (stats.norm.sf(np.abs(b / se)) if df is None else stats.t.sf(np.abs(b / se), df))
    return {n: {"b": x, "se": s, "p": q} for n, x, s, q in zip(names, b, se, p)}


def fit_metrics(y, p, c=.5):
    a = (p > c).astype(int); tp, fn, fp, tn = [int(v) for v in ((a & y).sum(), ((1 - a) & y).sum(), (a & (1 - y)).sum(), ((1 - a) & (1 - y)).sum())]
    n = len(y); acc = (tp + tn) / n; pe = ((tp + fn) * (tp + fp) + (fp + tn) * (fn + tn)) / n ** 2
    return {"brier": brier_score_loss(y, np.clip(p, 0, 1)), "auc": roc_auc_score(y, p), "acc": acc, "kappa": (acc - pe) / (1 - pe), "tp": tp, "fn": fn, "fp": fp, "tn": tn}


def three_models(d, factors):
    """LPM, logit and probit with standard errors clustered by profile."""
    X = sm.add_constant(dummies(d, factors, REF)); y = d.y.to_numpy(); kw = dict(cov_type="cluster", cov_kwds={"groups": d.profile.to_numpy()}); out = {"separated": separated(X.to_numpy(), y)}
    ols = sm.OLS(y, X).fit(**kw); out["lpm"] = {"coef": table(X.columns, ols.params, ols.bse), "outside_01": int(((ols.fittedvalues < 0) | (ols.fittedvalues > 1)).sum()), **fit_metrics(y, ols.fittedvalues.to_numpy())}
    for nm, link in (("logit", sm.families.links.Logit()), ("probit", sm.families.links.Probit())):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore"); m = sm.GLM(y, X, family=sm.families.Binomial(link)).fit(**kw, maxiter=200)
        out[nm] = {"coef": table(X.columns, m.params, m.bse), "ll": m.llf, "aic": m.aic, **fit_metrics(y, np.asarray(m.fittedvalues))}
    b, se, p = firth(X.to_numpy(), y, d.profile.to_numpy()); out["firth"] = {"coef": table(X.columns, b, se), **fit_metrics(y, p)}
    return out


def wald_cluster(d, factor):
    """Wald F test that the disorder rate is equal across groups, clustered by profile (linear probability model)."""
    X = sm.add_constant(dummies(d, [factor], REF)); m = sm.OLS(d.y, X).fit(cov_type="cluster", cov_kwds={"groups": d.profile}, use_t=True)
    r = m.f_test(np.eye(X.shape[1])[1:]); return {"F": float(np.squeeze(r.fvalue)), "p": float(r.pvalue), "df": [X.shape[1] - 1, int(d.profile.nunique() - 1)]}


# ---------------------------------------------------------------- validation
def cv(X, y, groups, grouped: bool, reps: int = N_CV):
    """Repeated 5-fold out-of-fold probabilities; ridge-penalised logit (C = 1) on standardised predictors."""
    P = np.empty((reps, len(y))); rng = np.random.default_rng(SEED)
    for r in range(reps):
        if grouped:
            perm = rng.permutation(groups.max() + 1); order = rng.permutation(len(y)); folds = [(order[a], order[b]) for a, b in GroupKFold(5, shuffle=True, random_state=int(rng.integers(1e9))).split(X[order], y[order], perm[groups[order]])]
        else:
            folds = StratifiedKFold(5, shuffle=True, random_state=int(rng.integers(1e9))).split(X, y)
        for tr, te in folds:
            if X.shape[1] == 0: P[r, te] = y[tr].mean(); continue
            P[r, te] = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    m = {"auc": [roc_auc_score(y, p) for p in P], "brier": [brier_score_loss(y, p) for p in P], "logloss": [log_loss(y, p) for p in P], "acc": [((p > .5) == y).mean() for p in P]}
    return {k: float(np.mean(v)) for k, v in m.items()} | {"auc_sd": float(np.std(m["auc"]))}, P


def boot_diff(d, y, pa, pb, groups, rng):
    """Percentile interval for the Brier difference (a - b), resampling profiles."""
    e = pd.DataFrame({"g": groups, "e": ((pa - y) ** 2 - (pb - y) ** 2).mean(0), "n": 1.0}).groupby("g").sum().to_numpy(); k = len(e)
    i = rng.integers(0, k, (N_BOOT, k)); s = e[i].sum(1); v = s[:, 0] / s[:, 1]
    return {"diff": float(e[:, 0].sum() / e[:, 1].sum()), "ci": np.percentile(v, [2.5, 97.5]).tolist()}


def main(data: str, out: str) -> None:
    d = load(data); y = d.y.to_numpy(); g = d.profile.to_numpy(); rng = np.random.default_rng(SEED); res: dict = {}
    u = d.drop_duplicates(COVARIATES + ["disorder"]).reset_index(drop=True)
    by = d.groupby("profile"); size = by.size(); mixed = by.disorder.nunique()
    res["data"] = {"rows": len(d), "distinct_records": len(u), "profiles": int(size.size), "max_profile": int(size.max()), "median_profile": float(size.median()), "singletons": int((size == 1).sum()),
                   "mixed_profiles": int((mixed > 1).sum()), "states": d.disorder.value_counts().to_dict(), "rate": y.mean(), "rate_distinct": u.y.mean(),
                   "accuracy_ceiling": float(by.y.apply(lambda v: max(v.sum(), len(v) - v.sum())).sum() / len(d))}
    num = d[["age", "sleep_duration", "sleep_quality", "physical_activity", "stress", "heart_rate", "daily_steps"]]
    res["describe"] = num.describe().T.rename(columns={"25%": "q1", "50%": "median", "75%": "q3"}).to_dict("index")
    # two-way tables
    tw = {}
    for f in FACTORS:
        t = pd.crosstab(d[f], d.disorder)[["None", "Insomnia", "Sleep Apnea"]]; c = stats.chi2_contingency(t); tu = pd.crosstab(u[f], u.disorder)[["None", "Insomnia", "Sleep Apnea"]]; cu = stats.chi2_contingency(tu)
        tw[f] = {"levels": list(t.index), "counts": t.values.tolist(), "rate": d.groupby(f, observed=True).y.mean().tolist(), "rate_distinct": u.groupby(f, observed=True).y.mean().tolist(), "chi2": c.statistic, "df": c.dof, "p": c.pvalue,
                 "V": np.sqrt(c.statistic / len(d) / min(t.shape[0] - 1, 2)), "chi2_distinct": cu.statistic, "p_distinct": cu.pvalue, "wald": wald_cluster(d, f)}
    res["two_way"] = tw
    # risk ratios and odds ratios, highest against lowest group; intervals from a bootstrap over profiles
    rr = {}; idx = [np.flatnonzero(g == k) for k in range(g.max() + 1)]
    for f, (a, b) in {"duration": ("6-7h", "7-8h"), "quality": ("fair", "good"), "stress_g": ("high", "medium"), "bmi_g": ("overweight/obese", "normal")}.items():
        A, Bm = (d[f] == a).to_numpy(), (d[f] == b).to_numpy(); M = np.array([[(A[i] & (y[i] == 1)).sum(), A[i].sum(), (Bm[i] & (y[i] == 1)).sum(), Bm[i].sum()] for i in idx], float); s = M.sum(0)
        q = M[rng.integers(0, len(M), (N_BOOT, len(M)))].sum(1)
        def ratios(v):
            x1, n1, x2, n2 = (v.T + 0.0); h = .5; return ((x1 + h) / (n1 + 1)) / ((x2 + h) / (n2 + 1)), ((x1 + h) / (n1 - x1 + h)) / ((x2 + h) / (n2 - x2 + h))
        r, o = ratios(q)
        rr[f] = {"high": a, "low": b, "x1": int(s[0]), "n1": int(s[1]), "x2": int(s[2]), "n2": int(s[3]), "rr": s[0] / s[1] / (s[2] / s[3]), "or": s[0] / (s[1] - s[0]) / (s[2] / (s[3] - s[2])),
                 "rr_ci": np.percentile(r, [2.5, 97.5]).tolist(), "or_ci": np.percentile(o, [2.5, 97.5]).tolist()}
    res["ratios"] = rr
    # single-factor and three-factor models
    three = ["duration", "quality", "stress_g"]
    res["models"] = {f: three_models(d, [f]) for f in three} | {"three": three_models(d, three)}
    res["cell"] = pd.crosstab([d.quality, d.stress_g], d.y).reset_index().values.tolist()
    # extended model: BMI, age, gender, sleep duration, high stress
    def design(q):
        return pd.DataFrame({"const": 1.0, "bmi_high": (q.bmi_g == "overweight/obese").astype(float), "stress_high": (q.stress_g == "high").astype(float), "male": (q.gender == "Male").astype(float), "age10": q.age / 10, "sleep_hours": q.sleep_duration.astype(float)})
    ext = {}
    for nm, q in (("all", d), ("distinct", u)):
        X = design(q); Xa, yq, gq = X.to_numpy(), q.y.to_numpy(), q.profile.to_numpy(); b, se, p = firth(Xa, yq, gq); t = table(X.columns, b, se); full = penalised_ll(Xa, yq, b)
        for j, c in enumerate(X.columns[1:], 1):
            Z = np.delete(Xa, j, 1); bz, _, _ = firth(Z, yq); t[c]["lr"] = 2 * (full - penalised_ll(Z, yq, bz)); t[c] |= {"or": np.exp(b[j]), "ci": np.exp(b[j] + np.array([-1.96, 1.96]) * se[j]).tolist()}
        X1, X0 = Xa.copy(), Xa.copy(); X1[:, 1], X0[:, 1] = 1, 0; f = lambda Z: 1 / (1 + np.exp(-Z @ b)); S1, S0 = Xa.copy(), Xa.copy(); S1[:, 2], S0[:, 2] = 1, 0
        ext[nm] = {"n": len(q), "separated": separated(Xa, yq), "coef": t, "ame": {"bmi_high": float((f(X1) - f(X0)).mean()), "stress_high": float((f(S1) - f(S0)).mean())}, **fit_metrics(yq, p)}
    res["extended"] = ext
    res["bmi_strata"] = [{"bmi": k, "n": len(q), "rate": q.y.mean(), "by_duration": q.groupby("duration", observed=True).y.agg(["sum", "count"]).reset_index().values.tolist(), "by_stress": q.groupby("stress_g", observed=True).y.agg(["sum", "count"]).reset_index().values.tolist()} for k, q in d.groupby("bmi_g", observed=True)]
    # cross-validation
    def specs(q):
        E = design(q).drop(columns="const"); T = dummies(q, three, REF)
        return {"null": np.empty((len(q), 0)), "three factors": T.to_numpy(), "BMI only": E[["bmi_high"]].to_numpy(), "BMI + three factors": pd.concat([E[["bmi_high"]], T], axis=1).to_numpy(), "extended": E.to_numpy(),
                "extended + occupation": pd.concat([E, dummies(q, ["occ_g"], REF)], axis=1).to_numpy()}
    val, keep = {}, {}
    for nm, X in specs(d).items():
        gr, keep[nm] = cv(X, y, g, True); nv, _ = cv(X, y, g, False); ins = {}
        if X.shape[1]:
            p = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(X, y).predict_proba(X)[:, 1]; ins = {k: v for k, v in fit_metrics(y, p).items() if k in ("auc", "brier", "acc")}
        val[nm] = {"k": X.shape[1], "in_sample": ins, "naive": nv, "grouped": gr}
    for nm, X in specs(u).items():
        val[nm]["distinct"], _ = cv(X, u.y.to_numpy(), u.profile.to_numpy(), True)
    res["cv"] = val
    res["brier_diff"] = {f"{a} - {b}": boot_diff(d, y, keep[a], keep[b], g, rng) for a, b in (("BMI only", "three factors"), ("extended", "BMI only"), ("extended", "three factors"), ("extended + occupation", "extended"), ("three factors", "null"))}
    # three states: multinomial logit, grouped cross-validation
    lab = d.disorder.map({"None": 0, "Insomnia": 1, "Sleep Apnea": 2}).to_numpy(); X = specs(d)["extended + occupation"]; Xe = specs(d)["extended"]; mn = {}
    for nm, Z in (("extended", Xe), ("extended + occupation", X)):
        conf = np.zeros((3, 3))
        for r in range(N_CV):
            for tr, te in GroupKFold(5, shuffle=True, random_state=r).split(Z, lab, g):
                p = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(Z[tr], lab[tr]).predict(Z[te]); np.add.at(conf, (lab[te], p), 1)
        conf /= N_CV; mn[nm] = {"acc": np.trace(conf) / len(d), "conf": conf.tolist(), "recall": (np.diag(conf) / conf.sum(1)).tolist()}
    res["multinomial"] = mn
    res["bmi_by_occupation"] = {k: [int(q.y.sum()), int((q.bmi_g != "normal").sum()), len(q)] for k, q in d.groupby("occupation")}

    def conv(o):
        if isinstance(o, dict): return {str(k): conv(v) for k, v in o.items()}
        if isinstance(o, (list, tuple, np.ndarray)): return [conv(v) for v in o]
        if isinstance(o, (bool, np.bool_)): return bool(o)
        if isinstance(o, (float, np.floating)): return None if not np.isfinite(o) else float(f"{o:.10g}")
        return int(o) if isinstance(o, np.integer) else o

    Path(out).mkdir(parents=True, exist_ok=True); f = Path(out, "sleep_results.json"); f.write_text(json.dumps(conv(res), indent=1), encoding="utf-8"); print("written", f)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="../data/sleep_health_lifestyle.csv"); ap.add_argument("--out", default="results")
    a = ap.parse_args(); main(a.data, a.out)
