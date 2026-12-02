"""
Obesity: sensitivity analysis restricted to the real (survey-collected) records.

  python run_obesity_real.py          (requires run_dev.py OB and run_final.py OB)

Identification of real records. According to the dataset authors, 23% of the 2111 records were collected
by survey and 77% generated with SMOTE. In the distributed file the first 498 records (23.6%) have integer
values for every survey item (age and the FCVC, NCP, CH2O, FAF and TUE scales), as expected for
questionnaire answers, whereas 98.9% of the remaining records contain non-integer values produced by
interpolation. All 287 normal-weight records lie in the first 498 rows. These 498 records are treated as
the real subset.

Analyses (same 70:30 split; the test records are never used for fitting):
  A. primary 7-class stack (trained on real + synthetic development records) evaluated on real test records;
  B. the same with height and weight excluded;
  C. stacks trained AND tested on real records only, with 4 classes (underweight, normal, overweight I-II,
     obesity I-III) because obesity II and III contain only 11 and 3 real records; with and without
     height and weight.
"""
import json, numpy as np, pandas as pd, joblib
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.base import clone
from sklearn import metrics as Mx
from common import load, learners, make_pipe, compute_metrics, mcc_scorer, SEED, OUTDIR

OUT = OUTDIR + "OB_"
X, y, spec = load("OB")
n = len(X)
REAL_N = 498
real = np.arange(n) < REAL_N
SURVEY = ["AG", "FV", "NM", "CW", "FA", "TD"]
isint = np.all([np.isclose(X[c], np.round(X[c])) for c in SURVEY], axis=0)
sp = np.load(OUT + "split.npz"); tr, te = sp["train"], sp["test"]
top6 = json.load(open(OUT + "selection.json"))["top6"]
L = learners()
res = {"identification": {
    "real_records": int(real.sum()), "share": float(real.mean()),
    "first_498_all_integer_survey_items": float(isint[real].mean()),
    "remaining_records_with_non_integer_item": float((~isint[~real]).mean()),
    "class_counts_real": y[real].map(dict(enumerate(spec["classes"]))).value_counts().to_dict(),
    "test_real": int(real[te].sum()), "dev_real": int(real[tr].sum())}}
COLLAPSE = {0: 0, 1: 1, 2: 2, 3: 2, 4: 3, 5: 3, 6: 3}
C4 = ["Underweight", "Normal weight", "Overweight (I-II)", "Obesity (I-III)"]


def boot(yt, pred, sc, K, B=1000):
    rng = np.random.default_rng(SEED); out = []
    for _ in range(B):
        i = rng.integers(0, len(yt), len(yt))
        if len(np.unique(yt[i])) < K:
            continue
        try:
            out.append(compute_metrics(yt[i], pred[i], sc[i], K))
        except ValueError:
            continue
    d = pd.DataFrame(out)
    return d.quantile(.025).to_dict(), d.quantile(.975).to_dict()


def summarise(label, yt, pred, P, K):
    present = np.unique(yt)
    if len(present) < K:                       # classes absent from the real test subset
        keep = list(present)
        P = P[:, keep] / P[:, keep].sum(1, keepdims=True)
        mp = {c: i for i, c in enumerate(keep)}
        yt = np.array([mp[v] for v in yt]); pred = np.array([mp.get(v, -1) for v in pred]); K = len(keep)
    m = compute_metrics(yt, pred, P, K)
    lo, hi = boot(yt, pred, P, K)
    print(f"{label}: n={len(yt)} acc={m['Accuracy']:.3f} MCC={m['MCC']:.3f} AUC={m.get('ROC-AUC', np.nan):.3f}", flush=True)
    return {"label": label, "n": int(len(yt)), "metrics": m, "lo": lo, "hi": hi}


def tune_build(cols_, Xa, ya, K):
    best = {}
    for nme in top6:
        est, grid = L[nme]
        gs = GridSearchCV(make_pipe(spec, cols_, est), {f"clf__{k}": v for k, v in grid.items()},
                          cv=StratifiedKFold(5, shuffle=True, random_state=SEED), scoring=mcc_scorer(),
                          n_jobs=2).fit(Xa[cols_], ya)
        best[nme] = {k.replace("clf__", ""): v for k, v in gs.best_params_.items()}
    ests = [(nme, make_pipe(spec, cols_, clone(L[nme][0]).set_params(**best[nme]))) for nme in top6]
    st = StackingClassifier(ests, final_estimator=LogisticRegression(max_iter=3000),
                            cv=StratifiedKFold(5, shuffle=True, random_state=SEED), n_jobs=2)
    return st.fit(Xa[cols_], ya), best


cols = list(X.columns); noanthro = [c for c in cols if c not in ("HT", "WT")]
te_real = te[real[te]]; tr_real = tr[real[tr]]
Xt, yt = X.iloc[te_real], y.iloc[te_real].values
R = []
# A. primary model on real test records (7 classes, then collapsed to 4)
prim = joblib.load(OUT + "final_stack.joblib")
P = prim.predict_proba(Xt)
R.append(summarise("A. Primary model (real + synthetic training), real test records, 7 classes", yt, P.argmax(1), P, 7))
P4 = np.stack([P[:, [k for k, v in COLLAPSE.items() if v == j]].sum(1) for j in range(4)], 1)
y4 = np.array([COLLAPSE[v] for v in yt])
R.append(summarise("A. Primary model, real test records, collapsed to 4 classes", y4, P4.argmax(1), P4, 4))
# B. without height and weight (trained on real + synthetic development records)
Xd, yd = X.iloc[tr].reset_index(drop=True), y.iloc[tr].reset_index(drop=True)
mB, _ = tune_build(noanthro, Xd, yd, 7)
PB = mB.predict_proba(Xt[noanthro])
R.append(summarise("B. Without height and weight (real + synthetic training), real test records, 7 classes",
                   yt, PB.argmax(1), PB, 7))
allt = X.iloc[te]; PBall = mB.predict_proba(allt[noanthro]); ysyn = y.iloc[te].values
syn_mask = ~real[te]
R.append(summarise("B. Without height and weight, synthetic test records, 7 classes",
                   ysyn[syn_mask], PBall[syn_mask].argmax(1), PBall[syn_mask], 7))
# C. real-only training and testing, 4 classes
Xr, yr = X.iloc[tr_real].reset_index(drop=True), y.iloc[tr_real].map(COLLAPSE).reset_index(drop=True)
for lab, cs in [("all 13 predictors", cols), ("without height and weight", noanthro)]:
    mC, bC = tune_build(cs, Xr, yr, 4)
    PC = mC.predict_proba(Xt[cs])
    r = summarise(f"C. Real-only training and testing, 4 classes, {lab}", y4, PC.argmax(1), PC, 4)
    r["params"] = bC; R.append(r)
res["analyses"] = R
res["class_counts_4"] = {"development_real": pd.Series(yr).value_counts().sort_index().tolist(),
                         "test_real": pd.Series(y4).value_counts().sort_index().tolist(), "classes": C4}
json.dump(res, open(OUT + "real_records.json", "w"), indent=1, default=float)
print("DONE")
