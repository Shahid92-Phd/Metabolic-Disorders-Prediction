"""
Stage 1 - development-set analyses (nested CV). The held-out test set is NOT touched here.

  python run_dev.py OB|DB|MS|HT

Design (second revision):
  * Outer stratified 5-fold CV on the 70% development set; inner stratified 3-fold grid search.
  * For every outer fold, the 12 candidates are ranked by their INNER-CV MCC on that fold's training
    part only; the stack evaluated on the outer validation fold is built from the learners selected in
    that fold. Learner selection is therefore part of the evaluated procedure and never sees the
    outer validation fold.
  * Recursive feature elimination (ablation) is run with preprocessing (and SMOTE) refitted inside every
    internal RFE-CV fold.

Outputs (outputs/<NAME>_*):
  split.npz              train/test indices of the stratified 70:30 split
  dev_candidates.csv     outer-fold metrics (+ inner-CV MCC) of the 12 tuned candidate learners
  dev_params.json        per-outer-fold selected hyperparameters
  selection.json         ranking on the whole development set (used for the final model only)
  dev_fold_selection.json  learners selected inside each outer training fold
  dev_stacks.csv         outer-fold metrics of stacking variants (ablation)
  dev_rfe.json           predictors kept by the corrected in-fold RFE in each outer fold
  fold_stacks.joblib     fitted outer-fold primary stacks (for SHAP stability)
"""
import os, sys, json, time
import numpy as np, pandas as pd, joblib
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.ensemble import StackingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.base import clone
from sklearn import metrics as Mx
from common import (load, learners, make_pipe, compute_metrics, scores_of, mcc_scorer, SEED, OUTDIR)

NAME = sys.argv[1]
OUT = OUTDIR + f"{NAME}_"
OUTER_K, INNER_K, STACK_K = 5, 3, 5
X, y, spec = load(NAME)
K = y.nunique()
idx = np.arange(len(y))
tr, te = train_test_split(idx, test_size=0.30, stratify=y, random_state=SEED)
np.savez(OUT + "split.npz", train=tr, test=te)
Xd, yd = X.iloc[tr].reset_index(drop=True), y.iloc[tr].reset_index(drop=True)
cols = list(X.columns)
L = learners()
NAMES = list(L)
outer = StratifiedKFold(OUTER_K, shuffle=True, random_state=SEED)
folds = list(outer.split(Xd, yd))
t0 = time.time()


def evaluate(model, Xt, yt):
    pred = model.predict(Xt)
    sc = scores_of(model, Xt)
    proba = hasattr(model, "predict_proba") and not (
        hasattr(model, "named_steps") and type(model.named_steps["clf"]).__name__ == "RidgeClassifier")
    return compute_metrics(yt, pred, sc, K, proba=proba)


# ------------------------------------------------ 1. nested CV of the 12 candidates
rows, params = [], {n: [] for n in L}
for f, (a, b) in enumerate(folds):
    for n, (est, grid) in L.items():
        gs = GridSearchCV(make_pipe(spec, cols, est), {f"clf__{k}": v for k, v in grid.items()},
                          cv=StratifiedKFold(INNER_K, shuffle=True, random_state=SEED),
                          scoring=mcc_scorer(), n_jobs=2, refit=True)
        gs.fit(Xd.iloc[a], yd.iloc[a])
        m = evaluate(gs.best_estimator_, Xd.iloc[b], yd.iloc[b])
        rows.append({"model": n, "fold": f, "inner_MCC": gs.best_score_, **m})
        params[n].append({k.replace("clf__", ""): v for k, v in gs.best_params_.items()})
    print(f"[{NAME}] candidates fold {f} done  {time.time()-t0:.0f}s", flush=True)
cand = pd.DataFrame(rows)
cand.to_csv(OUT + "dev_candidates.csv", index=False)
json.dump(params, open(OUT + "dev_params.json", "w"), indent=1, default=str)

# Ranking on the whole development set - used ONLY to choose the base learners of the final model
rank = (cand.groupby("model")[["MCC", "ROC-AUC"]].mean().sort_values(["MCC", "ROC-AUC"], ascending=False))
order = list(rank.index)
json.dump({"order": order, "top6": order[:6]}, open(OUT + "selection.json", "w"), indent=1)

# Fold-internal ranking: inner-CV MCC on the outer TRAINING part of each fold (ties: candidate order)
fold_order = []
for f in range(OUTER_K):
    c = cand[cand.fold == f].set_index("model")["inner_MCC"]
    fold_order.append(sorted(NAMES, key=lambda n: (-c[n], NAMES.index(n))))
json.dump([{"fold": f, "ranking": o, "top6": o[:6], "top3": o[:3]} for f, o in enumerate(fold_order)],
          open(OUT + "dev_fold_selection.json", "w"), indent=1)
print(f"[{NAME}] whole-development ranking: {order}", flush=True)
for f, o in enumerate(fold_order):
    print(f"[{NAME}] fold {f} inner-CV top-6: {o[:6]}", flush=True)


# ------------------------------------------------ 2. corrected RFE-CV (preprocessing refitted inside RFE folds)
def owner(name):
    return next(c for c in sorted(cols, key=len, reverse=True) if name == c or name.startswith(c + "_"))


def rfe_path(Xa, ya, cur, Xv=None, yv=None, stop=3):
    """Backward elimination on raw predictors. At each step the full pipeline (preprocessing, SMOTE, RF)
    is fitted on Xa only; importances of encoded columns are summed back to their raw predictor."""
    cur = list(cur); scores, steps = {}, []
    while True:
        rf = RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=2)
        p = make_pipe(spec, cur, rf).fit(Xa[cur], ya)
        if Xv is not None:
            scores[len(cur)] = Mx.matthews_corrcoef(yv, p.predict(Xv[cur]))
        steps.append(list(cur))
        if len(cur) <= stop:
            break
        imp = pd.Series(p.named_steps["clf"].feature_importances_,
                        index=[owner(n) for n in p.named_steps["pre"].get_feature_names_out()]).groupby(level=0).sum()
        cur.remove(imp.reindex(cur).idxmin())
    return scores, steps


def rfecv(Xa, ya):
    inner = StratifiedKFold(INNER_K, shuffle=True, random_state=SEED)
    sc = []
    for ia, ib in inner.split(Xa, ya):
        s, _ = rfe_path(Xa.iloc[ia], ya.iloc[ia], cols, Xa.iloc[ib], ya.iloc[ib])
        sc.append(s)
    mean = pd.DataFrame(sc).mean()
    n_best = int(mean[mean == mean.max()].index.min())          # fewest predictors among the best
    _, steps = rfe_path(Xa, ya, cols, stop=n_best)
    kept = next(s for s in steps if len(s) == n_best)
    return kept, mean.to_dict()


# ------------------------------------------------ 3. stacking variants (ablation, fold-internal selection)
def stack(names, fold, tuned=True, smote=None, sampler=None, cols_=None):
    cols_ = cols_ or cols
    ests = []
    for n in names:
        est = clone(L[n][0])
        if tuned:
            est.set_params(**params[n][fold])
        ests.append((n, make_pipe(spec, cols_, est, smote=smote, sampler=sampler)))
    return StackingClassifier(ests, final_estimator=LogisticRegression(max_iter=3000),
                              cv=StratifiedKFold(STACK_K, shuffle=True, random_state=SEED),
                              stack_method="auto", n_jobs=2)


PRIMARY = "Top-6 stack (fold-internal selection)"
srows, fold_models, rfe_sel = [], [], []
for f, (a, b) in enumerate(folds):
    t6, t3 = fold_order[f][:6], fold_order[f][:3]
    variants = {PRIMARY: dict(names=t6),
                "Top-3 stack (fold-internal selection)": dict(names=t3),
                "All-12 stack": dict(names=NAMES),
                "Top-6 stack, untuned": dict(names=t6, tuned=False)}
    if spec["smote"]:
        variants["Top-6 stack, no SMOTE"] = dict(names=t6, smote=False)
        if spec["binary"] or spec["nominal"]:
            variants["Top-6 stack, SMOTE-NC"] = dict(names=t6, sampler="smotenc")
    variants["Top-6 stack + in-fold RFE (corrected)"] = dict(names=t6, rfe=True)
    variants["Top-6 stack, selection on all folds (previous design)"] = dict(names=order[:6])
    for v, kw in variants.items():
        kw = dict(kw); cols_ = cols
        if kw.pop("rfe", False):
            cols_, cv_scores = rfecv(Xd.iloc[a].reset_index(drop=True), yd.iloc[a].reset_index(drop=True))
            rfe_sel.append({"fold": f, "kept": cols_, "dropped": [c for c in cols if c not in cols_],
                            "inner_cv_mcc_by_size": cv_scores})
        model = stack(fold=f, cols_=cols_, **kw).fit(Xd.iloc[a][cols_], yd.iloc[a])
        m = compute_metrics(yd.iloc[b], model.predict(Xd.iloc[b][cols_]),
                            scores_of(model, Xd.iloc[b][cols_]), K)
        srows.append({"model": v, "fold": f, "learners": " ".join(kw["names"]), **m})
        if v == PRIMARY:
            fold_models.append({"model": model, "test_idx": b, "train_idx": a})
    print(f"[{NAME}] stacks fold {f} done  {time.time()-t0:.0f}s", flush=True)
stacks = pd.DataFrame(srows)
stacks.to_csv(OUT + "dev_stacks.csv", index=False)
json.dump(rfe_sel, open(OUT + "dev_rfe.json", "w"), indent=1)
joblib.dump(fold_models, OUT + "fold_stacks.joblib", compress=3)
print(f"[{NAME}] DONE {time.time()-t0:.0f}s")
print(pd.concat([cand, stacks]).groupby("model")[["MCC", "ROC-AUC", "Accuracy"]].mean()
      .sort_values("MCC", ascending=False).round(4))
