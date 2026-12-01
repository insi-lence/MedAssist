"""Rebuild the fitted model and the evaluation report from the bundled UCI file."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import train_test_split, StratifiedKFold, LeaveOneGroupOut

from settings import ROOT, LABELS

SEED = 42
SOURCE = ROOT / "data" / "diagnosis.data"


def load_cases():
    cases = {}
    rows = 0
    with SOURCE.open(encoding="utf-16") as stream:
        for row in csv.reader(stream, delimiter="\t"):
            if not row:
                continue
            if len(row) != 8 or any(v not in ("yes", "no") for v in row[1:]):
                raise ValueError("Unexpected UCI record")
            bits = [int(v == "yes") for v in row[1:]]
            features = (float(row[0].replace(",", ".")), *bits[:5])
            labels = tuple(bits[5:])
            if features in cases and cases[features] != labels:
                raise ValueError("Conflicting labels")
            cases[features] = labels
            rows += 1
    return np.array(list(cases)), np.array(list(cases.values())), rows


def forest(depth):
    return RandomForestClassifier(n_estimators=80, max_depth=depth, min_samples_leaf=2,
                                  random_state=SEED, n_jobs=1)


def scores(y, pred, prob):
    return dict(exact=float(accuracy_score(y, pred)), macro_f1=float(f1_score(y, pred, average="macro", zero_division=0)),
                auc=float(roc_auc_score(y, prob, average="macro")),
                confusion=[confusion_matrix(y[:, i], pred[:, i], labels=[0, 1]).tolist() for i in range(2)])


def fit():
    x, y, raw_count = load_cases()
    idx = np.arange(len(y))
    strata = 2 * y[:, 0] + y[:, 1]
    train, test = train_test_split(idx, test_size=0.25, stratify=strata, random_state=SEED)
    folds = list(StratifiedKFold(4, shuffle=True, random_state=SEED).split(train, strata[train]))
    cv = {}
    for depth in [2, 4, 6]:
        vals = []
        for a, b in folds:
            estimator = forest(depth).fit(x[train[a]], y[train[a]])
            vals.append(f1_score(y[train[b]], estimator.predict(x[train[b]]), average="macro", zero_division=0))
        cv[depth] = float(np.mean(vals))
    depth = max(cv, key=cv.get)
    model = forest(depth).fit(x[train], y[train])
    probs = np.column_stack([p[:, 1] for p in model.predict_proba(x[test])])
    baseline = np.tile(y[train].mean(axis=0), (len(test), 1))

    # An additional stress test holds out whole combinations of binary symptoms.
    # Its fixed depth is specified independently of this test and the main selection.
    groups = x[:, 1:].astype(int) @ (2 ** np.arange(5))
    group_pred = np.zeros_like(y)
    group_prob = np.zeros_like(y, dtype=float)
    for a, b in LeaveOneGroupOut().split(x, y, groups):
        alt = forest(4).fit(x[a], y[a])
        group_pred[b] = alt.predict(x[b])
        group_prob[b] = np.column_stack([p[:, 1] for p in alt.predict_proba(x[b])])
    report = dict(raw=raw_count, unique=len(x), train=len(train), test=len(test), seed=SEED,
                  trees=80, depth=depth, validation=cv,
                  labels=LABELS, positive=y.sum(axis=0).tolist(),
                  temperature=[float(x[:,0].min()),float(x[:,0].max())],
                  model=scores(y[test], model.predict(x[test]), probs),
                  baseline=scores(y[test], baseline > .5, baseline),
                  groups=len(set(groups)), grouped=scores(y, group_pred, group_prob),
                  sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest())
    dest = ROOT / "model"
    dest.mkdir(exist_ok=True)
    joblib.dump({"model": model, "background": x[train]}, dest / "forest.joblib", compress=3)
    (dest / "evaluation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps(report, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    fit()
