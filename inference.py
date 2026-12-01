from math import comb

import numpy as np

from settings import FEATURES, LABELS


def explain(artifact, case):
    """Exact interventional Shapley values for two model outputs, with the training set as background."""
    model, background = artifact["model"], artifact["background"]
    values = np.asarray(case, dtype=float)
    n = len(FEATURES)
    masks = np.arange(2**n)
    selected = ((masks[:, None] >> np.arange(n)) & 1).astype(bool)
    hybrids = np.where(selected[:, None, :], values, background[None, :, :])
    predictions = model.predict_proba(hybrids.reshape(-1, n))
    means = np.stack([p[:, 1].reshape(len(masks), len(background)).mean(axis=1) for p in predictions], axis=1)
    contributions = np.zeros((n, len(LABELS)))
    for feature in range(n):
        bit = 1 << feature
        for mask in range(2**n):
            if not mask & bit:
                weight = 1 / (n * comb(n - 1, mask.bit_count()))
                contributions[feature] += weight * (means[mask | bit] - means[mask])
    rows = [dict(label=label, score=float(means[-1, i]), base=float(means[0, i]),
                 contributions=dict(zip(FEATURES, contributions[:, i].tolist()))) for i, label in enumerate(LABELS)]
    return sorted(rows, key=lambda row: -row["score"])
