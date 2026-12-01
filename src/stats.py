import numpy as np
from sklearn.metrics import roc_auc_score


def stratified_bootstrap_indices(labels, n_resamples, seed):
    """Reamostras com reposição, separadas por classe; reutilizar as mesmas para todos os modelos."""
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    pos, neg = np.flatnonzero(labels == 1), np.flatnonzero(labels == 0)
    return [np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]) for _ in range(n_resamples)]


def bootstrap_auc_ci(labels, scores, resamples, level):
    labels, scores = np.asarray(labels), np.asarray(scores)
    aucs = np.array([roc_auc_score(labels[i], scores[i]) for i in resamples])
    alpha = (1 - level) / 2
    return float(np.quantile(aucs, alpha)), float(np.quantile(aucs, 1 - alpha))
