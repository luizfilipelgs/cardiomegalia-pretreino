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


def auc_rows(scores, labels):
    """AUC de cada linha de `scores` (k, n) pelos postos médios (Mann-Whitney), com empates."""
    from scipy.stats import rankdata
    labels = np.asarray(labels).astype(bool)
    m, n = labels.sum(), (~labels).sum()
    ranks = rankdata(scores, axis=1)
    return (ranks[:, labels].sum(axis=1) - m * (m + 1) / 2) / (m * n)


def delong_test(labels, scores_a, scores_b):
    """DeLong para duas AUCs correlacionadas no mesmo conjunto (versão rápida de Sun e Xu, 2014)."""
    from scipy.stats import norm, rankdata
    labels = np.asarray(labels).astype(bool)
    s = np.vstack([scores_a, scores_b])
    pos, neg = s[:, labels], s[:, ~labels]
    m, n = pos.shape[1], neg.shape[1]
    tz = rankdata(np.hstack([pos, neg]), axis=1)
    tx, ty = rankdata(pos, axis=1), rankdata(neg, axis=1)
    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1) / (2 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1 - (tz[:, m:] - ty) / m
    cov = np.cov(v01) / m + np.cov(v10) / n
    var_diff = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    z = (aucs[0] - aucs[1]) / np.sqrt(var_diff)
    return float(aucs[0]), float(aucs[1]), float(np.sqrt(var_diff)), float(2 * norm.sf(abs(z)))
