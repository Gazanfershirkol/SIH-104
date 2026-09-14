"""Research-only, deterministic binary-classification metrics for the AASIST
baseline evaluator. Numpy-only (no sklearn) so results are reproducible and
depend only on the score arrays and labels.

Score convention used throughout: higher ``score`` = stronger *spoof* evidence.
The primary AASIST score is therefore ``-margin`` (margin = bona_fide - spoof),
so that large positive scores mean confident spoof. All thresholds below are
named ``tau`` and sweep over the score axis.

Metrics implemented here (all pure functions of ``labels`` + ``scores``):
  * eer              proportional (interpolated) equal error rate
  * min_dcf          minimum detection cost function (ASVspoof-style primary)
  * roc_auc          trapezoid ROC AUC
  * far_frr          FAR/FRR against explicit thresholds (used for minDCF sweep)
  * confusion_matrix integer confusion at a threshold
  * score_summary    distribution summary for a score array
  * latency_summary  median/p95/mean of an ms array
  * det_curve        ROC curve pairs at every distinct threshold

Everything returns plain floats / numpy types so CSV and txt serialization are
trivial. No randomness is used anywhere.
"""

from __future__ import annotations

import numpy as np

# ASVspoof 2019-style detection cost function parameters.
MIN_DCF_P_TARGET = 0.01
MIN_DCF_C_MISS = 1.0
MIN_DCF_C_FA = 1.0
EPS = 1e-12


def _as_arrays(labels, scores):
    labels = np.asarray(labels, dtype=float).ravel()
    scores = np.asarray(scores, dtype=float).ravel()
    if labels.shape != scores.shape:
        raise ValueError(
            f"labels and scores must have equal length: {labels.shape} vs {scores.shape}"
        )
    return labels, scores


def _check_binary(labels):
    uniq = np.unique(labels)
    if not np.all((uniq == 0) | (uniq == 1)):
        raise ValueError(
            f"labels must be binary 0/1 (1 = spoof); got unique {uniq.tolist()}"
        )


def _operating_points(labels, scores):
    """Return (thresholds, FAR, FRR) arrays for running thresholds.

    Higher score = more spoof evidence; prediction is ``score >= tau``.
    Thresholds are all distinct score values (descending) plus two sentinels
    (above max => predict nothing; below min => predict everything). Every
    threshold is scanned explicitly, so tied scores produce well-defined
    (FAR, FRR) points without depending on a sample ordering.
    """
    labels, scores = _as_arrays(labels, scores)
    _check_binary(labels)
    n_neg = max(1, int((labels == 0).sum()))
    n_pos = max(1, int((labels == 1).sum()))
    uniq = np.sort(np.unique(scores))[::-1]
    if uniq.size == 0:
        return np.array([]), np.array([]), np.array([])
    thr = np.empty(uniq.size + 2, dtype=float)
    thr[0] = uniq[0] + 1.0
    thr[1:-1] = uniq
    thr[-1] = uniq[-1] - 1.0
    far = np.empty(thr.size, dtype=float)
    frr = np.empty(thr.size, dtype=float)
    for i, t in enumerate(thr):
        pred = (scores >= t).astype(int)
        fp = int(((labels == 0) & (pred == 1)).sum())
        fn = int(((labels == 1) & (pred == 0)).sum())
        far[i] = fp / n_neg
        frr[i] = fn / n_pos
    return thr, far, frr


def detection_points(labels, scores):
    """Return (thresholds, TPR, SPA) at every distinct operating point.

    TPR = attack detection rate (spoof correctly flagged); SPA = spoof false
    alarm on genuine. Identical geometry to ``roc_curve``; kept as a named
    alias for readability.
    """
    labels, scores = _as_arrays(labels, scores)
    thr, far, frr = roc_curve(labels, scores)
    return thr, 1.0 - frr, far


def roc_curve(labels, scores):
    """Return (thresholds, FAR, FRR) at every distinct operating threshold."""
    return _operating_points(labels, scores)


def eer_with_threshold(labels, scores):
    """Return (EER, tau) at the FAR==FRR crossing threshold.

    EER is the proportional interpolation of the FAR/FRR crossing; tau is the
    corresponding score threshold in the same interpolation. Falls back to the
    closest operating point when no exact sign change exists (yielding the
    midpoint error rate; ta is then that point's threshold).
    """
    labels, scores = _as_arrays(labels, scores)
    if labels.size == 0:
        return float("nan"), float("nan")
    thr, far, frr = roc_curve(labels, scores)
    if thr.size < 2:
        return float("nan"), float("nan")
    d = frr - far
    sig = np.sign(d)
    idx = np.where(sig[:-1] != sig[1:])[0]  # sign-change neighbours
    if idx.size > 0:
        i = int(idx[0])
        f1, f2 = far[i], far[i + 1]
        r1, r2 = frr[i], frr[i + 1]
        denom = (f2 - f1) - (r2 - r1)
        if denom == 0:
            alpha = 0.5
        else:
            alpha = float(np.clip((r1 - f1) / denom, 0.0, 1.0))
        e = f1 + alpha * (f2 - f1)
        tau = thr[i] + alpha * (thr[i + 1] - thr[i])
        return float(e), float(tau)
    i = int(np.argmin(np.abs(d)))
    return float((far[i] + frr[i]) / 2.0), float(thr[i])


def eer(labels, scores):
    """Equal error rate: proportional interpolation of the FAR==FRR crossing.

    Falls back to the midpoint of the closest operating point when no exact
    sign change exists (e.g. tied scores), which yields EER = 0.5 for a
    perfectly non-informative score distribution.
    """
    e, _ = eer_with_threshold(labels, scores)
    return e


def _average_ranks(x):
    """1-based ranks with ties receiving the average of consecutive ranks."""
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(x.size, dtype=float)
    r[order] = np.arange(1, x.size + 1, dtype=float)
    s = x[order]
    groups = np.flatnonzero(np.r_[True, s[1:] != s[:-1], True])
    for a, b in zip(groups[:-1], groups[1:]):
        if b - a > 1:
            avg = float(np.mean(r[order[a:b]]))
            r[order[a:b]] = avg
    return r


def roc_auc(labels, scores):
    """Exact ROC AUC via the Mann-Whitney U statistic.

    Handles tied scores by average ranks; equivalent to the empirical ROC
    (AUC = P(spoof_score > genuine_score) + 0.5 * P(tie)).
    """
    labels, scores = _as_arrays(labels, scores)
    if labels.size == 0:
        return float("nan")
    r = _average_ranks(scores)
    pos = r[labels == 1]
    n_pos = pos.size
    n_neg = int((labels == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    u = pos.sum() - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def far_frr(labels, scores, tau):
    """FAR and FRR at a fixed threshold tau (higher score = spoof)."""
    labels, scores = _as_arrays(labels, scores)
    pred = (scores >= tau).astype(int)
    n_neg = max(1, int((labels == 0).sum()))
    n_pos = max(1, int((labels == 1).sum()))
    far = float(((labels == 0) & (pred == 1)).sum() / n_neg)
    frr = float(((labels == 1) & (pred == 0)).sum() / n_pos)
    return far, frr


def confusion_matrix(labels, scores, tau):
    """[[tn, fp], [fn, tp]] in (actual rows, predicted cols); 1 = spoof."""
    labels, scores = _as_arrays(labels, scores)
    pred = (scores >= tau).astype(int)
    tn = int(((labels == 0) & (pred == 0)).sum())
    fp = int(((labels == 0) & (pred == 1)).sum())
    fn = int(((labels == 1) & (pred == 0)).sum())
    tp = int(((labels == 1) & (pred == 1)).sum())
    return np.array([[tn, fp], [fn, tp]], dtype=int)


def min_dcf(labels, scores, p_target=MIN_DCF_P_TARGET,
            c_miss=MIN_DCF_C_MISS, c_fa=MIN_DCF_C_FA):
    """Minimum detection cost function over all operating thresholds.

    DCF(tau) = c_miss * p_target * FRR(tau)
             + c_fa   * (1 - p_target) * FAR(tau)
    Mirror the ASVspoof 2019 primary metric (unnormalized C_det^min). Returns
    the minimum value computed over the DET points plus the tau that achieves it.
    """
    labels, scores = _as_arrays(labels, scores)
    if labels.size == 0:
        return float("nan"), float("nan")
    thr, far, frr = roc_curve(labels, scores)
    cost = c_miss * p_target * frr + c_fa * (1.0 - p_target) * far
    i = int(np.argmin(cost))
    return float(cost[i]), float(thr[i])


def score_summary(scores):
    """Distribution summary of a score array (higher = more spoof)."""
    scores = np.asarray(scores, dtype=float).ravel()
    if scores.size == 0:
        return {"n": 0, "mean": float("nan"), "median": float("nan"),
                "p90": float("nan"), "min": float("nan"), "max": float("nan"),
                "std": float("nan")}
    return {
        "n": int(scores.size),
        "mean": float(np.mean(scores)),
        "median": float(np.median(scores)),
        "p90": float(np.percentile(scores, 90)),
        "min": float(np.min(scores)),
        "max": float(np.max(scores)),
        "std": float(np.std(scores)),
    }


def latency_summary(ms):
    """median/p95/mean/p99 of an ms array (per-inference latency)."""
    ms = np.asarray(ms, dtype=float).ravel()
    if ms.size == 0:
        return {"n": 0, "median": float("nan"), "p95": float("nan"),
                "mean": float("nan"), "p99": float("nan")}
    return {
        "n": int(ms.size),
        "median": float(np.median(ms)),
        "p95": float(np.percentile(ms, 95)),
        "mean": float(np.mean(ms)),
        "p99": float(np.percentile(ms, 99)),
    }