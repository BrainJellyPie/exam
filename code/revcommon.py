"""Shared helpers for the analysis of the revision results: loading, dataset-level aggregation, ranks and tests,
cross-fitted label adjustments, and calibration summaries."""
import os, sys, json, glob, functools
import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(__file__))
from aggregate import DATASETS, CARD_METHODS, LEARNERS
from run_tilt import DELTAS

ROOT = os.path.join(os.path.dirname(__file__), '..', 'results_rev')
PARTIAL = '--partial' in sys.argv
NSEEDS = 20
BASE = [m for m in CARD_METHODS if m != 'EXAM']
REC_CONDS = ['MCAR@0.4', 'MAR@0.4', 'MNAR-normal@0.4', 'MNAR-abnormal@0.4', 'MNAR-mixed@0.4', 'Panel@0.4']
RATES = ['MCAR@0.1', 'MCAR@0.2', 'MCAR@0.3', 'MCAR@0.4', 'MCAR@0.5', 'MCAR@0.6']
MECHS = ['MAR@0.4', 'Panel@0.4', 'MNAR-normal@0.4', 'MNAR-abnormal@0.4', 'MNAR-mixed@0.4']
D0 = DELTAS.index(0)


def load_runs(sub, key='dataset', need=None):
    runs = {}
    for f in sorted(glob.glob(os.path.join(ROOT, sub, '*.json'))):
        r = json.load(open(f))
        runs.setdefault(r.get(key, 'npi'), {})[r['seed']] = r
    if need is not None and not PARTIAL:
        runs = {d: v for d, v in runs.items() if len(v) >= need}
    return runs


def datasets_of(runs):
    return [d for d in DATASETS if d in runs]


@functools.lru_cache(maxsize=4)
def rec(d, s, sub='rec'):
    z = np.load(os.path.join(ROOT, sub, f'{d}_s{s}.npz'))
    return {k: z[k] for k in z.files}


def half_of(seed, n):
    return np.random.default_rng(777 + seed).uniform(size=n) < 0.5


def ci(v):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
    if len(v) == 0:
        return None
    m = float(v.mean()); s = float(v.std(ddof=1)) if len(v) > 1 else 0.0
    h = float(stats.t.ppf(0.975, len(v) - 1) * s / np.sqrt(len(v))) if len(v) > 1 else 0.0
    return dict(mean=m, std=s, lo=m - h, hi=m + h, n=int(len(v)), median=float(np.median(v)), min=float(v.min()), max=float(v.max()))


def brier(y, p):
    return float(np.mean((np.asarray(p, float) - y) ** 2))


def nemenyi_cd(k, n):
    q = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164, 11: 3.219, 12: 3.268}[k]
    return float(q * np.sqrt(k * (k + 1) / (6.0 * n)))


def holm(pvals):
    p = np.asarray(pvals, float); o = np.argsort(p); m = len(p)
    adj = np.empty(m); run = 0.0
    for i, k in enumerate(o):
        run = max(run, (m - i) * p[k]); adj[k] = min(1.0, run)
    return adj.tolist()


def rank_tests(T, methods, higher_better, ref='EXAM'):
    """T: blocks x methods. Average ranks, Friedman p, Nemenyi CD, and Holm-adjusted Wilcoxon tests of ref against the others."""
    T = np.asarray(T, float)
    R = np.vstack([stats.rankdata(-row if higher_better else row) for row in T])
    k, n = T.shape[1], T.shape[0]
    fr = stats.friedmanchisquare(*[T[:, j] for j in range(k)]).pvalue if k > 2 and n > 1 else None
    ex = methods.index(ref)
    tests = {}
    for j, m in enumerate(methods):
        if m == ref:
            continue
        diff = T[:, ex] - T[:, j]
        p = float(stats.wilcoxon(T[:, ex], T[:, j]).pvalue) if np.any(diff != 0) and n > 1 else 1.0
        better = (diff > 0) if higher_better else (diff < 0)
        tests[m] = dict(p=p, wins=int(better.sum()), losses=int((~better & (diff != 0)).sum()), mean_diff=float(diff.mean()))
    for m, a in zip(tests, holm([tests[m]['p'] for m in tests])):
        tests[m]['p_holm'] = a
    return dict(methods=list(methods), avg_rank={m: float(r) for m, r in zip(methods, R.mean(0))},
                friedman_p=None if fr is None else float(fr), cd=nemenyi_cd(k, n), n_blocks=int(n), tests=tests)


def corrected_t(diff, n_train, n_test):
    """Nadeau and Bengio corrected resampled t-test of the mean of the per-split differences."""
    d = np.asarray(diff, float); J = len(d)
    v = d.var(ddof=1)
    if v <= 0:
        return dict(t=np.inf if d.mean() != 0 else 0.0, p=0.0 if d.mean() != 0 else 1.0)
    t = d.mean() / np.sqrt((1.0 / J + n_test / n_train) * v)
    return dict(t=float(t), p=float(2 * stats.t.sf(abs(t), J - 1)))


# ------------------------------------------------------------------ label adjustments by two-fold cross-fitting
def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


SHIFTS = np.round(np.linspace(-3, 3, 61), 2)


def fit_shift(p, y):
    """Additive constant on the logit, chosen from 61 values between -3 and 3 by the Brier score (ties to the smallest |shift|)."""
    z = _logit(p)
    b = np.array([np.mean((1 / (1 + np.exp(-(z + t))) - y) ** 2) for t in SHIFTS])
    order = np.lexsort((np.abs(SHIFTS), np.round(b, 14)))
    return float(SHIFTS[order[0]])


def apply_shift(p, t):
    return 1 / (1 + np.exp(-(_logit(p) + t)))


def best_index(path, y):
    """path: (k, n) candidate predictions; index with the lowest Brier score (ties to the value nearest the middle)."""
    b = np.mean((path - y[None, :]) ** 2, 1)
    mid = (len(b) - 1) / 2
    order = np.lexsort((np.abs(np.arange(len(b)) - mid), np.round(b, 14)))
    return int(order[0])


def crossfit(pred, y, aff, half, kind, path=None):
    """Two-fold cross-fitting on the labeled incomplete records. kind 'shift': logit shift of pred; kind 'path': choose the
    candidate of path (k, n) with the lowest Brier score. Returns adjusted predictions and the fitted parameters."""
    out = np.array(pred, float).copy(); par = []
    for A, Bm in [(half, ~half), (~half, half)]:
        ia = np.flatnonzero(A & aff); ib = np.flatnonzero(Bm & aff)
        if len(ia) < 5 or len(np.unique(y[ia])) < 2:
            par.append(None); continue
        if kind == 'shift':
            t = fit_shift(pred[ia], y[ia]); out[ib] = apply_shift(pred[ib], t); par.append(t)
        else:
            k = best_index(path[:, ia], y[ia]); out[ib] = path[k, ib]; par.append(k)
    return out, par


def fit_on(pred, y, idx_fit, idx_apply, kind, path=None):
    out = np.array(pred, float).copy()
    if len(idx_fit) < 2 or len(np.unique(y[idx_fit])) < 2:
        return out
    if kind == 'shift':
        out[idx_apply] = apply_shift(pred[idx_apply], fit_shift(pred[idx_fit], y[idx_fit]))
    else:
        out[idx_apply] = path[best_index(path[:, idx_fit], y[idx_fit]), idx_apply]
    return out


def flip_ece(pflip, flip, bins=10):
    """Calibration error of the flip probability over 10 equal-width bins (fraction)."""
    pflip = np.asarray(pflip, float); flip = np.asarray(flip, float)
    if len(pflip) == 0:
        return None
    fb = np.minimum((pflip * bins).astype(int), bins - 1)
    sp = np.bincount(fb, pflip, bins); sf = np.bincount(fb, flip, bins)
    return float(np.abs(sp - sf).sum() / len(pflip))


def dmean(vals):
    """Mean over learners, then over datasets, of a dict d -> l -> value."""
    return float(np.mean([np.mean([vals[d][l] for l in vals[d]]) for d in vals]))
