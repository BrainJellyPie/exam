"""Additional components of the revision: further missingness mechanisms, residual dependence of the missing items,
the tilt path, the sequential version of the cell model, and measurement selection with an updated rule."""
import time
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

import exam
from run_bench import risky_indicator
from run_tilt import DELTAS, tilt

KAPPA = 0.6


# ------------------------------------------------------------------ missingness mechanisms
def mixed_mask(X, r, rng, side):
    """MNAR-mixed: every variable receives one of the two MNAR directions at random."""
    Z = risky_indicator(X, side)
    n, p = X.shape
    dirs = rng.uniform(size=p) < 0.5  # True: abnormal values are hidden more often
    P = np.where(dirs[None, :], np.where(Z, r * (1 + KAPPA), r * (1 - KAPPA)), np.where(Z, r * (1 - KAPPA), r * (1 + KAPPA)))
    return rng.uniform(size=(n, p)) < np.clip(P, 0, 0.98), dirs


def variable_clusters(Xdev, types, cut=0.5):
    """Groups of related variables (average linkage on 1 - |Spearman correlation|); other variables form groups of one."""
    A = pd.DataFrame({c: (Xdev[c].astype(float) if types[c] == 'num'
                          else Xdev[c].map({l: i for i, l in enumerate(Xdev[c].value_counts().index)}).astype(float))
                      for c in Xdev.columns})
    R = A.rank().corr().abs().fillna(0.0).values
    np.fill_diagonal(R, 1.0)
    if R.shape[0] < 2:
        return np.zeros(R.shape[0], dtype=int)
    D = np.clip(1.0 - R, 0, None)
    np.fill_diagonal(D, 0.0)
    L = linkage(squareform(D, checks=False), method='average')
    return fcluster(L, t=cut, criterion='distance') - 1


def panel_mask(X, r, rng, groups):
    """Grouped missingness: each group of a record is left unrecorded as a whole with probability r."""
    n = len(X)
    H = rng.uniform(size=(n, groups.max() + 1)) < r
    return H[:, groups]


# ------------------------------------------------------------------ residual dependence of the missing items
def point_moments(card, Q):
    mu = np.stack([Q[j] @ v.points.astype(float) for j, v in enumerate(card.vars)], 1)
    ex2 = np.stack([Q[j] @ (v.points.astype(float) ** 2) for j, v in enumerate(card.vars)], 1)
    return mu, np.sqrt(np.clip(ex2 - mu ** 2, 0, None))


def residual_corr(card, cm, Xdev, rng, rate=0.4, min_pairs=30):
    """Correlation of the standardized point residuals of two scorecard items that are missing together, estimated on
    development records with randomly hidden values."""
    M = rng.uniform(size=Xdev.shape) < rate
    Xm = Xdev.copy()
    for i, c in enumerate(Xdev.columns):
        Xm.loc[M[:, i], c] = np.nan
    C = card.cells(Xm); Cf = card.cells(Xdev)
    Q = cm.predict(Xm)
    mu, sd = point_moments(card, Q)
    V = len(card.vars)
    Z = np.full((len(Xdev), V), np.nan)
    for j, v in enumerate(card.vars):
        mj = (C[:, j] < 0) & (sd[:, j] > 1e-9)
        Z[mj, j] = (v.points[Cf[mj, j]] - mu[mj, j]) / sd[mj, j]
    rho = np.zeros((V, V)); cnt = np.zeros((V, V), dtype=int)
    for j in range(V):
        for k in range(j + 1, V):
            both = ~np.isnan(Z[:, j]) & ~np.isnan(Z[:, k])
            cnt[j, k] = cnt[k, j] = int(both.sum())
            if both.sum() >= min_pairs and Z[both, j].std() > 0 and Z[both, k].std() > 0:
                rho[j, k] = rho[k, j] = float(np.corrcoef(Z[both, j], Z[both, k])[0, 1])
    return rho, cnt


def variance_ratio(card, C, Q, rho):
    """Per record: variance of the missing part under the estimated residual correlations over its value under
    independence (1 for records with fewer than two missing items)."""
    _, sd = point_moments(card, Q)
    miss = C < 0
    g = np.where(miss, sd, 0.0)
    num = np.einsum('ij,jk,ik->i', g, rho, g)  # sum over j != k (rho has a zero diagonal)
    den = (g ** 2).sum(1)
    out = np.ones(len(C))
    ok = (miss.sum(1) >= 2) & (den > 1e-12)
    out[ok] = 1 + num[ok] / den[ok]
    return out


def missing_part_variance(card, C, Q):
    _, sd = point_moments(card, Q)
    return (np.where(C < 0, sd, 0.0) ** 2).sum(1)


# ------------------------------------------------------------------ tilt path
def tilt_path(card, C, Q, deltas=DELTAS):
    """Expected risk along the tilt path: array of shape (len(deltas), n)."""
    return np.stack([exam.ScoreDist(card, C, tilt(card, Q, d)).expected_risk() for d in deltas])


# ------------------------------------------------------------------ representative values of the cells
def representative_values(card, Xdev):
    """For every scorecard item and cell: the development median (numeric) or the level itself (categorical)."""
    C = card.cells(Xdev)
    reps = []
    for j, v in enumerate(card.vars):
        col = Xdev[v.col].values
        r = []
        for c in range(v.n_cells):
            m = C[:, j] == c
            if v.kind == 'num':
                if m.any():
                    r.append(float(np.median(col[m].astype(float))))
                else:  # cell without development records: a value inside the cell
                    e = v.edges
                    r.append(float(e[c - 1] if c >= 1 and c - 1 < len(e) else (e[0] - 1 if c == 0 else e[-1] + 1)))
            else:
                if c < len(v.levels):
                    r.append(v.levels[c])
                else:
                    others = [x for x in pd.Series(col).dropna().unique() if x not in v.levels]
                    r.append(others[0] if others else v.levels[0])
        reps.append(r)
    return reps


# ------------------------------------------------------------------ sequential version of the cell model
def sequential_dist(card, cm, Xm, reps, max_comb=256):
    """Score distribution of each record from the chain rule over the missing items in scorecard order, with the
    previously handled items set to representative values of their cells. Returns (support start, probabilities,
    handled flag) per record; records with more than max_comb cell combinations are not handled."""
    C = card.cells(Xm)
    P = card.points(C)
    s_obs = np.nansum(P, 1)
    out = []
    for r in range(len(Xm)):
        miss = list(np.flatnonzero(C[r] < 0))
        ncomb = int(np.prod([card.vars[j].n_cells for j in miss])) if miss else 1
        if len(miss) < 2 or ncomb > max_comb:
            out.append(None); continue
        rows = Xm.iloc[[r]].reset_index(drop=True)
        states = [(rows, 1.0, 0)]  # (frame of one row, probability, points so far)
        for j in miss:
            v = card.vars[j]
            frame = pd.concat([s[0] for s in states], ignore_index=True)
            Q = cm.predict(frame)[j]
            new = []
            for t, (fr, pr, pts) in enumerate(states):
                for c in range(v.n_cells):
                    w = pr * Q[t, c]
                    if w < 1e-12:
                        continue
                    f2 = fr.copy(); f2.at[0, v.col] = reps[j][c]
                    new.append((f2, w, pts + int(v.points[c])))
            states = new
        tot = {}
        for _, w, pts in states:
            tot[pts] = tot.get(pts, 0.0) + w
        ks = np.array(sorted(tot)); ps = np.array([tot[k] for k in ks]); ps /= ps.sum()
        lo = ks.min()
        dens = np.zeros(ks.max() - lo + 1); dens[ks - lo] = ps
        out.append((s_obs[r] + lo, dens))
    return out


def dist_outputs(card, start, dens, s_true, tau, rng):
    """Expected risk, randomized PIT of the complete-data score, and flip probability of one score distribution."""
    s = start + np.arange(len(dens))
    R = card.risk(s)
    er = float(dens @ R)
    k = int(round(s_true - s[0]))
    u = 0.0 if k < 0 else (1.0 if k >= len(dens) else float(dens[:k].sum() + rng.uniform() * dens[k]))
    hi = dens[R >= tau].sum()
    pflip = float((1 - hi) if er >= tau else hi)
    return er, u, pflip


# ------------------------------------------------------------------ measurement selection with an updated rule
def flip_of(card, s0, dens, tau):
    R = card.risk(s0 + np.arange(len(dens)))
    er = dens @ R
    hi = dens[R >= tau].sum()
    return (1 - hi) if er >= tau else hi


def voi_updated(card, cm, Xrow, cand, Qrow, reps, tau):
    """Updated rule: for every candidate cell, the candidate item is set to a representative value of that cell and the
    cell model is applied again to the other missing items."""
    best, best_val = None, np.inf
    frames, index = [], []
    for j in cand:
        v = card.vars[j]
        for c in range(v.n_cells):
            if Qrow[j][0, c] < 1e-6:
                continue
            f = Xrow.copy(); f.at[0, v.col] = reps[j][c]
            frames.append(f); index.append((j, c))
    if not frames:
        return cand[0]
    F = pd.concat(frames, ignore_index=True)
    Qn = cm.predict(F)
    Cn = card.cells(F)
    sd = exam.ScoreDist(card, Cn, Qn)
    vals = {}
    for t, (j, c) in enumerate(index):
        s0 = sd.s_obs[t] + sd.lo[t]
        vals[j] = vals.get(j, 0.0) + Qrow[j][0, c] * flip_of(card, s0, sd.p[t], tau)
    for j in cand:
        if j in vals and vals[j] < best_val:
            best, best_val = j, vals[j]
    return best if best is not None else cand[0]


def acquisition_rev(card, cm, Xm, Xfull, tau, rng, reps, max_steps=4, rows=None):
    """Successive measurement of the missing items of incomplete records under five rules."""
    from run_bench import voi_choice
    dref_all = card.risk(card.score(Xfull)) >= tau
    if rows is None:
        rows = np.flatnonzero((card.cells(Xm) < 0).any(1))
    out = {}
    first = {}
    for pol in ['Random', 'MaxRange', 'MaxVariance', 'EXAM-VOI', 'EXAM-VOI-upd']:
        X = Xm.iloc[rows].reset_index(drop=True).copy()
        Xf = Xfull.iloc[rows].reset_index(drop=True)
        dref = dref_all[rows]
        agree, cert = [], []
        t_sel, n_sel = 0.0, 0
        for t in range(max_steps + 1):
            sd = exam.exam_predict(card, cm, X)
            er = sd.expected_risk()
            lo, hi, _, _ = sd.hard_interval()
            agree.append(float(np.mean((er >= tau) == dref)))
            cert.append(float(np.mean((lo >= tau) | (hi < tau))))
            if t == max_steps:
                break
            C = card.cells(X)
            Q = cm.predict(X) if pol in ('MaxVariance', 'EXAM-VOI', 'EXAM-VOI-upd') else None
            for r in range(len(X)):
                cand = list(np.flatnonzero(C[r] < 0))
                if not cand:
                    continue
                t0 = time.perf_counter()
                if pol == 'Random':
                    j = int(rng.choice(cand))
                elif pol == 'MaxRange':
                    j = max(cand, key=lambda k: card.pmax[k] - card.pmin[k])
                elif pol == 'MaxVariance':
                    def var_k(k):
                        q = Q[k][r]; pts = card.vars[k].points
                        m = q @ pts
                        return q @ (pts - m) ** 2
                    j = max(cand, key=var_k)
                elif pol == 'EXAM-VOI':
                    j = voi_choice(card, sd, r, cand, Q, tau)
                else:
                    j = voi_updated(card, cm, X.iloc[[r]].reset_index(drop=True), cand, [q[r:r + 1] for q in Q], reps, tau)
                if pol in ('EXAM-VOI', 'EXAM-VOI-upd'):
                    t_sel += time.perf_counter() - t0; n_sel += 1
                if t == 0:
                    first.setdefault(pol, {})[r] = j
                col = card.vars[j].col
                X.at[r, col] = Xf.at[r, col]
        out[pol] = dict(agree=agree, cert=cert, t_select=t_sel, n_select=n_sel)
    a, b = first.get('EXAM-VOI', {}), first.get('EXAM-VOI-upd', {})
    common = [r for r in a if r in b]
    out['same_first_choice'] = float(np.mean([a[r] == b[r] for r in common])) if common else None
    out['n_rows'] = int(len(rows))
    return out


def one_step_at_thresholds(card, cm, Xm, Xfull, taus, rng):
    """One measurement at several thresholds: disagreement before and after, certificates, and flip-probability bins."""
    from run_bench import voi_choice
    rows = np.flatnonzero((card.cells(Xm) < 0).any(1))
    X0 = Xm.iloc[rows].reset_index(drop=True)
    Xf = Xfull.iloc[rows].reset_index(drop=True)
    Rf = card.risk(card.score(Xf))
    sd = exam.exam_predict(card, cm, X0)
    er = sd.expected_risk()
    lo, hi, _, _ = sd.hard_interval()
    C = card.cells(X0); Q = cm.predict(X0)
    res = {}
    for key, tau in taus.items():
        dref = Rf >= tau
        d, pflip = sd.decision_stats(tau, er)
        flip = (d == 1) != dref
        fb = np.minimum((pflip * 10).astype(int), 9)
        o = dict(tau=float(tau), before=dict(agree=float(np.mean((er >= tau) == dref)), cert=float(np.mean((lo >= tau) | (hi < tau)))),
                 pflip_bins=dict(sp=np.bincount(fb, pflip, 10).tolist(), sf=np.bincount(fb, flip.astype(float), 10).tolist(),
                                 n=np.bincount(fb, minlength=10).tolist()))
        for pol in ['Random', 'MaxRange', 'MaxVariance', 'EXAM-VOI']:
            X = X0.copy()
            for r in range(len(X)):
                cand = list(np.flatnonzero(C[r] < 0))
                if pol == 'Random':
                    j = int(rng.choice(cand))
                elif pol == 'MaxRange':
                    j = max(cand, key=lambda k: card.pmax[k] - card.pmin[k])
                elif pol == 'MaxVariance':
                    j = max(cand, key=lambda k: Q[k][r] @ (card.vars[k].points - Q[k][r] @ card.vars[k].points) ** 2)
                else:
                    j = voi_choice(card, sd, r, cand, Q, tau)
                col = card.vars[j].col
                X.at[r, col] = Xf.at[r, col]
            e1 = exam.exam_predict(card, cm, X).expected_risk()
            o[pol] = dict(agree=float(np.mean((e1 >= tau) == dref)))
        res[key] = o
    return res
