"""Synthetic data with controlled dependence among the scorecard items given the observed variables.

Four observed variables A ~ N(0, I) and six scorecard items X_j = 0.6 w_j'A + 0.8 (sqrt(r) U + sqrt(1 - r) e_j), with w_j a random
unit vector, U an unobserved common factor, and e_j independent noise, so that the correlation of two items given A is r.
Each item is cut at its quartiles into four cells with 0 to 3 times k_j points, k = (1, 1, 1, 2, 2, 3), and the outcome is
drawn from the risk of the scorecard. A cell model is trained on 3,000 development records and applied to 3,000 test records
with 40% of their scorecard items hidden completely at random. Writes results_rev/synth/r<r>_rep<k>.json."""
import os, sys, json, time, argparse, warnings
import numpy as np
import pandas as pd
from scipy.stats import norm

warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(__file__))
import cards, exam, baselines as bl
import revlib as rv

ROOT = os.path.join(os.path.dirname(__file__), '..', 'results_rev')
K = np.array([1, 1, 1, 2, 2, 3])
EDGES = norm.ppf([0.25, 0.5, 0.75])
NAMES_A = [f'A{i}' for i in range(4)]
NAMES_X = [f'X{j}' for j in range(6)]


def make_cov(W, r):
    S = np.zeros((10, 10))
    S[:4, :4] = np.eye(4)
    S[4:, :4] = 0.6 * W; S[:4, 4:] = 0.6 * W.T
    XX = 0.36 * W @ W.T + 0.64 * r
    np.fill_diagonal(XX, 1.0)
    S[4:, 4:] = XX
    return S


def draw(n, W, r, rng):
    A = rng.standard_normal((n, 4)); U = rng.standard_normal((n, 1)); E = rng.standard_normal((n, 6))
    X = 0.6 * A @ W.T + 0.8 * (np.sqrt(r) * U + np.sqrt(1 - r) * E)
    return A, X


def cells_of(x):
    return np.searchsorted(EDGES, x, side='right')


def run_rep(r, rep):
    rng = np.random.default_rng(1000 * rep + int(round(100 * r)))
    W = rng.standard_normal((6, 4)); W /= np.linalg.norm(W, axis=1, keepdims=True)
    card = cards.Card(vars=[cards.CardVar(col=NAMES_X[j], kind='num', edges=EDGES.copy(), points=np.arange(4) * K[j]) for j in range(6)],
                      a=0.0, b=0.25, name='synthetic')
    # intercept for an event rate of about 30%
    Ab, Xb = draw(20000, W, r, rng)
    sb = (np.arange(4)[cells_of(Xb)] * K).sum(1)
    lo, hi = -20.0, 20.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if (1 / (1 + np.exp(-(mid + card.b * sb)))).mean() > 0.3:
            hi = mid
        else:
            lo = mid
    card.a = mid
    frames = []
    for n in [3000, 3000]:
        A, X = draw(n, W, r, rng)
        D = pd.DataFrame(np.hstack([A, X]), columns=NAMES_A + NAMES_X)
        s = (np.arange(4)[cells_of(X)] * K).sum(1)
        y = (rng.uniform(size=n) < card.risk(s)).astype(int)
        frames.append((D, y, A, X))
    (Dtr, ytr, _, _), (Dte, yte, Ate, Xte) = frames
    types = {c: 'num' for c in Dtr.columns}
    enc = exam.Encoder().fit(Dtr, types)
    cm = exam.CellModel(card, enc, seed=rep).fit(Dtr)
    Mx = rng.uniform(size=(len(Dte), 6)) < 0.4
    M = np.hstack([np.zeros((len(Dte), 4), dtype=bool), Mx])
    Dm = bl.mask_frame(Dte, M)
    C = card.cells(Dm); aff = (C < 0).any(1)
    s_full = card.score(Dte); R_full = card.risk(s_full)
    tau = 0.3
    # true conditional distributions by Gaussian conditioning, grouped by missingness pattern
    S = make_cov(W, r)
    Z = np.hstack([Ate, Xte])
    n = len(Dte)
    p_ind, p_joint = [None] * n, [None] * n
    vr_true = np.ones(n)
    Q_true = [np.zeros((n, 4)) for _ in range(6)]
    pats = {}
    for i in range(n):
        pats.setdefault(tuple(np.flatnonzero(Mx[i])), []).append(i)
    for pat, rows in pats.items():
        rows = np.array(rows)
        if not pat:
            continue
        mi = [4 + j for j in pat]; ob = [k for k in range(10) if k not in mi]
        Soo = S[np.ix_(ob, ob)]; Smo = S[np.ix_(mi, ob)]
        B = Smo @ np.linalg.inv(Soo)
        Sc = S[np.ix_(mi, mi)] - B @ Smo.T
        mu = Z[np.ix_(rows, ob)] @ B.T
        sd = np.sqrt(np.diag(Sc))
        for t, j in enumerate(pat):
            cdf = norm.cdf((np.concatenate([EDGES, [np.inf]])[None, :] - mu[:, [t]]) / sd[t])
            Q_true[j][rows] = np.diff(np.concatenate([np.zeros((len(rows), 1)), cdf], 1), axis=1)
        L = np.linalg.cholesky(Sc + 1e-12 * np.eye(len(mi)))
        Zs = rng.standard_normal((4000, len(mi))) @ L.T
        pts = np.array([np.arange(4) * K[j] for j in pat])
        for t, i in enumerate(rows):
            Xs = mu[t] + Zs
            sm = sum(pts[q][cells_of(Xs[:, q])] for q in range(len(pat)))
            cnt = np.bincount(sm.astype(int), minlength=int(pts.max(1).sum()) + 1).astype(float)
            p_joint[i] = cnt / cnt.sum()
            if len(pat) >= 2:
                v_ind = sum(np.var(pts[q][cells_of(Xs[:, q])]) for q in range(len(pat)))
                vr_true[i] = np.var(sm) / max(v_ind, 1e-12)
    Q_true = [np.clip(q, 1e-12, None) / np.clip(q, 1e-12, None).sum(1, keepdims=True) for q in Q_true]
    out = {}
    rng_p = np.random.default_rng(rep + 7)

    def summarize(er, u, pflip):
        flip = (er >= tau) != (R_full >= tau)
        a = aff
        fb = np.minimum((pflip[a] * 10).astype(int), 9)
        sp = np.bincount(fb, pflip[a], 10); sf = np.bincount(fb, flip[a].astype(float), 10)
        return dict(cov90=float(np.mean((u[a] >= 0.05) & (u[a] <= 0.95))), ece_flip=float(np.abs(sp - sf).sum() / max(1, a.sum())),
                    brier=float(np.mean((er - yte) ** 2)))
    # EXAM
    Q = cm.predict(Dm)
    sd = exam.ScoreDist(card, C, Q); er = sd.expected_risk(); u = sd.pit(s_full, rng_p); _, pf = sd.decision_stats(tau, er)
    out['EXAM'] = summarize(er, u, pf)
    # true conditional marginals combined as independent
    sdi = exam.ScoreDist(card, C, Q_true); eri = sdi.expected_risk(); ui = sdi.pit(s_full, rng_p); _, pfi = sdi.decision_stats(tau, eri)
    out['Indep-true'] = summarize(eri, ui, pfi)
    # true joint distribution of the missing part
    erj, uj, pfj = eri.copy(), ui.copy(), pfi.copy()
    sobs = np.nansum(card.points(C), 1)
    for i in range(n):
        if p_joint[i] is not None:
            erj[i], uj[i], pfj[i] = rv.dist_outputs(card, sobs[i], p_joint[i], s_full[i], tau, rng_p)
    out['Joint-true'] = summarize(erj, uj, pfj)
    # sequential version
    reps = rv.representative_values(card, Dtr)
    seq = rv.sequential_dist(card, cm, Dm, reps)
    ers, us, pfs = er.copy(), u.copy(), pf.copy()
    for i, sq in enumerate(seq):
        if sq is not None:
            ers[i], us[i], pfs[i] = rv.dist_outputs(card, sq[0], sq[1], s_full[i], tau, rng_p)
    out['EXAM-seq'] = summarize(ers, us, pfs)
    # multiple imputation
    imp = bl.Imputers(Dtr, types, seed=rep, mi_draws=10)
    pmi = np.mean([card.risk(card.score(Xd)) for Xd in imp.draws(Dm)], 0)
    out['MICE-MI'] = dict(brier=float(np.mean((pmi - yte) ** 2)))
    two = Mx.sum(1) >= 2
    out['vr_true'] = float(np.mean(vr_true[two]))
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--reps', default='0-9')
    a = ap.parse_args()
    lo, hi = map(int, a.reps.split('-'))
    os.makedirs(os.path.join(ROOT, 'synth'), exist_ok=True)
    for rep in range(lo, hi + 1):
        for r in [0.0, 0.2, 0.4, 0.6, 0.8]:
            f = os.path.join(ROOT, 'synth', f'r{r}_rep{rep}.json')
            if os.path.exists(f):
                continue
            t = time.time(); o = run_rep(r, rep); o['time'] = time.time() - t
            json.dump(o, open(f, 'w'))
            print(r, rep, f"{o['time']:.0f}s", flush=True)
