"""EXAM: EXhaustive Additive Marginalization for point-based risk cards with missing items.

Given a card with variables j = 1..V, each mapping its raw value to a cell c with points p_j(c),
and a risk link R(s) = sigmoid(a + b s):
  1. a conditional cell model q_j(c | x_obs) for every card variable (trained once on masked copies
     of the development data, so it accepts any observed subset);
  2. the distribution of the total score, computed without sampling, P(S = s | x_obs) = delta(s_obs) * conv_{j in M} q_j,
     where M is the set of missing card variables;
  3. the expected risk E[R(S) | x_obs] = sum_s P(S = s | x_obs) R(s), the hard interval
     [R(s_obs + sum_M min p_j), R(s_obs + sum_M max p_j)], central credible intervals, and the
     probability that the complete-data decision differs from the reported one.
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import QuantileTransformer
from sklearn.linear_model import LogisticRegression


class Encoder:
    """Numeric: rank-Gauss transform. Categorical: one-hot. Missing: zeros + indicator."""

    def fit(self, X, types):
        self.cols = list(X.columns)
        self.types = types
        self.qt, self.levels, self.slices = {}, {}, {}
        k = 0
        for c in self.cols:
            if types[c] == 'num':
                v = X[c].dropna().values.reshape(-1, 1)
                self.qt[c] = QuantileTransformer(n_quantiles=min(200, len(v)), output_distribution='normal').fit(v)
                self.slices[c] = slice(k, k + 1); k += 1
            else:
                self.levels[c] = list(X[c].dropna().value_counts().index)
                L = len(self.levels[c])
                self.slices[c] = slice(k, k + L); k += L
        self.d_val = k
        self.dim = k + len(self.cols)
        return self

    def transform(self, X):
        n = len(X)
        F = np.zeros((n, self.dim), dtype=np.float32)
        for i, c in enumerate(self.cols):
            v = X[c].values
            miss = pd.isna(v)
            sl = self.slices[c]
            if self.types[c] == 'num':
                vv = np.asarray(v, dtype=float)
                ok = ~miss
                if ok.any():
                    F[ok, sl.start] = np.clip(self.qt[c].transform(vv[ok].reshape(-1, 1))[:, 0], -4, 4)
            else:
                codes = pd.Categorical(v, categories=self.levels[c]).codes
                ok = np.flatnonzero(codes >= 0)
                F[ok, sl.start + codes[ok]] = 1.0
            F[miss, self.d_val + i] = 1.0
        return F

    def hide(self, F, col):
        """Return a copy of F with variable `col` marked as missing."""
        G = F.copy()
        sl = self.slices[col]
        G[:, sl] = 0.0
        G[:, self.d_val + self.cols.index(col)] = 1.0
        return G

    def columns_of(self, cols):
        idx = []
        for c in cols:
            sl = self.slices[c]
            idx += list(range(sl.start, sl.stop)) + [self.d_val + self.cols.index(c)]
        return np.array(sorted(idx))


def mcar_mask(shape, rng, lo=0.0, hi=0.8):
    rate = rng.uniform(lo, hi, size=(shape[0], 1))
    return rng.uniform(size=shape) < rate


class CellModel:
    """q_j(c | x_obs) for each card variable j (multinomial logistic regression on masked copies)."""

    def __init__(self, card, enc, use_aux=True, C=1.0, n_rows=40000, seed=0):
        self.card, self.enc, self.use_aux, self.C, self.n_rows, self.seed = card, enc, use_aux, C, n_rows, seed

    def fit(self, X):
        rng = np.random.default_rng(self.seed)
        n = len(X)
        n_aug = int(np.clip(self.n_rows // n, 3, 12))
        cols = self.enc.cols if self.use_aux else [v.col for v in self.card.vars]
        self.feat_idx = self.enc.columns_of(cols)
        Fs, Cs = [], []
        C_full = self.card.cells(X)
        for _ in range(n_aug):
            M = mcar_mask((n, len(self.enc.cols)), rng)
            Xm = X.copy()
            for i, c in enumerate(self.enc.cols):
                Xm.loc[M[:, i], c] = np.nan
            Fs.append(self.enc.transform(Xm)); Cs.append(C_full)
        F = np.vstack(Fs); Cc = np.vstack(Cs)
        self.models, self.priors = [], []
        for j, v in enumerate(self.card.vars):
            keep = Cc[:, j] >= 0  # rows whose target cell is observed (all rows for complete data)
            G = self.enc.hide(F[keep], v.col)[:, self.feat_idx]
            yj = Cc[keep, j]
            okj = C_full[:, j] >= 0
            prior = np.bincount(C_full[okj, j], minlength=v.n_cells) / max(1, okj.sum())
            self.priors.append(prior)
            if len(np.unique(yj)) < 2:
                self.models.append(None); continue
            m = LogisticRegression(C=self.C, max_iter=3000)
            m.fit(G, yj)
            self.models.append(m)
        return self

    def predict(self, X, F=None):
        """List over card variables of (n, n_cells) probability arrays."""
        if F is None:
            F = self.enc.transform(X)
        out = []
        for j, v in enumerate(self.card.vars):
            Q = np.zeros((len(X), v.n_cells))
            m = self.models[j]
            if m is None:
                Q[:] = self.priors[j]
            else:
                G = self.enc.hide(F, v.col)[:, self.feat_idx]
                Q[:, m.classes_] = m.predict_proba(G)
            Q = np.clip(Q, 1e-9, None); Q /= Q.sum(1, keepdims=True)
            out.append(Q)
        return out


def point_dists(card, Q):
    """Convert cell probabilities into dense point distributions on [min p_j, max p_j]."""
    D = []
    for j, v in enumerate(card.vars):
        lo, hi = v.points.min(), v.points.max()
        A = np.zeros((Q[j].shape[0], hi - lo + 1))
        for c in range(v.n_cells):
            A[:, v.points[c] - lo] += Q[j][:, c]
        D.append(A)
    return D


def batch_convolve(A, B):
    n, La = A.shape
    Lb = B.shape[1]
    out = np.zeros((n, La + Lb - 1))
    for k in range(Lb):
        out[:, k:k + La] += A * B[:, k:k + 1]
    return out


class ScoreDist:
    """Score distribution for every row: support s_obs + lo + arange(len(p))."""

    def __init__(self, card, C, Q):
        self.card = card
        n, V = C.shape
        P = card.points(C)
        self.s_obs = np.nansum(P, 1)
        self.missing = C < 0
        D = point_dists(card, Q)
        pmin = card.pmin
        self.lo = np.zeros(n)
        self.p = [None] * n
        pats = {}
        for r in range(n):
            pats.setdefault(tuple(np.flatnonzero(self.missing[r])), []).append(r)
        for pat, rows in pats.items():
            rows = np.array(rows)
            acc = np.ones((len(rows), 1))
            for j in pat:
                acc = batch_convolve(acc, D[j][rows])
            lo = pmin[list(pat)].sum() if pat else 0.0
            self.lo[rows] = lo
            for t, r in enumerate(rows):
                self.p[r] = acc[t]

    def support(self, r):
        return self.s_obs[r] + self.lo[r] + np.arange(len(self.p[r]))

    def expected_risk(self):
        return np.array([self.p[r] @ self.card.risk(self.support(r)) for r in range(len(self.p))])

    def expected_score(self):
        return np.array([self.p[r] @ self.support(r) for r in range(len(self.p))])

    def plug_risk(self):
        return self.card.risk(self.expected_score())

    def hard_interval(self):
        pm = self.card.pmin; px = self.card.pmax
        lo = self.s_obs + (self.missing * pm).sum(1)
        hi = self.s_obs + (self.missing * px).sum(1)
        a, b = self.card.risk(lo), self.card.risk(hi)
        return np.minimum(a, b), np.maximum(a, b), lo, hi

    def central(self, level):
        """Central credible interval on the score at a given level."""
        lo_q, hi_q = (1 - level) / 2, (1 + level) / 2
        L = np.zeros(len(self.p)); H = np.zeros(len(self.p))
        for r in range(len(self.p)):
            cdf = np.cumsum(self.p[r]); s = self.support(r)
            L[r] = s[min(np.searchsorted(cdf, lo_q - 1e-12), len(s) - 1)]
            H[r] = s[min(np.searchsorted(cdf, hi_q - 1e-12), len(s) - 1)]
        return L, H

    def pit(self, s_true, rng):
        u = np.zeros(len(self.p))
        for r in range(len(self.p)):
            s = self.support(r); pr = self.p[r]
            k = int(round(s_true[r] - s[0]))
            if k < 0:
                u[r] = 0.0; continue
            if k >= len(pr):
                u[r] = 1.0; continue
            below = pr[:k].sum()
            u[r] = below + rng.uniform() * pr[k]
        return u

    def decision_stats(self, tau, er=None):
        """Reported decision d = 1[E R >= tau]; P(complete-data decision differs)."""
        if er is None:
            er = self.expected_risk()
        d = (er >= tau).astype(int)
        pflip = np.zeros(len(self.p))
        for r in range(len(self.p)):
            hi = self.card.risk(self.support(r)) >= tau
            ph = self.p[r][hi].sum()
            pflip[r] = (1 - ph) if d[r] == 1 else ph
        return d, pflip


def exam_predict(card, cell_model, X, F=None):
    C = card.cells(X)
    Q = cell_model.predict(X, F)
    return ScoreDist(card, C, Q)
