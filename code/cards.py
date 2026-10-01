"""Point-based risk cards: representation and two learners (FasterRisk, AutoScore-style).

A card is a list of variables. Each card variable maps its raw value to a cell, and each cell
carries an integer number of points. The total score s is the sum of points, and the risk is
R(s) = sigmoid(a + b * s).
"""
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))


@dataclass
class CardVar:
    col: str
    kind: str                  # 'num' or 'cat'
    edges: np.ndarray = None   # numeric: cell = #edges <= x
    levels: list = None        # categorical: cell = index of level, len(levels) = other
    points: np.ndarray = None  # integer points per cell
    labels: list = field(default_factory=list)

    @property
    def n_cells(self):
        return len(self.points)

    def cell(self, v):
        """v: 1-D array (object for cat). Returns int cells, -1 where missing."""
        out = np.full(len(v), -1, dtype=int)
        if self.kind == 'num':
            v = np.asarray(v, dtype=float)
            ok = ~np.isnan(v)
            out[ok] = np.searchsorted(self.edges, v[ok], side='right')
        else:
            s = pd.Series(v)
            ok = s.notna().values
            idx = {l: i for i, l in enumerate(self.levels)}
            other = len(self.levels) if len(self.points) > len(self.levels) else None
            vals = []
            for x in s[ok]:
                if x in idx:
                    vals.append(idx[x])
                else:
                    vals.append(other if other is not None else int(np.argmin(np.abs(self.points))))
            out[ok] = np.array(vals, dtype=int)
        return out


@dataclass
class Card:
    vars: list
    a: float
    b: float
    name: str = ''

    def cells(self, X):
        return np.stack([v.cell(X[v.col].values) for v in self.vars], 1)

    def points(self, C):
        P = np.full(C.shape, np.nan)
        for j, v in enumerate(self.vars):
            ok = C[:, j] >= 0
            P[ok, j] = v.points[C[ok, j]]
        return P

    def risk(self, s):
        return sigmoid(self.a + self.b * np.asarray(s, dtype=float))

    def score(self, X):
        return np.nansum(self.points(self.cells(X)), 1)

    @property
    def pmin(self):
        return np.array([v.points.min() for v in self.vars])

    @property
    def pmax(self):
        return np.array([v.points.max() for v in self.vars])

    def describe(self):
        rows = []
        for v in self.vars:
            for c in range(v.n_cells):
                rows.append((v.col, v.labels[c] if v.labels else c, int(v.points[c])))
        return rows


# ------------------------------------------------------------------ FasterRisk
class Binarizer:
    """Threshold items x >= t for numeric variables, indicator items x == level for categorical."""

    def __init__(self, qs=(0.1, 0.25, 0.5, 0.75, 0.9)):
        self.qs = qs

    def fit(self, X, types):
        self.items = []
        for c in X.columns:
            v = X[c]
            if types[c] == 'num':
                vv = v.dropna().values
                ts = np.unique(np.quantile(vv, self.qs))
                ts = ts[ts > vv.min()]
                for t in ts:
                    self.items.append((c, 'ge', float(t)))
            else:
                counts = v.value_counts()
                levels = list(counts.index)
                for l in levels[1:]:  # most frequent level is the reference
                    if counts[l] >= 5:
                        self.items.append((c, 'eq', l))
        return self

    def transform(self, X):
        B = np.zeros((len(X), len(self.items)))
        for k, (c, op, t) in enumerate(self.items):
            v = X[c].values
            B[:, k] = (v.astype(float) >= t) if op == 'ge' else (v == t)
        return B


def fit_fasterrisk(X, y, types, k=6, lb=-5, ub=5, qs=(0.1, 0.25, 0.5, 0.75, 0.9)):
    from fasterrisk.fasterrisk import RiskScoreOptimizer
    binz = Binarizer(qs).fit(X, types)
    B = binz.transform(X)
    opt = RiskScoreOptimizer(X=B, y=2 * y - 1, k=k, lb=lb, ub=ub)
    opt.optimize()
    mult, b0s, betas = opt.get_models()
    m, b0, w = float(mult[0]), float(b0s[0]), np.asarray(betas[0])
    sel = np.flatnonzero(w != 0)
    byvar = {}
    for kk in sel:
        c, op, t = binz.items[kk]
        byvar.setdefault(c, []).append((op, t, int(round(w[kk]))))
    cvars = []
    for c in X.columns:  # keep data column order
        if c not in byvar:
            continue
        its = byvar[c]
        if its[0][0] == 'ge':
            its = sorted(its, key=lambda z: z[1])
            edges = np.array([t for _, t, _ in its])
            pts = np.concatenate([[0], np.cumsum([p for _, _, p in its])]).astype(int)
            labs = [f'< {edges[0]:g}'] + [f'[{edges[i]:g}, {edges[i+1]:g})' for i in range(len(edges) - 1)] + [f'>= {edges[-1]:g}']
            cvars.append(CardVar(c, 'num', edges=edges, points=pts, labels=labs))
        else:
            levels = [t for _, t, _ in its]
            pts = np.array([p for _, _, p in its] + [0], dtype=int)
            cvars.append(CardVar(c, 'cat', levels=levels, points=pts, labels=[str(l) for l in levels] + ['other']))
    card = Card(cvars, a=b0 / m, b=1.0 / m, name='FasterRisk')
    return card


# ------------------------------------------------------------------ AutoScore-style
def fit_autoscore(X, y, types, m=6, qs=(0.05, 0.2, 0.8, 0.95), total=100, seed=0):
    """Variable ranking by random forest, quantile binning, logistic regression, rescaled integer points."""
    Xe = pd.get_dummies(X, columns=[c for c in X.columns if types[c] == 'cat'], dtype=float)
    rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=5, random_state=seed, n_jobs=1)
    rf.fit(Xe.values, y)
    imp = pd.Series(rf.feature_importances_, index=Xe.columns)
    var_imp = {}
    for c in X.columns:
        if types[c] == 'num':
            var_imp[c] = imp[c]
        else:
            var_imp[c] = imp[[z for z in Xe.columns if z.startswith(c + '_')]].sum()
    chosen = sorted(var_imp, key=lambda c: -var_imp[c])[:m]
    chosen = [c for c in X.columns if c in chosen]
    proto = []
    for c in chosen:
        v = X[c]
        if types[c] == 'num':
            vv = v.values.astype(float)
            if len(np.unique(vv)) <= 5:
                edges = np.unique(vv)[1:]
            else:
                edges = np.unique(np.quantile(vv, qs))
                edges = edges[edges > vv.min()]
            cv = CardVar(c, 'num', edges=edges, points=np.zeros(len(edges) + 1, dtype=int))
            cv.labels = [f'< {edges[0]:g}'] + [f'[{edges[i]:g}, {edges[i+1]:g})' for i in range(len(edges) - 1)] + [f'>= {edges[-1]:g}']
        else:
            counts = v.value_counts()
            levels = [l for l in counts.index if counts[l] >= 5]
            rare = [l for l in counts.index if counts[l] < 5]
            n_cells = len(levels) + (1 if rare else 0)
            cv = CardVar(c, 'cat', levels=levels, points=np.zeros(n_cells, dtype=int),
                         labels=[str(l) for l in levels] + (['other'] if rare else []))
        proto.append(cv)
    C = np.stack([v.cell(X[v.col].values) for v in proto], 1)
    cols, owners = [], []
    for j, v in enumerate(proto):
        for c in range(1, v.n_cells):
            cols.append((C[:, j] == c).astype(float)); owners.append((j, c))
    F = np.stack(cols, 1)
    lr = LogisticRegression(C=1.0, max_iter=5000).fit(F, y)
    beta = [np.zeros(v.n_cells) for v in proto]
    for (j, c), w in zip(owners, lr.coef_[0]):
        beta[j][c] = w
    rng_tot = sum(b.max() - b.min() for b in beta)
    scale = total / max(rng_tot, 1e-9)
    for j, v in enumerate(proto):
        v.points = np.round((beta[j] - beta[j].min()) * scale).astype(int)
    card = Card(proto, a=0.0, b=1.0, name='AutoScore')
    s = card.score(X)
    link = LogisticRegression(C=1e4, max_iter=5000).fit(s[:, None], y)
    card.a, card.b = float(link.intercept_[0]), float(link.coef_[0, 0])
    return card
