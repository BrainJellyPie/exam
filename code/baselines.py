"""Test-time handling baselines for a fixed point-based risk card."""
import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.linear_model import BayesianRidge, LogisticRegression
from sklearn.ensemble import ExtraTreesRegressor


class Codec:
    """Standardized numeric + one-hot categorical, with NaN for missing entries."""

    def fit(self, X, types):
        self.cols, self.types = list(X.columns), types
        self.mu, self.sd, self.levels, self.slices = {}, {}, {}, {}
        k = 0
        for c in self.cols:
            if types[c] == 'num':
                v = X[c].astype(float)
                self.mu[c], self.sd[c] = v.mean(), v.std() + 1e-9
                self.slices[c] = slice(k, k + 1); k += 1
            else:
                self.levels[c] = list(X[c].dropna().value_counts().index)
                self.slices[c] = slice(k, k + len(self.levels[c])); k += len(self.levels[c])
        self.dim = k
        return self

    def encode(self, X):
        A = np.zeros((len(X), self.dim))
        for c in self.cols:
            sl = self.slices[c]
            v = X[c].values
            miss = pd.isna(v)
            if self.types[c] == 'num':
                A[:, sl.start] = (np.asarray(v, float) - self.mu[c]) / self.sd[c]
            else:
                codes = pd.Categorical(v, categories=self.levels[c]).codes
                ok = np.flatnonzero(codes >= 0)
                A[ok, sl.start + codes[ok]] = 1.0
            A[miss, sl] = np.nan
        return A

    def decode(self, A):
        out = {}
        for c in self.cols:
            sl = self.slices[c]
            if self.types[c] == 'num':
                out[c] = A[:, sl.start] * self.sd[c] + self.mu[c]
            else:
                out[c] = np.array(self.levels[c], dtype=object)[np.argmax(A[:, sl], 1)]
        return pd.DataFrame(out)


def mask_frame(X, M):
    Xm = X.copy()
    for i, c in enumerate(X.columns):
        if M[:, i].any():
            Xm.loc[M[:, i], c] = np.nan
    return Xm


class Imputers:
    """Mean/mode, kNN, MICE (posterior mean), MissForest-style chained trees, MICE multiple imputation."""

    def __init__(self, X, types, seed=0, mi_draws=10, fit_rows=4000):
        rng = np.random.default_rng(seed)
        self.codec = Codec().fit(X, types)
        A = self.codec.encode(X)
        if len(A) > fit_rows:
            A = A[rng.choice(len(A), fit_rows, replace=False)]
        # a masked copy lets the chained imputers iterate (the development data itself is complete)
        Mcopy = rng.uniform(size=(len(A), len(self.codec.cols))) < 0.3
        B = A.copy()
        for i, c in enumerate(self.codec.cols):
            B[Mcopy[:, i], self.codec.slices[c]] = np.nan
        AB = np.vstack([A, B])
        self.mean = SimpleImputer(strategy='mean').fit(A)
        self.knn = KNNImputer(n_neighbors=5).fit(A)
        nn = min(20, A.shape[1] - 1) if A.shape[1] > 21 else None
        self.mice = IterativeImputer(estimator=BayesianRidge(), max_iter=10, n_nearest_features=nn,
                                     random_state=seed, tol=1e-3).fit(AB)
        self.mf = IterativeImputer(estimator=ExtraTreesRegressor(n_estimators=30, min_samples_leaf=3, max_features=0.5,
                                                                 random_state=seed, n_jobs=1),
                                   max_iter=4, n_nearest_features=nn, random_state=seed, tol=1e-3).fit(AB)
        self.mi = IterativeImputer(estimator=BayesianRidge(), max_iter=10, n_nearest_features=nn, sample_posterior=True,
                                   random_state=seed + 1000, tol=1e-3).fit(AB)
        self.mi_draws = mi_draws

    def impute(self, Xm, which):
        A = self.codec.encode(Xm)
        if not np.isnan(A).any():
            return Xm.reset_index(drop=True)
        imp = dict(mean=self.mean, knn=self.knn, mice=self.mice, missforest=self.mf)[which]
        Z = imp.transform(A)
        return self._merge(Xm, Z)

    def draws(self, Xm):
        A = self.codec.encode(Xm)
        out = []
        for _ in range(self.mi_draws):
            out.append(self._merge(Xm, self.mi.transform(A)))
        return out

    def _merge(self, Xm, Z):
        D = self.codec.decode(Z)
        Xo = Xm.reset_index(drop=True).copy()
        for c in Xo.columns:
            miss = Xo[c].isna().values
            if miss.any():
                Xo.loc[miss, c] = D[c].values[miss]
        return Xo


def cell_prior(card, X):
    C = card.cells(X)
    return [np.bincount(C[C[:, j] >= 0, j], minlength=v.n_cells) / max(1, (C[:, j] >= 0).sum())
            for j, v in enumerate(card.vars)]


def score_zero(card, C):
    return np.nansum(card.points(C), 1)


def score_mode(card, C, prior):
    P = card.points(C)
    for j, v in enumerate(card.vars):
        miss = C[:, j] < 0
        P[miss, j] = v.points[np.argmax(prior[j])]
    return P.sum(1)


def score_marginal(card, C, prior):
    P = card.points(C)
    for j, v in enumerate(card.vars):
        miss = C[:, j] < 0
        P[miss, j] = float(prior[j] @ v.points)
    return P.sum(1)


class PatternLR:
    """Reference: a separate logistic model on the observed card cells for every missingness pattern."""

    def __init__(self, card, X, y):
        self.card, self.y = card, y
        self.Ctr = card.cells(X)
        self.cache = {}

    def _design(self, C, obs):
        cols = []
        for j in obs:
            v = self.card.vars[j]
            for c in range(1, v.n_cells):
                cols.append((C[:, j] == c).astype(float))
        return np.stack(cols, 1) if cols else np.zeros((len(C), 0))

    def predict(self, C):
        out = np.zeros(len(C))
        miss = C < 0
        pats = {}
        for r in range(len(C)):
            pats.setdefault(tuple(np.flatnonzero(~miss[r])), []).append(r)
        for obs, rows in pats.items():
            rows = np.array(rows)
            if obs not in self.cache:
                F = self._design(self.Ctr, obs)
                if F.shape[1] == 0 or len(np.unique(self.y)) < 2:
                    self.cache[obs] = ('const', self.y.mean())
                else:
                    self.cache[obs] = ('lr', LogisticRegression(C=1.0, max_iter=3000).fit(F, self.y))
            kind, m = self.cache[obs]
            if kind == 'const':
                out[rows] = m
            else:
                out[rows] = m.predict_proba(self._design(C[rows], obs))[:, 1]
        return out


class GBDTRef:
    """Reference black box: gradient boosting on all raw variables, trained on masked copies."""

    def __init__(self, X, y, types, seed=0, n_rows=40000):
        import lightgbm as lgb
        rng = np.random.default_rng(seed)
        self.types = types
        self.cats = {c: list(X[c].dropna().value_counts().index) for c in X.columns if types[c] == 'cat'}
        n_aug = int(np.clip(n_rows // len(X), 3, 12))
        Xs, ys = [], []
        for _ in range(n_aug):
            M = rng.uniform(size=X.shape) < rng.uniform(0, 0.8, size=(len(X), 1))
            Xs.append(self._num(mask_frame(X, M))); ys.append(y)
        A = np.vstack(Xs); yy = np.concatenate(ys)
        self.m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=20,
                                    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=seed,
                                    n_jobs=1, verbose=-1)
        self.m.fit(A, yy, categorical_feature=[i for i, c in enumerate(X.columns) if types[c] == 'cat'])

    def _num(self, X):
        A = np.zeros(X.shape)
        for i, c in enumerate(X.columns):
            if self.types[c] == 'num':
                A[:, i] = X[c].astype(float).values
            else:
                codes = pd.Categorical(X[c].values, categories=self.cats[c]).codes.astype(float)
                codes[codes < 0] = np.nan
                A[:, i] = codes
        return A

    def predict(self, Xm):
        return self.m.predict_proba(self._num(Xm))[:, 1]
