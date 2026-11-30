"""Logistic and gradient-boosted cell models at a 40% missing rate under MCAR (first three splits).
Writes results_rev/cellmodels/<dataset>_s<seed>.json."""
import os, sys, json, time, argparse, warnings
import numpy as np
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss
from sklearn.model_selection import train_test_split

warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(__file__))
import data, cards, exam, baselines as bl
from run_bench import risk_direction
from run_seq_real import masks_like_main

ROOT = os.path.join(os.path.dirname(__file__), '..', 'results_rev')


class CellModelGBM(exam.CellModel):
    """The cell model with gradient-boosted trees in place of the multinomial logistic regressions."""

    def fit(self, X):
        import lightgbm as lgb
        rng = np.random.default_rng(self.seed)
        n = len(X)
        n_aug = int(np.clip(self.n_rows // n, 3, 12))
        cols = self.enc.cols if self.use_aux else [v.col for v in self.card.vars]
        self.feat_idx = self.enc.columns_of(cols)
        Fs, Cs = [], []
        C_full = self.card.cells(X)
        for _ in range(n_aug):
            M = exam.mcar_mask((n, len(self.enc.cols)), rng)
            Xm = X.copy()
            for i, c in enumerate(self.enc.cols):
                Xm.loc[M[:, i], c] = np.nan
            Fs.append(self.enc.transform(Xm)); Cs.append(C_full)
        F = np.vstack(Fs); Cc = np.vstack(Cs)
        self.models, self.priors = [], []
        for j, v in enumerate(self.card.vars):
            G = self.enc.hide(F, v.col)[:, self.feat_idx]
            yj = Cc[:, j]
            okj = C_full[:, j] >= 0
            self.priors.append(np.bincount(C_full[okj, j], minlength=v.n_cells) / max(1, okj.sum()))
            if len(np.unique(yj)) < 2:
                self.models.append(None); continue
            m = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=20, subsample=0.8,
                                   subsample_freq=1, colsample_bytree=0.8, random_state=self.seed, n_jobs=1, verbose=-1)
            m.fit(G, yj)
            self.models.append(m)
        return self


def run_job(name, seed):
    X, y, types, dom = data.load(name)
    tr, te = train_test_split(np.arange(len(y)), test_size=0.25, stratify=y, random_state=seed)
    Xtr, Xte = X.iloc[tr].reset_index(drop=True), X.iloc[te].reset_index(drop=True)
    ytr, yte = y[tr], y[te]
    side = risk_direction(Xtr, ytr, types)
    masks = masks_like_main(Xte, Xtr, ytr, types, seed, side)
    Xm = bl.mask_frame(Xte, masks['MCAR@0.4'])
    enc = exam.Encoder().fit(Xtr, types)
    learners = {'FasterRisk': cards.fit_fasterrisk(Xtr, ytr, types, k=8), 'AutoScore': cards.fit_autoscore(Xtr, ytr, types, m=6, seed=seed)}
    res = dict(dataset=name, seed=seed, out={})
    pit_rng = np.random.default_rng(50_000 + seed)
    for lname, card in learners.items():
        tau = float(ytr.mean())
        C = card.cells(Xm); aff = (C < 0).any(1)
        Cf = card.cells(Xte)
        s_full = card.score(Xte); R_full = card.risk(s_full)
        o = {}
        for fam, cls in [('LR', exam.CellModel), ('GBDT', CellModelGBM)]:
            t0 = time.perf_counter(); cm = cls(card, enc, seed=seed).fit(Xtr); t_fit = time.perf_counter() - t0
            t0 = time.perf_counter(); Q = cm.predict(Xm); t_pred = time.perf_counter() - t0
            sd = exam.ScoreDist(card, C, Q); er = sd.expected_risk()
            ll = []
            for j in range(len(card.vars)):
                mj = C[:, j] < 0
                ll += np.log(Q[j][mj, Cf[mj, j]]).tolist()
            u = sd.pit(s_full, pit_rng)
            d, pflip = sd.decision_stats(tau, er)
            flip = (d == 1) != (R_full >= tau)
            a = aff
            fb = np.minimum((pflip[a] * 10).astype(int), 9)
            sp = np.bincount(fb, pflip[a], 10); sf = np.bincount(fb, flip[a].astype(float), 10)
            p = np.clip(er, 1e-6, 1 - 1e-6)
            o[fam] = dict(cell_ll=float(np.mean(ll)), auc=float(roc_auc_score(yte, p)), brier=float(brier_score_loss(yte, p)),
                          logloss=float(log_loss(yte, p)), cov90=float(np.mean((u[a] >= 0.05) & (u[a] <= 0.95))),
                          ece_flip=float(np.abs(sp - sf).sum() / max(1, a.sum())), fit_s=t_fit,
                          pred_ms_per_1000=1000.0 * 1000.0 * t_pred / len(Xm))
        res['out'][lname] = o
    os.makedirs(os.path.join(ROOT, 'cellmodels'), exist_ok=True)
    json.dump(res, open(os.path.join(ROOT, 'cellmodels', f'{name}_s{seed}.json'), 'w'))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', default=','.join(data.LOADERS))
    ap.add_argument('--seeds', default='0-2')
    a = ap.parse_args()
    lo, hi = map(int, a.seeds.split('-'))
    for s in range(lo, hi + 1):
        for n in a.datasets.split(','):
            if os.path.exists(os.path.join(ROOT, 'cellmodels', f'{n}_s{s}.json')):
                continue
            t = time.time(); run_job(n, s); print(n, s, f'{time.time() - t:.0f}s', flush=True)
