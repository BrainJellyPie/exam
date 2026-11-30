"""Additional label-tier and measurement-selection experiments (first three splits of every dataset).

1. delta-adjusted multiple imputation: the 10 MICE posterior draws with the imputed numeric values shifted by delta times the
   development standard deviation toward the higher-risk side, delta fitted by the same two-fold cross-fitting as the tilt.
2. A missingness mechanism outside the tilt family (MNAR-tails): numeric values in the outer quartiles of the development
   data are hidden more often than central values, so both the lowest and the highest cells are blank more often.
3. Per-item tilts fitted by coordinate descent with the same two-fold cross-fitting.
4. Measurement selection (five rules) under grouped missingness, for all incomplete records and for records with V >= 1.15.
Writes results_rev/extra/<dataset>_s<seed>.json and results_rev/extra_rec/<dataset>_s<seed>.npz."""
import os, sys, json, time, argparse, warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(__file__))
import data, cards, exam, baselines as bl
import revlib as rv
from run_bench import RATES, MECH_RATE, risk_direction, make_mask
from run_bench_rev import method_preds
from run_tilt import DELTAS

ROOT = os.path.join(os.path.dirname(__file__), '..', 'results_rev')
DMI = [-2, -1.5, -1, -0.75, -0.5, -0.25, 0, 0.25, 0.5, 0.75, 1, 1.5, 2]
KAPPA = 0.6


def tails_mask(X, Xdev, types, r, rng):
    n, p = X.shape
    P = np.full((n, p), r)
    for i, c in enumerate(X.columns):
        if types[c] == 'num':
            q1, q3 = np.quantile(Xdev[c].values.astype(float), [0.25, 0.75])
            v = X[c].values.astype(float)
            ext = (v < q1) | (v > q3)
            P[:, i] = np.where(ext, r * (1 + KAPPA), r * (1 - KAPPA))
    return rng.uniform(size=(n, p)) < np.clip(P, 0, 0.98)


def shift_draws(draws, M, cols, types, side, sd, delta):
    out = []
    for Xd in draws:
        Z = Xd.copy()
        for i, c in enumerate(cols):
            if types[c] == 'num' and M[:, i].any():
                s = side[c][2]
                Z.loc[M[:, i], c] = Z.loc[M[:, i], c].astype(float) + delta * s * sd[c]
        out.append(Z)
    return out


def tilt_items(card, Q, deltas):
    out = []
    for j, v in enumerate(card.vars):
        rng_ = max(1, v.points.max() - v.points.min())
        w = np.exp(deltas[j] * (v.points - v.points.min()) / rng_)
        q = Q[j] * w[None, :]
        out.append(q / q.sum(1, keepdims=True))
    return out


def brier(y, p):
    return float(np.mean((p - y) ** 2))


def fit_items(card, C, Q, y, idx, sweeps=2):
    """Coordinate descent over per-item tilts on the records idx (Brier score)."""
    m = len(card.vars)
    d = np.zeros(m)
    Ci, Qi = C[idx], [q[idx] for q in Q]
    blank_items = [j for j in range(m) if (Ci[:, j] < 0).any()]
    best = brier(y[idx], exam.ScoreDist(card, Ci, tilt_items(card, Qi, d)).expected_risk())
    for _ in range(sweeps):
        for j in blank_items:
            for g in DELTAS:
                dd = d.copy(); dd[j] = g
                b = brier(y[idx], exam.ScoreDist(card, Ci, tilt_items(card, Qi, dd)).expected_risk())
                if b < best - 1e-12:
                    best, d = b, dd
    return d


def crossfit_items(card, C, Q, y, aff, half):
    er = exam.ScoreDist(card, C, Q).expected_risk()
    out = er.copy(); fitted = []
    for a, b in [(half, ~half), (~half, half)]:
        ia = np.flatnonzero(a & aff); ib = np.flatnonzero(b)
        if len(ia) < 5:
            continue
        d = fit_items(card, C, Q, y, ia)
        fitted.append(d.tolist())
        Cb, Qb = C[ib], [q[ib] for q in Q]
        out[ib] = exam.ScoreDist(card, Cb, tilt_items(card, Qb, d)).expected_risk()
    return out, fitted


def run_job(name, seed):
    t_job = time.time()
    X, y, types, dom = data.load(name)
    tr, te = train_test_split(np.arange(len(y)), test_size=0.25, stratify=y, random_state=seed)
    Xtr, Xte = X.iloc[tr].reset_index(drop=True), X.iloc[te].reset_index(drop=True)
    ytr, yte = y[tr], y[te]
    rng = np.random.default_rng(10_000 + seed)
    imp = bl.Imputers(Xtr, types, seed=seed, mi_draws=10)
    enc = exam.Encoder().fit(Xtr, types)
    side = risk_direction(Xtr, ytr, types)
    nums = [c for c in X.columns if types[c] == 'num']
    anchor = max(nums, key=lambda c: abs(pd.Series(Xtr[c].values).rank().corr(pd.Series(ytr.astype(float))))) if nums else X.columns[0]
    learners = {'FasterRisk': cards.fit_fasterrisk(Xtr, ytr, types, k=8), 'AutoScore': cards.fit_autoscore(Xtr, ytr, types, m=6, seed=seed)}
    # masks in the order of the main benchmark, so that MNAR-N and MNAR-A are the same masks
    conds = [('MCAR', r) for r in RATES] + [(m, MECH_RATE) for m in ['MAR', 'MNAR-normal', 'MNAR-abnormal']]
    masks = {f'{m}@{r}': make_mask(Xte, m, r, rng, side, anchor) for m, r in conds}
    rng2 = np.random.default_rng(20_000 + seed)
    Mmix, _ = rv.mixed_mask(Xte, MECH_RATE, rng2, side)
    groups = rv.variable_clusters(Xtr, types)
    Mpan = rv.panel_mask(Xte, MECH_RATE, rng2, groups)
    Mtail = tails_mask(Xte, Xtr, types, MECH_RATE, np.random.default_rng(50_000 + seed))
    M = {'MNAR-normal@0.4': masks['MNAR-normal@0.4'], 'MNAR-abnormal@0.4': masks['MNAR-abnormal@0.4'], 'MNAR-mixed@0.4': Mmix,
         'MNAR-tails@0.4': Mtail}
    Xms = {k: bl.mask_frame(Xte, Mk) for k, Mk in M.items()}
    sd = {c: float(np.std(Xtr[c].values.astype(float))) for c in nums}
    draws = {k: imp.draws(Xm) for k, Xm in Xms.items()}
    imputed = {}
    kt = 'MNAR-tails@0.4'
    for w in ['mean', 'knn', 'mice', 'missforest']:
        imputed[(kt, w)] = imp.impute(Xms[kt], w)
    half = np.random.default_rng(777 + seed).uniform(size=len(yte)) < 0.5
    REC = {'y': yte, 'half': half}
    res = dict(dataset=name, seed=seed, n_test=int(len(te)), out={})
    for lname, card in learners.items():
        tau = float(ytr.mean())
        cm = exam.CellModel(card, enc, seed=seed).fit(Xtr)
        prior = bl.cell_prior(card, Xtr)
        pat = bl.PatternLR(card, Xtr, ytr)
        s_full = card.score(Xte); R_full = card.risk(s_full)
        REC[f'{lname}|Complete'] = R_full
        o = {}
        for k, Xm in Xms.items():
            C = card.cells(Xm); aff = (C < 0).any(1)
            Q = cm.predict(Xm)
            REC[f'{lname}|{k}|aff'] = aff
            REC[f'{lname}|{k}|EXAM'] = exam.ScoreDist(card, C, Q).expected_risk()
            REC[f'{lname}|{k}|tilt'] = rv.tilt_path(card, C, Q)
            REC[f'{lname}|{k}|dmi'] = np.stack([np.mean([card.risk(card.score(Xd)) for Xd in
                                                         shift_draws(draws[k], M[k], list(Xte.columns), types, side, sd, d)], 0)
                                                for d in DMI])
            pit, fitted = crossfit_items(card, C, Q, yte.astype(float), aff, half)
            REC[f'{lname}|{k}|pitem'] = pit
            o[k] = dict(item_deltas=fitted)
            if k == kt:
                P = method_preds(card, k, Xm, C, R_full, prior, imputed, draws, pat, {}, cm, cm)
                for mname, p in P.items():
                    if mname != 'Complete':
                        REC[f'{lname}|{k}|{mname}'] = p
        # measurement selection under grouped missingness
        Xp = bl.mask_frame(Xte, Mpan)
        C = card.cells(Xp); Q = cm.predict(Xp)
        rho, _ = rv.residual_corr(card, cm, Xtr, np.random.default_rng(30_000 + seed))
        vr = rv.variance_ratio(card, C, Q, rho)
        reps = rv.representative_values(card, Xtr)
        o['voi_panel'] = rv.acquisition_rev(card, cm, Xp, Xte, tau, np.random.default_rng(seed), reps)
        hv = np.flatnonzero(((C < 0).sum(1) >= 2) & (vr >= 1.15))
        o['n_highvr'] = int(len(hv))
        if len(hv) >= 10:
            o['voi_panel_highvr'] = rv.acquisition_rev(card, cm, Xp.iloc[hv].reset_index(drop=True), Xte.iloc[hv].reset_index(drop=True),
                                                       tau, np.random.default_rng(seed), reps)
        res['out'][lname] = o
    res['time'] = time.time() - t_job
    for sub in ['extra', 'extra_rec']:
        os.makedirs(os.path.join(ROOT, sub), exist_ok=True)
    np.savez_compressed(os.path.join(ROOT, 'extra_rec', f'{name}_s{seed}.npz'),
                        **{k: (np.asarray(v).astype(np.float32) if np.asarray(v).dtype.kind == 'f' else np.asarray(v)) for k, v in REC.items()})
    json.dump(res, open(os.path.join(ROOT, 'extra', f'{name}_s{seed}.json'), 'w'), default=float)
    return res['time']


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', default='biopsy,diabetes,pima,heart,german,cardapp,hmda,rotterdam,stroke,flchain,hmeq,credit,thyroid,lending')
    ap.add_argument('--seeds', default='0-2')
    a = ap.parse_args()
    lo, hi = map(int, a.seeds.split('-'))
    for s in range(lo, hi + 1):
        for n in a.datasets.split(','):
            if os.path.exists(os.path.join(ROOT, 'extra', f'{n}_s{s}.json')):
                continue
            print(n, s, f'{run_job(n, s):.0f}s', flush=True)
