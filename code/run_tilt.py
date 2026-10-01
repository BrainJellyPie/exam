"""Exponential tilt of the cell probabilities of the blank items (FasterRisk cards).

pi_j^delta(c) is proportional to q_j(c | x_obs) * exp(delta * (p_j(c) - min p_j) / (max p_j - min p_j)),
so delta is the log odds of the highest-point cell against the lowest-point cell relative to the MAR posterior.
Masks reproduce those of run_bench.py exactly (same generator and call order)."""
import os, sys, json, time, argparse, warnings
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.model_selection import train_test_split

warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(__file__))
import data, cards, exam, baselines as bl
from run_bench import make_mask, risk_direction, RATES, MECH_RATE

DELTAS = [-4, -3, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 3, 4]


def tilt(card, Q, delta):
    out = []
    for j, v in enumerate(card.vars):
        rng_ = max(1, v.points.max() - v.points.min())
        w = np.exp(delta * (v.points - v.points.min()) / rng_)
        q = Q[j] * w[None, :]
        out.append(q / q.sum(1, keepdims=True))
    return out


def run_job(name, seed, outdir):
    t0 = time.time()
    X, y, types, dom = data.load(name)
    tr, te = train_test_split(np.arange(len(y)), test_size=0.25, stratify=y, random_state=seed)
    Xtr, Xte = X.iloc[tr].reset_index(drop=True), X.iloc[te].reset_index(drop=True)
    ytr, yte = y[tr], y[te]
    rng = np.random.default_rng(10_000 + seed)
    side = risk_direction(Xtr, ytr, types)
    nums = [c for c in X.columns if types[c] == 'num']
    anchor = max(nums, key=lambda c: abs(pd.Series(Xtr[c].values).rank().corr(pd.Series(ytr.astype(float))))) if nums else X.columns[0]
    conds = [('MCAR', r) for r in RATES] + [(m, MECH_RATE) for m in ['MAR', 'MNAR-normal', 'MNAR-abnormal']]
    masks = {f'{m}@{r}': make_mask(Xte, m, r, rng, side, anchor) for m, r in conds}
    card = cards.fit_fasterrisk(Xtr, ytr, types, k=8)
    enc = exam.Encoder().fit(Xtr, types)
    cm = exam.CellModel(card, enc, seed=seed).fit(Xtr)
    tau = float(ytr.mean())
    R_full = card.risk(card.score(Xte))
    half = np.random.default_rng(777 + seed).uniform(size=len(yte)) < 0.5
    res = dict(dataset=name, seed=seed, deltas=DELTAS, curves={})
    for k in ['MCAR@0.4', 'MAR@0.4', 'MNAR-normal@0.4', 'MNAR-abnormal@0.4']:
        Xm = bl.mask_frame(Xte, masks[k])
        C = card.cells(Xm)
        Q = cm.predict(Xm)
        cur = dict(brier=[], auc=[], mae=[], flip=[], er=[])
        preds = []
        for dl in DELTAS:
            sd = exam.ScoreDist(card, C, tilt(card, Q, dl))
            p = sd.expected_risk(); preds.append(p)
            cur['brier'].append(float(brier_score_loss(yte, p))); cur['auc'].append(float(roc_auc_score(yte, p)))
            cur['mae'].append(float(np.abs(p - R_full).mean()))
            cur['flip'].append(float(np.mean((p >= tau) != (R_full >= tau))))
        preds = np.array(preds)
        # two-fold cross-fitting of delta on labeled halves of the deployment sample
        pfit = np.zeros(len(yte)); chosen = []
        for a, b in [(half, ~half), (~half, half)]:
            bs = [np.mean((preds[i, a] - yte[a]) ** 2) for i in range(len(DELTAS))]
            i = int(np.argmin(bs)); chosen.append(DELTAS[i]); pfit[b] = preds[i, b]
        cur['crossfit'] = dict(brier=float(brier_score_loss(yte, pfit)), auc=float(roc_auc_score(yte, pfit)), deltas=chosen)
        res['curves'][k] = cur
    res['time'] = time.time() - t0
    os.makedirs(outdir, exist_ok=True)
    json.dump(res, open(os.path.join(outdir, f'{name}_s{seed}.json'), 'w'))
    return res['time']


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', default=','.join(data.LOADERS))
    ap.add_argument('--seeds', default='0-19')
    ap.add_argument('--out', default=os.path.join(os.path.dirname(__file__), '..', 'results', 'tilt'))
    a = ap.parse_args()
    lo, hi = map(int, a.seeds.split('-'))
    for s in range(lo, hi + 1):
        for n in a.datasets.split(','):
            if os.path.exists(os.path.join(a.out, f'{n}_s{s}.json')):
                continue
            print(n, s, f'{run_job(n, s, a.out):.0f}s', flush=True)
