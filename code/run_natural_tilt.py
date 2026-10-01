"""Exponential tilt fitted by two-fold cross-fitting on the naturally incomplete test records
(cards developed on the complete development records, as in run_natural.py)."""
import os, sys, json, time, argparse, warnings
import numpy as np
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split

warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(__file__))
import data, cards, exam
from run_tilt import tilt, DELTAS
from run_natural import DATASETS


def run_job(name, seed, outdir):
    t0 = time.time()
    X, y, types, dom = data.load(name, complete_case=False)
    tr, te = train_test_split(np.arange(len(y)), test_size=0.25, stratify=y, random_state=seed)
    Xtr, Xte = X.iloc[tr].reset_index(drop=True), X.iloc[te].reset_index(drop=True)
    ytr, yte = y[tr], y[te]
    ok = Xtr.notna().all(axis=1).values
    Xdev, ydev = Xtr[ok].reset_index(drop=True), ytr[ok]
    enc = exam.Encoder().fit(Xtr, types)
    learners = {'FasterRisk': cards.fit_fasterrisk(Xdev, ydev, types, k=8),
                'AutoScore': cards.fit_autoscore(Xdev, ydev, types, m=6, seed=seed)}
    half = np.random.default_rng(777 + seed).uniform(size=len(yte)) < 0.5
    res = dict(dataset=name, seed=seed, deltas=DELTAS, out={})
    for lname, card in learners.items():
        cm = exam.CellModel(card, enc, seed=seed).fit(Xtr)
        C = card.cells(Xte); aff = (C < 0).any(1)
        Q = cm.predict(Xte)
        preds = np.array([exam.ScoreDist(card, C, tilt(card, Q, dl)).expected_risk() for dl in DELTAS])
        p = np.zeros(len(yte)); chosen = []
        for a, b in [(half, ~half), (~half, half)]:
            bs = [np.mean((preds[i, a & aff] - yte[a & aff]) ** 2) if (a & aff).any() else 0.0 for i in range(len(DELTAS))]
            i = int(np.argmin(bs)); chosen.append(DELTAS[i]); p[b] = preds[i, b]
        o = dict(deltas=chosen, brier=float(brier_score_loss(yte, p)), brier0=float(brier_score_loss(yte, preds[DELTAS.index(0)])))
        if aff.sum() > 5 and len(np.unique(yte[aff])) == 2:
            o.update(brier_aff=float(brier_score_loss(yte[aff], p[aff])), auc_aff=float(roc_auc_score(yte[aff], p[aff])),
                     brier_aff0=float(brier_score_loss(yte[aff], preds[DELTAS.index(0)][aff])))
        res['out'][lname] = o
    res['time'] = time.time() - t0
    os.makedirs(outdir, exist_ok=True)
    json.dump(res, open(os.path.join(outdir, f'{name}_s{seed}.json'), 'w'))
    return res['time']


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', default=','.join(DATASETS))
    ap.add_argument('--seeds', default='0-19')
    ap.add_argument('--out', default=os.path.join(os.path.dirname(__file__), '..', 'results', 'natural_tilt'))
    a = ap.parse_args()
    lo, hi = map(int, a.seeds.split('-'))
    for s in range(lo, hi + 1):
        for n in a.datasets.split(','):
            if os.path.exists(os.path.join(a.out, f'{n}_s{s}.json')):
                continue
            print(n, s, f'{run_job(n, s, a.out):.0f}s', flush=True)
