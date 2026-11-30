"""The Nottingham Prognostic Index (NPI) with its published points on the Rotterdam data. Only the intercept and slope of
the risk link are estimated on the development records. The treatment variables are excluded, since treatment is decided
after the index. Writes results_rev/npi/npi_s<seed>.json."""
import os, sys, json, time, argparse, warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(__file__))
import data, cards, exam, baselines as bl
from run_bench import RATES, MECH_RATE, risk_direction, make_mask, metrics, acquisition
from run_bench_rev import method_preds

ROOT = os.path.join(os.path.dirname(__file__), '..', 'results_rev')


def npi_card(Xtr, ytr):
    """Points are ten times the NPI terms, shifted so that the lowest cell of each item has zero points: tumor size
    0.2 x {1.0, 3.5, 6.0} cm, nodal stage 1 to 3, and histological grade (2 or 3 in the data)."""
    vs = [cards.CardVar(col='size', kind='cat', levels=['<=20', '20-50', '>50'], points=np.array([0, 5, 10]),
                        labels=['<=20 mm', '20-50 mm', '>50 mm']),
          cards.CardVar(col='nodes', kind='num', edges=np.array([1.0, 4.0]), points=np.array([0, 10, 20]),
                        labels=['0', '1-3', '>=4']),
          cards.CardVar(col='grade', kind='cat', levels=['2', '3'], points=np.array([0, 10]), labels=['2', '3'])]
    card = cards.Card(vars=vs, a=0.0, b=1.0, name='NPI')
    s = card.score(Xtr).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, max_iter=2000).fit(s, ytr)
    card.a, card.b = float(lr.intercept_[0]), float(lr.coef_[0, 0])
    return card


def run_job(seed, outdir):
    t_job = time.time()
    X, y, types, dom = data.load('rotterdam')
    X = X.drop(columns=['hormon', 'chemo'])
    for c in ['hormon', 'chemo']:
        types.pop(c)
    tr, te = train_test_split(np.arange(len(y)), test_size=0.25, stratify=y, random_state=seed)
    Xtr, Xte = X.iloc[tr].reset_index(drop=True), X.iloc[te].reset_index(drop=True)
    ytr, yte = y[tr], y[te]
    rng = np.random.default_rng(10_000 + seed)
    imp = bl.Imputers(Xtr, types, seed=seed, mi_draws=10)
    gb = bl.GBDTRef(Xtr, ytr, types, seed=seed)
    enc = exam.Encoder().fit(Xtr, types)
    side = risk_direction(Xtr, ytr, types)
    nums = [c for c in X.columns if types[c] == 'num']
    anchor = max(nums, key=lambda c: abs(pd.Series(Xtr[c].values).rank().corr(pd.Series(ytr.astype(float)))))
    conds = [('MCAR', r) for r in RATES] + [(m, MECH_RATE) for m in ['MAR', 'MNAR-normal', 'MNAR-abnormal']]
    masks = {f'{m}@{r}': make_mask(Xte, m, r, rng, side, anchor) for m, r in conds}
    Xms = {k: bl.mask_frame(Xte, M) for k, M in masks.items()}
    imputed, draws = {}, {}
    for k, Xm in Xms.items():
        for w in ['mean', 'knn', 'mice', 'missforest']:
            imputed[(k, w)] = imp.impute(Xm, w)
        draws[k] = imp.draws(Xm)
    gbp = {k: gb.predict(Xm) for k, Xm in Xms.items()}
    card = npi_card(Xtr, ytr)
    tau = float(ytr.mean())
    cm = exam.CellModel(card, enc, seed=seed).fit(Xtr)
    prior = bl.cell_prior(card, Xtr)
    pat = bl.PatternLR(card, Xtr, ytr)
    s_full = card.score(Xte); R_full = card.risk(s_full)
    res = dict(seed=seed, card=card.describe(), a=card.a, b=card.b, tau=tau, metrics={}, dist={})
    for k, Xm in Xms.items():
        C = card.cells(Xm); aff = (C < 0).any(1)
        P = method_preds(card, k, Xm, C, R_full, prior, imputed, draws, pat, gbp, cm, cm)
        res['metrics'][k] = {m: metrics(yte, p, R_full, tau, aff) for m, p in P.items()}
        sd = exam.exam_predict(card, cm, Xm)
        lo, hi, _, _ = sd.hard_interval()
        u = sd.pit(s_full, rng)
        res['dist'][k] = dict(certified=float(np.mean(((lo >= tau) | (hi < tau))[aff])),
                              pit_cov={str(l): float(np.mean((u[aff] >= (1 - l) / 2) & (u[aff] <= (1 + l) / 2))) for l in [0.5, 0.9]})
    res['voi'] = acquisition(card, cm, Xms['MCAR@0.4'], Xte, tau, np.random.default_rng(seed))
    res['time'] = time.time() - t_job
    os.makedirs(outdir, exist_ok=True)
    json.dump(res, open(os.path.join(outdir, f'npi_s{seed}.json'), 'w'))
    return res['time']


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', default='0-19')
    a = ap.parse_args()
    out = os.path.join(ROOT, 'npi')
    lo, hi = map(int, a.seeds.split('-'))
    for s in range(lo, hi + 1):
        if os.path.exists(os.path.join(out, f'npi_s{s}.json')):
            continue
        print('npi', s, f'{run_job(s, out):.0f}s', flush=True)
