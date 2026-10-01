"""Case study on the Heart data (first split, FasterRisk card, 40% MCAR mask of the benchmark).
Writes results/case_study.json with the card and three incomplete test records."""
import os, sys, json, warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(__file__))
import data, cards, exam, baselines as bl
from run_bench import make_mask, risk_direction, RATES, MECH_RATE

name, seed = 'heart', 0
X, y, types, dom = data.load(name)
tr, te = train_test_split(np.arange(len(y)), test_size=0.25, stratify=y, random_state=seed)
Xtr, Xte = X.iloc[tr].reset_index(drop=True), X.iloc[te].reset_index(drop=True)
ytr, yte = y[tr], y[te]
rng = np.random.default_rng(10_000 + seed)
side = risk_direction(Xtr, ytr, types)
nums = [c for c in X.columns if types[c] == 'num']
anchor = max(nums, key=lambda c: abs(pd.Series(Xtr[c].values).rank().corr(pd.Series(ytr.astype(float)))))
conds = [('MCAR', r) for r in RATES] + [(m, MECH_RATE) for m in ['MAR', 'MNAR-normal', 'MNAR-abnormal']]
masks = {f'{m}@{r}': make_mask(Xte, m, r, rng, side, anchor) for m, r in conds}
card = cards.fit_fasterrisk(Xtr, ytr, types, k=8)
enc = exam.Encoder().fit(Xtr, types)
cm = exam.CellModel(card, enc, seed=seed).fit(Xtr)
tau = float(ytr.mean())
Xm = bl.mask_frame(Xte, masks['MCAR@0.4'])
C = card.cells(Xm); Cf = card.cells(Xte)
Q = cm.predict(Xm)
sd = exam.ScoreDist(card, C, Q)
er = sd.expected_risk()
lo, hi, slo, shi = sd.hard_interval()
d, pflip = sd.decision_stats(tau, er)
s_full = card.score(Xte); R_full = card.risk(s_full)


def voi_values(r):
    cand = list(np.flatnonzero(C[r] < 0))
    out = {}
    D = exam.point_dists(card, [q[r:r + 1] for q in Q])
    for j in cand:
        others = [k for k in cand if k != j]
        acc = np.ones((1, 1))
        for k in others:
            acc = exam.batch_convolve(acc, D[k])
        base = sd.s_obs[r] + card.pmin[others].sum() if others else sd.s_obs[r]
        val = 0.0
        v = card.vars[j]
        for c in range(v.n_cells):
            w = Q[j][r, c]
            s = base + v.points[c] + np.arange(acc.shape[1])
            Rr = card.risk(s)
            e = acc[0] @ Rr; h = acc[0][Rr >= tau].sum()
            val += w * ((1 - h) if e >= tau else h)
        out[card.vars[j].col] = float(val)
    return out


aff = np.flatnonzero((C < 0).any(1))
nmiss = (C < 0).sum(1)
cert = (lo >= tau) | (hi < tau)
# three records: a certified one, and two open ones with two and three blank card items
cands_cert = [r for r in aff if cert[r] and nmiss[r] == 2 and er[r] < tau]
cands_open2 = [r for r in aff if (not cert[r]) and nmiss[r] == 2 and 0.2 < pflip[r] < 0.5]
cands_open3 = [r for r in aff if (not cert[r]) and nmiss[r] == 3 and 0.1 < pflip[r] < 0.5]
pick = [cands_cert[0], cands_open2[0], cands_open3[0]]
recs = []
for r in pick:
    items = []
    for j, v in enumerate(card.vars):
        it = dict(col=v.col, labels=v.labels, points=v.points.tolist(), observed=bool(C[r, j] >= 0),
                  cell=int(C[r, j]) if C[r, j] >= 0 else None, true_cell=int(Cf[r, j]),
                  q=Q[j][r].tolist() if C[r, j] < 0 else None)
        items.append(it)
    recs.append(dict(row=int(r), y=int(yte[r]), items=items, s_obs=float(sd.s_obs[r]), support=sd.support(r).tolist(),
                     p=sd.p[r].tolist(), er=float(er[r]), lo=float(lo[r]), hi=float(hi[r]), s_lo=float(slo[r]), s_hi=float(shi[r]),
                     pflip=float(pflip[r]), certified=bool(cert[r]), s_full=float(s_full[r]), r_full=float(R_full[r]),
                     voi=voi_values(r), plug=float(card.risk(sd.expected_score()[r]))))
out = dict(dataset=name, seed=seed, tau=tau, a=card.a, b=card.b,
           card=[dict(col=v.col, labels=v.labels, points=v.points.tolist()) for v in card.vars],
           score_range=[float(card.pmin.sum()), float(card.pmax.sum())], records=recs)
res_dir = os.path.join(os.path.dirname(__file__), '..', 'results')
os.makedirs(res_dir, exist_ok=True)
json.dump(out, open(os.path.join(res_dir, 'case_study.json'), 'w'), indent=1)
for rr in recs:
    print(rr['row'], 'blank', [i['col'] for i in rr['items'] if not i['observed']], 'er', round(rr['er'], 3), 'int', round(rr['lo'], 3), round(rr['hi'], 3),
          'pflip', round(rr['pflip'], 3), 'cert', rr['certified'], 'r_full', round(rr['r_full'], 3), 'voi', rr['voi'])
print('tau', tau, 'card', [(v['col'], v['labels'], v['points']) for v in out['card']])
