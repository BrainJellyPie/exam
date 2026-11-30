"""Sequential version of the cell model on the real datasets (first three splits): test records with at least two missing
items under MCAR and grouped missingness at 40%. Writes results_rev/seqreal/<dataset>_s<seed>.json and
results_rev/seqreal_rec/<dataset>_s<seed>.npz."""
import os, sys, json, time, argparse, warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(__file__))
import data, cards, exam, baselines as bl
import revlib as rv
from run_bench import RATES, MECH_RATE, risk_direction, make_mask

ROOT = os.path.join(os.path.dirname(__file__), '..', 'results_rev')


def masks_like_main(Xte, Xtr, ytr, types, seed, side):
    rng = np.random.default_rng(10_000 + seed)
    nums = [c for c in Xte.columns if types[c] == 'num']
    anchor = max(nums, key=lambda c: abs(pd.Series(Xtr[c].values).rank().corr(pd.Series(ytr.astype(float))))) if nums else Xte.columns[0]
    conds = [('MCAR', r) for r in RATES] + [(m, MECH_RATE) for m in ['MAR', 'MNAR-normal', 'MNAR-abnormal']]
    masks = {f'{m}@{r}': make_mask(Xte, m, r, rng, side, anchor) for m, r in conds}
    rng2 = np.random.default_rng(20_000 + seed)
    masks['MNAR-mixed@0.4'], _ = rv.mixed_mask(Xte, MECH_RATE, rng2, side)
    groups = rv.variable_clusters(Xtr, types)
    masks['Panel@0.4'] = rv.panel_mask(Xte, MECH_RATE, rng2, groups)
    return masks


def run_job(name, seed):
    t_job = time.time()
    X, y, types, dom = data.load(name)
    tr, te = train_test_split(np.arange(len(y)), test_size=0.25, stratify=y, random_state=seed)
    Xtr, Xte = X.iloc[tr].reset_index(drop=True), X.iloc[te].reset_index(drop=True)
    ytr, yte = y[tr], y[te]
    side = risk_direction(Xtr, ytr, types)
    masks = masks_like_main(Xte, Xtr, ytr, types, seed, side)
    enc = exam.Encoder().fit(Xtr, types)
    learners = {'FasterRisk': cards.fit_fasterrisk(Xtr, ytr, types, k=8), 'AutoScore': cards.fit_autoscore(Xtr, ytr, types, m=6, seed=seed)}
    res = dict(dataset=name, seed=seed, out={})
    REC = {}
    for lname, card in learners.items():
        tau = float(ytr.mean())
        cm = exam.CellModel(card, enc, seed=seed).fit(Xtr)
        reps = rv.representative_values(card, Xtr)
        rho, _ = rv.residual_corr(card, cm, Xtr, np.random.default_rng(30_000 + seed))
        s_full = card.score(Xte); R_full = card.risk(s_full)
        o = {}
        for k in ['MCAR@0.4', 'Panel@0.4']:
            Xm = bl.mask_frame(Xte, masks[k])
            C = card.cells(Xm)
            two = np.flatnonzero((C < 0).sum(1) >= 2)
            Xs = Xm.iloc[two].reset_index(drop=True)
            Cs = C[two]; Q = cm.predict(Xs)
            sd = exam.ScoreDist(card, Cs, Q)
            er = sd.expected_risk()
            rng = np.random.default_rng(40_000 + seed)
            u = sd.pit(s_full[two], rng)
            _, pf = sd.decision_stats(tau, er)
            vr = rv.variance_ratio(card, Cs, Q, rho)
            t0 = time.perf_counter()
            seq = rv.sequential_dist(card, cm, Xs, reps)
            t_seq = time.perf_counter() - t0
            handled = np.array([s is not None for s in seq])
            er2, u2, pf2 = er.copy(), u.copy(), pf.copy()
            rng2 = np.random.default_rng(40_000 + seed)
            for r, s in enumerate(seq):
                if s is not None:
                    er2[r], u2[r], pf2[r] = rv.dist_outputs(card, s[0], s[1], s_full[two][r], tau, rng2)
            dref = R_full[two] >= tau
            for nm, e_, u_, p_ in [('EXAM', er, u, pf), ('EXAM-seq', er2, u2, pf2)]:
                REC[f'{lname}|{k}|{nm}|er'] = e_; REC[f'{lname}|{k}|{nm}|pit'] = u_; REC[f'{lname}|{k}|{nm}|pflip'] = p_
                REC[f'{lname}|{k}|{nm}|flip'] = (e_ >= tau) != dref
            REC[f'{lname}|{k}|y'] = yte[two]; REC[f'{lname}|{k}|vr'] = vr; REC[f'{lname}|{k}|handled'] = handled
            o[k] = dict(n=int(len(two)), handled=int(handled.sum()), t_seq_ms=1000.0 * t_seq / max(1, handled.sum()))
        res['out'][lname] = o
    res['time'] = time.time() - t_job
    for sub in ['seqreal', 'seqreal_rec']:
        os.makedirs(os.path.join(ROOT, sub), exist_ok=True)
    np.savez_compressed(os.path.join(ROOT, 'seqreal_rec', f'{name}_s{seed}.npz'),
                        **{kk: (np.asarray(v).astype(np.float32) if np.asarray(v).dtype.kind == 'f' else np.asarray(v)) for kk, v in REC.items()})
    json.dump(res, open(os.path.join(ROOT, 'seqreal', f'{name}_s{seed}.json'), 'w'))
    return res['time']


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', default=','.join(data.LOADERS))
    ap.add_argument('--seeds', default='0-2')
    a = ap.parse_args()
    lo, hi = map(int, a.seeds.split('-'))
    for s in range(lo, hi + 1):
        for n in a.datasets.split(','):
            if os.path.exists(os.path.join(ROOT, 'seqreal', f'{n}_s{s}.json')):
                continue
            print(n, s, f'{run_job(n, s):.0f}s', flush=True)
