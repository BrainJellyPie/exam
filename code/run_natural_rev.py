"""Naturally incomplete data in the original form of seven datasets. Scorecards are developed on the complete development
records, and every method is evaluated on all test records with their natural missing values. Writes
results_rev/natural/<dataset>_s<seed>.json and results_rev/natural_rec/<dataset>_s<seed>.npz."""
import os, sys, json, time, argparse, warnings
import numpy as np
from sklearn.model_selection import train_test_split

warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(__file__))
import data, cards, exam, baselines as bl
import revlib as rv
from run_bench import metrics

ROOT = os.path.join(os.path.dirname(__file__), '..', 'results_rev')
DATASETS = ['pima', 'heart', 'thyroid', 'flchain', 'credit', 'hmeq', 'stroke']


def run_job(name, seed, outdir, recdir):
    t_job = time.time()
    X, y, types, dom = data.load(name, complete_case=False)
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=0.25, stratify=y, random_state=seed)
    Xtr, Xte = X.iloc[tr].reset_index(drop=True), X.iloc[te].reset_index(drop=True)
    ytr, yte = y[tr], y[te]
    imp = bl.Imputers(Xtr, types, seed=seed, mi_draws=10)
    ok = Xtr.notna().all(axis=1).values
    Xdev, ydev = Xtr[ok].reset_index(drop=True), ytr[ok]
    gb = bl.GBDTRef(Xtr, ytr, types, seed=seed)
    enc = exam.Encoder().fit(Xtr, types)
    imputed = {w: imp.impute(Xte, w) for w in ['mean', 'knn', 'mice', 'missforest']}
    draws = imp.draws(Xte)
    res = dict(dataset=name, seed=seed, n_test=int(len(te)), prev=float(ytr.mean()), metrics={}, cards={},
               frac_incomplete_rows=float(Xte.isna().any(axis=1).mean()))
    learners = {'FasterRisk': cards.fit_fasterrisk(Xdev, ydev, types, k=8),
                'AutoScore': cards.fit_autoscore(Xdev, ydev, types, m=6, seed=seed)}
    REC = {'y': yte, 'half': np.random.default_rng(777 + seed).uniform(size=len(yte)) < 0.5}
    for lname, card in learners.items():
        tau = float(ydev.mean())
        res['cards'][lname] = dict(vars=[dict(col=v.col, points=v.points.tolist()) for v in card.vars], tau=tau)
        cm = exam.CellModel(card, enc, seed=seed).fit(Xtr)
        prior = bl.cell_prior(card, Xtr)
        pat = bl.PatternLR(card, Xdev, ydev)
        C = card.cells(Xte); aff = (C < 0).any(1)
        P = {'Zero': card.risk(bl.score_zero(card, C)),
             'Mode': card.risk(bl.score_mode(card, C, prior)),
             'Marginal': card.risk(bl.score_marginal(card, C, prior))}
        for w, nm in [('mean', 'MeanImp'), ('knn', 'kNN'), ('mice', 'MICE'), ('missforest', 'MissForest')]:
            P[nm] = card.risk(card.score(imputed[w]))
        P['MICE-MI'] = np.mean([card.risk(card.score(Xd)) for Xd in draws], 0)
        Q = cm.predict(Xte)
        sd = exam.ScoreDist(card, C, Q)
        P['EXAM'] = sd.expected_risk()
        P['EXAM-plug'] = sd.plug_risk()
        P['PatternLR'] = pat.predict(C)
        P['GBDT'] = gb.predict(Xte)
        ref = P['MICE']
        res['metrics'][lname] = {m: metrics(yte, p, ref, tau, aff) for m, p in P.items()}
        res['metrics'][lname]['_affected'] = float(aff.mean())
        lo, hi, _, _ = sd.hard_interval()
        res['metrics'][lname]['_certified'] = float(np.mean(((lo >= tau) | (hi < tau))[aff])) if aff.any() else None
        for m, p in P.items():
            REC[f'{lname}|{m}'] = p
        REC[f'{lname}|aff'] = aff
        REC[f'{lname}|lo'] = lo
        REC[f'{lname}|hi'] = hi
        REC[f'{lname}|tilt'] = rv.tilt_path(card, C, Q)
        REC[f'{lname}|tau'] = np.array([tau])
    res['time'] = time.time() - t_job
    os.makedirs(outdir, exist_ok=True); os.makedirs(recdir, exist_ok=True)
    np.savez_compressed(os.path.join(recdir, f'{name}_s{seed}.npz'),
                        **{k: (np.asarray(v).astype(np.float32) if np.asarray(v).dtype.kind == 'f' else np.asarray(v))
                           for k, v in REC.items()})
    with open(os.path.join(outdir, f'{name}_s{seed}.json'), 'w') as f:
        json.dump(res, f)
    return res['time']


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', default=','.join(DATASETS))
    ap.add_argument('--seeds', default='0-19')
    a = ap.parse_args()
    out, recd = os.path.join(ROOT, 'natural'), os.path.join(ROOT, 'natural_rec')
    lo, hi = map(int, a.seeds.split('-'))
    for s in range(lo, hi + 1):
        for n in a.datasets.split(','):
            if os.path.exists(os.path.join(out, f'{n}_s{s}.json')):
                continue
            print(n, s, f'{run_job(n, s, out, recd):.0f}s', flush=True)
