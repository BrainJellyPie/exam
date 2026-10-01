"""Aggregate the per-split JSON files into summary files (means, standard deviations, 95% t-intervals,
ranks, paired tests). The tables and figures of the paper are computed from these summary files."""
import os, sys, json, glob
import numpy as np
from scipy import stats

ROOT = os.path.join(os.path.dirname(__file__), '..', 'results')
DATASETS = ['stroke', 'heart', 'diabetes', 'biopsy', 'pima', 'thyroid', 'rotterdam', 'flchain',
            'credit', 'german', 'lending', 'cardapp', 'hmda', 'hmeq']
METHODS = ['Complete', 'Zero', 'Mode', 'Marginal', 'MeanImp', 'kNN', 'MICE', 'MissForest', 'MICE-MI',
           'EXAM', 'EXAM-plug', 'EXAM-noaux', 'PatternLR', 'GBDT']
CARD_METHODS = ['Zero', 'Mode', 'Marginal', 'MeanImp', 'kNN', 'MICE', 'MissForest', 'MICE-MI', 'EXAM']
LEARNERS = ['FasterRisk', 'AutoScore']
METRICS = ['auc', 'brier', 'logloss', 'ece', 'citl', 'mae', 'flip', 'sens', 'spec', 'nb',
           'auc_aff', 'brier_aff', 'mae_aff', 'flip_aff']


def ci(v):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
    if len(v) == 0:
        return None
    m = float(v.mean()); s = float(v.std(ddof=1)) if len(v) > 1 else 0.0
    h = float(stats.t.ppf(0.975, len(v) - 1) * s / np.sqrt(len(v))) if len(v) > 1 else 0.0
    return dict(mean=m, std=s, lo=m - h, hi=m + h, n=int(len(v)))


def load_raw(sub='raw'):
    runs = {}
    for f in sorted(glob.glob(os.path.join(ROOT, sub, '*.json'))):
        r = json.load(open(f))
        runs.setdefault(r['dataset'], {})[r['seed']] = r
    return runs


def friedman_ranks(table, higher_better):
    """table: blocks x methods. Returns average ranks (1 = best), Friedman p, Nemenyi critical difference."""
    T = np.asarray(table, float)
    R = np.vstack([stats.rankdata(-row if higher_better else row) for row in T])
    k, n = T.shape[1], T.shape[0]
    chi = stats.friedmanchisquare(*[T[:, j] for j in range(k)]) if k > 2 else None
    q = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}[k]
    cd = q * np.sqrt(k * (k + 1) / (6.0 * n))
    return R.mean(0).tolist(), (float(chi.pvalue) if chi else None), float(cd)


def holm(pvals):
    p = np.asarray(pvals, float); o = np.argsort(p); m = len(p)
    adj = np.empty(m); run = 0.0
    for i, k in enumerate(o):
        run = max(run, (m - i) * p[k]); adj[k] = min(1.0, run)
    return adj.tolist()


def main():
    runs = load_raw()
    ds = [d for d in DATASETS if d in runs]
    S = dict(datasets=ds, n_seeds={d: len(runs[d]) for d in ds}, metrics={}, dist={}, voi={}, mi_conv={},
             cell_ll={}, time={}, cards={}, rel={}, meta={})
    for d in ds:
        rr = list(runs[d].values())
        S['meta'][d] = dict(n_train=rr[0]['n_train'], n_test=rr[0]['n_test'], prev=float(np.mean([r['prev'] for r in rr])),
                            domain=rr[0]['domain'], n_vars=rr[0]['n_vars'])
        S['cards'][d] = {l: dict(n_vars=ci([len(r['cards'][l]['vars']) for r in rr]),
                                 n_cells=ci([sum(len(v['points']) for v in r['cards'][l]['vars']) for r in rr]),
                                 example=runs[d][min(runs[d])]['cards'][l]) for l in LEARNERS}
        for l in LEARNERS:
            conds = list(rr[0]['metrics'][l].keys())
            for c in conds:
                for m in METHODS:
                    for met in METRICS:
                        v = [r['metrics'][l][c][m].get(met) for r in rr]
                        S['metrics'].setdefault(d, {}).setdefault(l, {}).setdefault(c, {}).setdefault(m, {})[met] = ci(v)
                S['metrics'][d][l][c]['_affected'] = ci([r['metrics'][l][c]['_affected'] for r in rr])
                dd = [r['dist'][l][c] for r in rr]
                agg = dict(pit_hist=np.sum([x['pit_hist'] for x in dd], 0).tolist(),
                           pit_cov={k: ci([x['pit_cov'][k] for x in dd]) for k in dd[0]['pit_cov']},
                           central_cov={k: ci([x['central_cov'][k] for x in dd]) for k in dd[0]['central_cov']},
                           certified=ci([x['certified'] for x in dd]),
                           flip_unc=ci([x['flip_rate_uncertified'] for x in dd]),
                           flip_cert=ci([x['flip_rate_certified'] for x in dd]),
                           hard_width=ci([x['hard_width'] for x in dd]), width90=ci([x['width90'] for x in dd]),
                           pflip_bins={k: np.sum([x['pflip_bins'][k] for x in dd], 0).tolist() for k in ['sp', 'sf', 'n']},
                           n_aff=int(np.sum([x['n_aff'] for x in dd])))
                S['dist'].setdefault(d, {}).setdefault(l, {})[c] = agg
            for c in rr[0]['rel'][l]:
                S['rel'].setdefault(d, {}).setdefault(l, {})[c] = {
                    m: {k: np.sum([r['rel'][l][c][m][k] for r in rr], 0).tolist() for k in ['sp', 'sy', 'n']}
                    for m in rr[0]['rel'][l][c]}
            pol = [p for p in rr[0]['voi'][l] if p != 'n_rows']
            S['voi'].setdefault(d, {})[l] = {p: dict(agree=[ci([r['voi'][l][p]['agree'][t] for r in rr]) for t in range(5)],
                                                     cert=[ci([r['voi'][l][p]['cert'][t] for r in rr]) for t in range(5)],
                                                     n_to_cert=ci([r['voi'][l][p]['n_to_cert'] for r in rr]),
                                                     agree_raw=[[r['voi'][l][p]['agree'][t] for t in range(5)] for r in rr])
                                             for p in pol}
        S['mi_conv'][d] = {k: {m: ci([r['mi_conv'][k][m] for r in rr]) for m in ['auc', 'brier']} for k in rr[0]['mi_conv']}
        S['cell_ll'][d] = {k: ci([r['cell_ll'][k] for r in rr]) for k in rr[0]['cell_ll']}
        S['time'][d] = {k: ci([r['time'][k] for r in rr]) for k in rr[0]['time']}
    # per-split values for paired comparisons
    S['paired'] = {}
    for l in LEARNERS:
        for c in rr[0]['metrics'][l]:
            for met in ['auc', 'brier', 'logloss', 'ece', 'mae', 'flip']:
                for d in ds:
                    for m in METHODS:
                        S['paired'].setdefault(l, {}).setdefault(c, {}).setdefault(met, {}).setdefault(d, {})[m] = \
                            [runs[d][s]['metrics'][l][c][m][met] for s in sorted(runs[d])]
    # ranks and tests over dataset-level means (blocks = datasets x learners)
    S['ranks'] = {}
    for c in rr[0]['metrics']['FasterRisk']:
        for met, hb in [('auc', True), ('brier', False), ('logloss', False), ('mae', False), ('flip', False)]:
            T = [[S['metrics'][d][l][c][m][met]['mean'] for m in CARD_METHODS] for d in ds for l in LEARNERS]
            avg, p, cd = friedman_ranks(T, hb)
            T = np.asarray(T)
            ex = CARD_METHODS.index('EXAM')
            tests = {}
            for j, m in enumerate(CARD_METHODS):
                if m == 'EXAM':
                    continue
                diff = T[:, ex] - T[:, j]
                w = stats.wilcoxon(T[:, ex], T[:, j]) if np.any(diff != 0) else None
                better = (diff > 0) if hb else (diff < 0)
                tests[m] = dict(p=float(w.pvalue) if w else 1.0, wins=int(better.sum()), losses=int((~better & (diff != 0)).sum()),
                                mean_diff=float(diff.mean()))
            adj = holm([tests[m]['p'] for m in tests])
            for m, a in zip(tests, adj):
                tests[m]['p_holm'] = a
            S['ranks'].setdefault(c, {})[met] = dict(methods=CARD_METHODS, avg_rank=avg, friedman_p=p, cd=cd,
                                                     n_blocks=len(T), tests=tests)
    # per-row exports of the first split
    S['rows'] = {d: runs[d][0].get('rows') for d in ds if 0 in runs[d]}
    out = os.path.join(ROOT, 'summary.json')
    json.dump(S, open(out, 'w'))
    print('wrote', out, {d: len(runs[d]) for d in ds})


def natural(sub='natural', outname='natural_summary.json'):
    fs_ = sorted(glob.glob(os.path.join(ROOT, sub, '*.json')))
    if not fs_:
        return
    runs = {}
    for f in fs_:
        r = json.load(open(f)); runs.setdefault(r['dataset'], {})[r['seed']] = r
    M = ['Zero', 'Mode', 'Marginal', 'MeanImp', 'kNN', 'MICE', 'MissForest', 'MICE-MI', 'EXAM', 'EXAM-plug', 'PatternLR', 'GBDT']
    out = dict(datasets=list(runs), n_seeds={d: len(v) for d, v in runs.items()}, metrics={}, meta={})
    for d, rr in runs.items():
        rr = list(rr.values())
        out['meta'][d] = dict(frac_incomplete_rows=float(np.mean([r['frac_incomplete_rows'] for r in rr])), n_test=rr[0]['n_test'])
        for l in LEARNERS:
            for m in M:
                for met in ['auc', 'brier', 'logloss', 'ece', 'nb', 'auc_aff', 'brier_aff']:
                    out['metrics'].setdefault(d, {}).setdefault(l, {}).setdefault(m, {})[met] = ci([r['metrics'][l][m].get(met) for r in rr])
                out['metrics'][d][l][m]['paired_brier_aff'] = [r['metrics'][l][m].get('brier_aff') for r in sorted(rr, key=lambda z: z['seed'])]
                out['metrics'][d][l][m]['paired_auc_aff'] = [r['metrics'][l][m].get('auc_aff') for r in sorted(rr, key=lambda z: z['seed'])]
            out['metrics'][d][l]['_affected'] = ci([r['metrics'][l]['_affected'] for r in rr])
            out['metrics'][d][l]['_certified'] = ci([r['metrics'][l]['_certified'] for r in rr])
    json.dump(out, open(os.path.join(ROOT, outname), 'w'))
    print(sub, out['n_seeds'])


def tilt():
    fs_ = sorted(glob.glob(os.path.join(ROOT, 'tilt', '*.json')))
    if not fs_:
        return
    runs = {}
    for f in fs_:
        r = json.load(open(f)); runs.setdefault(r['dataset'], {})[r['seed']] = r
    out = dict(datasets=list(runs), n_seeds={d: len(v) for d, v in runs.items()}, deltas=next(iter(next(iter(runs.values())).values()))['deltas'],
               curves={}, crossfit={})
    for d, rr in runs.items():
        rr = list(rr.values())
        for c in rr[0]['curves']:
            for met in ['brier', 'auc', 'mae', 'flip']:
                out['curves'].setdefault(d, {}).setdefault(c, {})[met] = np.mean([r['curves'][c][met] for r in rr], 0).tolist()
            out['crossfit'].setdefault(d, {})[c] = dict(brier=ci([r['curves'][c]['crossfit']['brier'] for r in rr]),
                                                       auc=ci([r['curves'][c]['crossfit']['auc'] for r in rr]),
                                                       deltas=[x for r in rr for x in r['curves'][c]['crossfit']['deltas']])
    json.dump(out, open(os.path.join(ROOT, 'tilt_summary.json'), 'w'))
    print('tilt', out['n_seeds'])


def natural_tilt():
    fs_ = sorted(glob.glob(os.path.join(ROOT, 'natural_tilt', '*.json')))
    if not fs_:
        return
    runs = {}
    for f in fs_:
        r = json.load(open(f)); runs.setdefault(r['dataset'], {})[r['seed']] = r
    out = dict(datasets=list(runs), n_seeds={d: len(v) for d, v in runs.items()}, res={})
    for d, rr in runs.items():
        rr = list(rr.values())
        for l in LEARNERS:
            out['res'].setdefault(d, {})[l] = dict(
                brier_aff=ci([r['out'][l].get('brier_aff') for r in rr]), brier_aff0=ci([r['out'][l].get('brier_aff0') for r in rr]),
                auc_aff=ci([r['out'][l].get('auc_aff') for r in rr]), deltas=[x for r in rr for x in r['out'][l]['deltas']])
    json.dump(out, open(os.path.join(ROOT, 'natural_tilt_summary.json'), 'w'))
    print('natural_tilt', out['n_seeds'])


if __name__ == '__main__':
    main()
    natural()
    natural_tilt()
    tilt()
