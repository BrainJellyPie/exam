"""Summaries of all revision results. Writes results_rev/rev_summary.json (statistics, label adjustments, natural data,
dependence, measurement selection, thresholds, timing, supporting studies) and results_rev/paper_numbers.json (values drawn
in the figures)."""
import os, sys, json, glob, time
import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(__file__))
from revcommon import *  # noqa

T0 = time.time()
MULTS = ['0.5', '0.75', '1.0', '1.5', '2.0']
BUDGETS = [25, 50, 100, 200, 400]
VR_BINS = [0, 1.05, 1.15, 1.3, np.inf]
POLS = ['Random', 'MaxRange', 'MaxVariance', 'EXAM-VOI', 'EXAM-VOI-upd']
ALLM = CARD_METHODS + ['EXAM-plug', 'EXAM-noaux', 'PatternLR', 'GBDT']


def log(*a):
    print(f'[{time.time() - T0:6.0f}s]', *a, flush=True)


# ================================================================================================ raw benchmark files
runs = load_runs('raw', need=NSEEDS)
DS = datasets_of(runs)
seeds = {d: sorted(runs[d]) for d in DS}
log('datasets', len(DS), {d: len(seeds[d]) for d in DS})
CONDS = list(runs[DS[0]][seeds[DS[0]][0]]['metrics']['FasterRisk'].keys())


def smean(d, l, c, m, met):
    v = [runs[d][s]['metrics'][l][c][m].get(met) for s in seeds[d] if m in runs[d][s]['metrics'][l][c]]
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else np.nan


SM = {d: {l: {c: {m: {met: smean(d, l, c, m, met) for met in ['auc', 'brier', 'logloss', 'ece', 'citl', 'mae', 'flip', 'sens', 'spec', 'nb',
                                                             'brier_aff', 'auc_aff', 'flip_aff', 'mae_aff']}
                      for m in ALLM + ['Complete'] if m in runs[d][seeds[d][0]]['metrics'][l][c]}
                  for c in CONDS} for l in LEARNERS} for d in DS}


def dval(d, c, m, met):
    return float(np.mean([SM[d][l][c][m][met] for l in LEARNERS]))


def excess(d, l, c, m):
    return 100 * (SM[d][l][c][m]['brier'] - SM[d][l][c]['Complete']['brier']) / SM[d][l][c]['Complete']['brier']


def nbret(d, l, c, m):
    return 100 * SM[d][l][c][m]['nb'] / SM[d][l][c]['Complete']['nb']


S = dict(datasets=DS, n_seeds={d: len(seeds[d]) for d in DS})
N = dict(datasets=DS)

# ------------------------------------------------------------------ excess Brier and NB retention
EXC = {}
for c in CONDS:
    EXC[c] = {}
    for m in [x for x in ALLM if x in SM[DS[0]]['FasterRisk'][c]]:
        e = [np.mean([excess(d, l, c, m) for l in LEARNERS]) for d in DS]
        nb = [np.mean([nbret(d, l, c, m) for l in LEARNERS]) for d in DS]
        EXC[c][m] = dict(excess=ci(e), nb=ci(nb), excess_by_ds=dict(zip(DS, e)))
S['excess'] = EXC
N['overview'] = {m: {c: {'excess': EXC[c][m]['excess'], 'nb': EXC[c][m]['nb']} for c in RATES} for m in CARD_METHODS + ['PatternLR', 'GBDT']}
S['citl'] = {c: {m: ci([100 * dval(d, c, m, 'citl') for d in DS]) for m in CARD_METHODS + ['Complete']} for c in RATES}
S['ece'] = {c: {m: ci([dval(d, c, m, 'ece') for d in DS]) for m in CARD_METHODS + ['Complete']} for c in RATES}
S['ece_complete_by_ds'] = {d: dval(d, 'MCAR@0.4', 'Complete', 'ece') for d in DS}
S['sens'] = {m: ci([100 * dval(d, 'MCAR@0.4', m, 'sens') for d in DS]) for m in CARD_METHODS + ['Complete']}
S['spec'] = {m: ci([100 * dval(d, 'MCAR@0.4', m, 'spec') for d in DS]) for m in CARD_METHODS + ['Complete']}
S['brier_table'] = {d: {l: {m: 100 * SM[d][l]['MCAR@0.4'][m]['brier'] for m in ['Complete'] + CARD_METHODS + ['PatternLR', 'GBDT']}
                        for l in LEARNERS} for d in DS}
S['affected'] = {c: ci([100 * np.mean([np.mean([runs[d][s]['metrics'][l][c]['_affected'] for s in seeds[d]]) for l in LEARNERS])
                        for d in DS]) for c in CONDS}

# ------------------------------------------------------------------ ranks and tests with the datasets as units
S['statistics'] = {}
for c in CONDS:
    S['statistics'][c] = {}
    for met, hb in [('auc', True), ('brier', False), ('logloss', False)]:
        o = {'datasets14': rank_tests([[dval(d, c, m, met) for m in CARD_METHODS] for d in DS], CARD_METHODS, hb)}
        for l in LEARNERS:
            o[f'datasets14_{l}'] = rank_tests([[SM[d][l][c][m][met] for m in CARD_METHODS] for d in DS], CARD_METHODS, hb)
        if c == 'MCAR@0.4':
            tab, tabl = {}, {}
            for d in DS:
                ntr, nte = runs[d][seeds[d][0]]['n_train'], runs[d][seeds[d][0]]['n_test']
                per = {m: np.array([np.mean([runs[d][s]['metrics'][l][c][m][met] for l in LEARNERS]) for s in seeds[d]]) for m in CARD_METHODS}
                for m in BASE:
                    diff = (per['EXAM'] - per[m]) if hb else (per[m] - per['EXAM'])  # positive when EXAM is better
                    r = corrected_t(diff, ntr, nte); r['better'] = bool(diff.mean() > 0); r['mean'] = float(diff.mean())
                    tab[f'{d}|{m}'] = r
                    for l in LEARNERS:
                        pl = {mm: np.array([runs[d][s]['metrics'][l][c][mm][met] for s in seeds[d]]) for mm in ['EXAM', m]}
                        dl = (pl['EXAM'] - pl[m]) if hb else (pl[m] - pl['EXAM'])
                        rl = corrected_t(dl, ntr, nte); rl['better'] = bool(dl.mean() > 0); tabl[f'{d}|{l}|{m}'] = rl
            o['corrected_t'] = dict(table=tab, n_sig=int(sum(v['p'] < 0.05 and v['better'] for v in tab.values())),
                                    n_sig_worse=int(sum(v['p'] < 0.05 and not v['better'] for v in tab.values())), n=len(tab))
            o['corrected_t_learner'] = dict(table=tabl, n_sig=int(sum(v['p'] < 0.05 and v['better'] for v in tabl.values())), n=len(tabl))
        S['statistics'][c][met] = o
log('statistics')

# relative Brier reduction by EXAM per dataset and learner (MCAR 40%)
N['heat'] = {l: {d: {m: 100 * (SM[d][l]['MCAR@0.4'][m]['brier'] - SM[d][l]['MCAR@0.4']['EXAM']['brier']) / SM[d][l]['MCAR@0.4'][m]['brier']
                     for m in BASE} for d in DS} for l in LEARNERS}

# ------------------------------------------------------------------ score distribution and decision outputs
dist = {}
for c in CONDS:
    o = dict(cert_l={}, flip_l={})
    for l in LEARNERS:
        o['cert_l'][l] = ci([np.mean([runs[d][s]['dist'][l][c]['certified'] for s in seeds[d]]) for d in DS])
        o['flip_l'][l] = ci([np.mean([x for x in [runs[d][s]['dist'][l][c]['flip_rate_uncertified'] for s in seeds[d]] if x is not None])
                             for d in DS])
    o['cert'] = ci([np.mean([o_ for o_ in [np.mean([runs[d][s]['dist'][l][c]['certified'] for s in seeds[d]]) for l in LEARNERS]]) for d in DS])
    hist = {l: np.sum([runs[d][s]['dist'][l][c]['pit_hist'] for d in DS for s in seeds[d]], 0) for l in LEARNERS}
    o['pit_density'] = {l: (10 * hist[l] / hist[l].sum()).tolist() for l in LEARNERS}
    tot = hist['FasterRisk'] + hist['AutoScore']
    o['pit_density_pooled'] = (10 * tot / tot.sum()).tolist()
    nn = {d: {l: [runs[d][s]['dist'][l][c]['n_aff'] for s in seeds[d]] for l in LEARNERS} for d in DS}
    o['pit_cov'] = {}
    for lev in runs[DS[0]][seeds[DS[0]][0]]['dist']['FasterRisk'][c]['pit_cov']:
        num = sum(runs[d][s]['dist'][l][c]['pit_cov'][lev] * runs[d][s]['dist'][l][c]['n_aff'] for d in DS for s in seeds[d] for l in LEARNERS)
        den = sum(runs[d][s]['dist'][l][c]['n_aff'] for d in DS for s in seeds[d] for l in LEARNERS)
        o['pit_cov'][lev] = num / den
    o['central_cov'] = {}
    for lev in runs[DS[0]][seeds[DS[0]][0]]['dist']['FasterRisk'][c]['central_cov']:
        num = sum(runs[d][s]['dist'][l][c]['central_cov'][lev] * runs[d][s]['dist'][l][c]['n_aff'] for d in DS for s in seeds[d] for l in LEARNERS)
        den = sum(runs[d][s]['dist'][l][c]['n_aff'] for d in DS for s in seeds[d] for l in LEARNERS)
        o['central_cov'][lev] = num / den
    pb = {k: np.sum([runs[d][s]['dist'][l][c]['pflip_bins'][k] for d in DS for s in seeds[d] for l in LEARNERS], 0) for k in ['sp', 'sf', 'n']}
    o['pflip_bins'] = {k: v.tolist() for k, v in pb.items()}
    o['flip_ece_pooled'] = float(np.abs(pb['sp'] - pb['sf']).sum() / pb['n'].sum())
    dist[c] = o
S['dist'] = dist
N['dist'] = {c: dict(cert_l=dist[c]['cert_l'], flip_l=dist[c]['flip_l']) for c in RATES}
N['pit_density'] = dist['MCAR@0.4']['pit_density']
N['pflip_bins'] = dist['MCAR@0.4']['pflip_bins']

# ------------------------------------------------------------------ measurement selection (MCAR 40%)
V = {}
for p in POLS:
    per = {d: {l: np.mean([[1 - a for a in runs[d][s]['voi'][l][p]['agree']] for s in seeds[d]], 0) for l in LEARNERS} for d in DS}
    V[p] = dict(disagree=np.mean([per[d][l] for d in DS for l in LEARNERS], 0).tolist(),
                cert=np.mean([np.mean([runs[d][s]['voi'][l][p]['cert'] for s in seeds[d]], 0) for d in DS for l in LEARNERS], 0).tolist(),
                after1_by_ds={d: float(np.mean([per[d][l][1] for l in LEARNERS])) for d in DS},
                after1_by_combo={f'{d}|{l}': float(per[d][l][1]) for d in DS for l in LEARNERS})
tsel = {p: float(np.sum([runs[d][s]['voi'][l][p]['t_select'] for d in DS for s in seeds[d] for l in LEARNERS])) for p in POLS}
nsel = {p: float(np.sum([runs[d][s]['voi'][l][p]['n_select'] for d in DS for s in seeds[d] for l in LEARNERS])) for p in POLS}
V['same_first_choice'] = float(np.mean([np.mean([runs[d][s]['voi'][l]['same_first_choice'] for s in seeds[d]
                                                  if runs[d][s]['voi'][l]['same_first_choice'] is not None]) for d in DS for l in LEARNERS]))
V['time_per_selection_ms'] = {p: 1000 * tsel[p] / max(1, nsel[p]) for p in POLS}
V['time_ratio_upd'] = V['time_per_selection_ms']['EXAM-VOI-upd'] / V['time_per_selection_ms']['EXAM-VOI']
V['below_range_ds'] = int(sum(V['EXAM-VOI']['after1_by_ds'][d] < V['MaxRange']['after1_by_ds'][d] for d in DS))
V['below_range_combos'] = int(sum(V['EXAM-VOI']['after1_by_combo'][k] < V['MaxRange']['after1_by_combo'][k] for k in V['EXAM-VOI']['after1_by_combo']))
S['voi'] = V
N['voi'] = dict(block_pairs=[[V['MaxRange']['after1_by_combo'][f'{d}|{l}'], V['EXAM-VOI']['after1_by_combo'][f'{d}|{l}']] for d in DS for l in LEARNERS],
                block_domain=[runs[d][seeds[d][0]]['domain'] for d in DS for l in LEARNERS])
log('voi')

# ------------------------------------------------------------------ timing
def tstat(vals_by_ds):
    meds = [float(np.median(v)) for v in vals_by_ds.values()]
    return dict(median=float(np.median(meds)), min=float(np.min(meds)), max=float(np.max(meds)))


TM = {'methods_ms_per_1000': {}}
for w, nm in [('mean', 'Mean/mode'), ('knn', 'kNN'), ('mice', 'MICE'), ('missforest', 'MissForest'), ('mi', 'MICE-MI')]:
    TM['methods_ms_per_1000'][nm] = tstat({d: [runs[d][s]['time']['methods_ms_per_1000'][w] for s in seeds[d]] for d in DS})
for l in LEARNERS:
    TM['methods_ms_per_1000'][f'EXAM ({l})'] = tstat({d: [runs[d][s]['timing'][l]['cell_model'] + runs[d][s]['timing'][l]['distribution_risk']
                                                         for s in seeds[d]] for d in DS})
    TM[l] = {k: tstat({d: [runs[d][s]['timing'][l][k] for s in seeds[d]] for d in DS})
             for k in ['cell_model', 'distribution_risk', 'certificate', 'flip', 'next_item_per_1000_uncertified']}
    TM[l]['fit_cell_s'] = tstat({d: [runs[d][s]['time'][f'fit_cell_{l}'] for s in seeds[d]] for d in DS})
S['timing'] = TM

# ------------------------------------------------------------------ multiple imputation and cell probabilities (FasterRisk)
mi = {}
for k in runs[DS[0]][seeds[DS[0]][0]]['mi_conv']:
    mi[k] = ci([np.mean([100 * (runs[d][s]['mi_conv'][k]['brier'] - runs[d][s]['metrics']['FasterRisk']['MCAR@0.4']['EXAM']['brier'])
                         / runs[d][s]['metrics']['FasterRisk']['MCAR@0.4']['EXAM']['brier'] for s in seeds[d]]) for d in DS])
N['mi_conv_ci'] = mi
N['cell_ll'] = {k: {d: float(np.mean([runs[d][s]['cell_ll'][k] for s in seeds[d]])) for d in DS} for k in ['cell', 'cell-noaux', 'mi']}
S['mi_conv'] = mi
S['cell_ll'] = N['cell_ll']
abl = {}
for m in ['EXAM-plug', 'EXAM-noaux', 'Marginal']:
    r = [SM[d][l]['MCAR@0.4'][m]['brier'] / SM[d][l]['MCAR@0.4']['EXAM']['brier'] for d in DS for l in LEARNERS]
    abl[m] = dict(ratios=r, gmean=float(100 * (np.exp(np.mean(np.log(r))) - 1)), worse=int(sum(x > 1 for x in r)), n=len(r))
N['ablation'] = abl
S['ablation'] = {m: {k: v for k, v in abl[m].items() if k != 'ratios'} for m in abl}

# ------------------------------------------------------------------ scorecards
neg = tot = 0; const = items = 0; n_items = {l: {} for l in LEARNERS}
for d in DS:
    for s in seeds[d]:
        for l in LEARNERS:
            vs = runs[d][s]['cards'][l]['vars']
            n_items[l].setdefault(d, []).append(len(vs))
            for v in vs:
                if l == 'FasterRisk':
                    neg += sum(p < 0 for p in v['points']); tot += len(v['points'])
                else:
                    items += 1; const += int(len(set(v['points'])) == 1)
S['cards'] = dict(neg_cell_share=100 * neg / tot, as_const_items=const, as_items=items,
                  n_items={l: {d: float(np.mean(v)) for d, v in n_items[l].items()} for l in LEARNERS},
                  meta={d: dict(n_train=runs[d][seeds[d][0]]['n_train'], n_test=runs[d][seeds[d][0]]['n_test'],
                                prev=float(np.mean([runs[d][s]['prev'] for s in seeds[d]])), domain=runs[d][seeds[d][0]]['domain'],
                                n_vars=runs[d][seeds[d][0]]['n_vars'], n_groups=runs[d][seeds[d][0]]['n_groups'],
                                n_multi_groups=runs[d][seeds[d][0]]['n_multi_groups']) for d in DS})

# ------------------------------------------------------------------ thresholds (one measurement at five thresholds)
TH = {}
for mult in MULTS:
    o = dict(disagree_before=float(np.mean([np.mean([1 - runs[d][s]['voi_tau'][l][mult]['before']['agree'] for s in seeds[d]]) for d in DS for l in LEARNERS])),
             cert=float(np.mean([np.mean([runs[d][s]['voi_tau'][l][mult]['before']['cert'] for s in seeds[d]]) for d in DS for l in LEARNERS])),
             disagree_after={p: float(np.mean([np.mean([1 - runs[d][s]['voi_tau'][l][mult][p]['agree'] for s in seeds[d]]) for d in DS for l in LEARNERS]))
                             for p in POLS[:4]})
    pb = {k: np.sum([runs[d][s]['voi_tau'][l][mult]['pflip_bins'][k] for d in DS for s in seeds[d] for l in LEARNERS], 0) for k in ['sp', 'sf', 'n']}
    o['flip_ece'] = float(np.abs(pb['sp'] - pb['sf']).sum() / max(1, pb['n'].sum()))
    o['pflip_bins'] = {k: v.tolist() for k, v in pb.items()}
    TH[mult] = o
S['thresholds'] = TH
log('raw summaries done')

# ================================================================================================ per-record files of the benchmark
LT_CONDS = REC_CONDS
acc = {c: {} for c in LT_CONDS}          # (d, l) -> lists of per-split Brier scores
tilt_br = {c: {} for c in LT_CONDS}      # (d, l) -> list of 13-vectors
deltas_fit = {c: {} for c in LT_CONDS}   # d -> fitted deltas
budget = {c: {} for c in ['MNAR-normal@0.4', 'MNAR-abnormal@0.4']}
nb_tau = {}                              # (d, l, mult) -> method -> list of NB
rmse = {m: {k: [0.0, 0] for k in [1, 2, 3, 4]} for m in CARD_METHODS}
PL = []                                  # plug-in records
DEP = {c: [] for c in ['MCAR@0.4', 'Panel@0.4']}


def add(dct, key, name, val):
    dct.setdefault(key, {}).setdefault(name, []).append(val)


for d in DS:
    for s in seeds[d]:
        R = rec(d, s)
        y = R['y'].astype(float); n = len(y); half = half_of(s, n)
        prev = runs[d][s]['prev']
        brng = np.random.default_rng(60_000 + s)
        for l in LEARNERS:
            comp = R[f'{l}|Complete'].astype(float)
            for c in LT_CONDS:
                aff = R[f'{l}|{c}|aff'].astype(bool)
                key = (d, l)
                add(acc[c], key, 'Complete', brier(y, comp))
                P = {m: R[f'{l}|{c}|{m}'].astype(float) for m in CARD_METHODS + ['EXAM-plug', 'PatternLR', 'GBDT'] if f'{l}|{c}|{m}' in R}
                for m, p in P.items():
                    add(acc[c], key, m, brier(y, p))
                for m in CARD_METHODS:
                    q, _ = crossfit(P[m], y, aff, half, 'shift')
                    add(acc[c], key, m + '+shift', brier(y, q))
                tl = R[f'{l}|{c}|tilt'].astype(float)
                q, par = crossfit(P['EXAM'], y, aff, half, 'path', tl)
                add(acc[c], key, 'EXAM-tilt', brier(y, q))
                deltas_fit[c].setdefault(d, []).extend([DELTAS[k] for k in par if k is not None])
                tilt_br[c].setdefault(key, []).append(np.mean((tl - y[None, :]) ** 2, 1))
                if c in budget:
                    for b in BUDGETS:
                        vals = {}
                        for rep in range(10):
                            out = {m: P[m].copy() for m in CARD_METHODS}
                            ex = P['EXAM'].copy()
                            for A, Bm in [(half, ~half), (~half, half)]:
                                pool = np.flatnonzero(A & aff); ib = np.flatnonzero(Bm & aff)
                                fitidx = brng.choice(pool, size=min(b, len(pool)), replace=False) if len(pool) else pool
                                ex[ib] = fit_on(P['EXAM'], y, fitidx, ib, 'path', tl)[ib]
                                for m in CARD_METHODS:
                                    out[m][ib] = fit_on(P[m], y, fitidx, ib, 'shift')[ib]
                            vals.setdefault('EXAM-tilt', []).append(brier(y, ex))
                            for m in CARD_METHODS:
                                vals.setdefault(m + '+shift', []).append(brier(y, out[m]))
                        for k_, v_ in vals.items():
                            budget[c].setdefault((d, l), {}).setdefault(str(b), {}).setdefault(k_, []).append(float(np.mean(v_)))
                if c == 'MCAR@0.4':
                    nm = R[f'{l}|{c}|nmiss']
                    for m in CARD_METHODS:
                        e2 = (P[m] - comp) ** 2
                        for k in [1, 2, 3, 4]:
                            sel = (nm == k) if k < 4 else (nm >= 4)
                            rmse[m][k][0] += float(e2[sel].sum()); rmse[m][k][1] += int(sel.sum())
                    a = aff
                    PL.append(np.column_stack([R[f'{l}|{c}|bvar'][a], np.abs(P['EXAM-plug'] - P['EXAM'])[a], (P['EXAM'] - y)[a] ** 2,
                                               (P['EXAM-plug'] - y)[a] ** 2, nm[a]]))
                    for mult in MULTS:
                        tau = min(0.9, float(mult) * prev)
                        for m, p in [('Complete', comp)] + [(m, P[m]) for m in CARD_METHODS]:
                            dd = p >= tau
                            nbv = np.sum(dd & (y == 1)) / n - np.sum(dd & (y == 0)) / n * tau / (1 - tau)
                            add(nb_tau, (d, l, mult), m, float(nbv))
                if c in DEP:
                    a = aff
                    DEP[c].append(np.column_stack([np.full(a.sum(), DS.index(d)), R[f'{l}|{c}|nmiss'][a], R[f'{l}|{c}|vr'][a],
                                                   R[f'{l}|{c}|cov90c'][a], R[f'{l}|{c}|cov50'][a], R[f'{l}|{c}|pflip'][a],
                                                   R[f'{l}|{c}|flip'][a], np.abs(P['EXAM'] - comp)[a], R[f'{l}|{c}|pit'][a]]))
    log('rec', d)

# label tiers
LT = {}
for c in LT_CONDS:
    names = list(acc[c][(DS[0], 'FasterRisk')].keys())
    mb = {k: {nm: float(np.mean(v)) for nm, v in acc[c][k].items()} for k in acc[c]}
    exc = {nm: {d: float(np.mean([100 * (mb[(d, l)][nm] - mb[(d, l)]['Complete']) / mb[(d, l)]['Complete'] for l in LEARNERS])) for d in DS}
           for nm in names if nm != 'Complete'}
    dsb = {nm: {d: float(np.mean([mb[(d, l)][nm] for l in LEARNERS])) for d in DS} for nm in names}
    o = dict(free_mean={m: float(np.mean(list(exc[m].values()))) for m in CARD_METHODS + ['EXAM-plug', 'PatternLR', 'GBDT'] if m in exc},
             adapt_mean={nm: float(np.mean(list(exc[nm].values()))) for nm in exc if nm.endswith('+shift') or nm == 'EXAM-tilt'},
             excess_by_ds=exc)
    wins, tests = {}, {}
    for m in BASE:
        a_ = np.array([dsb['EXAM-tilt'][d] for d in DS]); b_ = np.array([dsb[m + '+shift'][d] for d in DS])
        wins[m] = int(np.sum(a_ < b_))
        tests[m] = float(stats.wilcoxon(a_, b_).pvalue) if np.any(a_ != b_) else 1.0
    for m, p in zip(BASE, holm([tests[m] for m in BASE])):
        tests[m] = dict(p=tests[m], p_holm=p)
    a_ = np.array([dsb['EXAM-tilt'][d] for d in DS]); b_ = np.array([dsb['EXAM+shift'][d] for d in DS])
    o['wins_vs_shift'] = wins; o['tests_vs_shift'] = tests
    o['wins_vs_exam_shift'] = int(np.sum(a_ < b_))
    o['wins_tilt_vs_free'] = int(np.sum(a_ < np.array([dsb['EXAM'][d] for d in DS])))
    o['median_delta'] = {d: float(np.median(deltas_fit[c][d])) for d in DS}
    o['rank_free'] = rank_tests([[dsb[m][d] for m in CARD_METHODS] for d in DS], CARD_METHODS, False)
    o['rank_adapt'] = rank_tests([[dsb[m + '+shift'][d] for m in BASE] + [dsb['EXAM-tilt'][d]] for d in DS], BASE + ['EXAM'], False)
    LT[c] = o
S['label_tiers'] = LT
LB = {}
for c in budget:
    o = {'budgets': {}}
    for b in [str(x) for x in BUDGETS]:
        o['budgets'][b] = {}
        for nm in budget[c][(DS[0], 'FasterRisk')][b]:
            o['budgets'][b][nm] = float(np.mean([100 * (np.mean(budget[c][(d, l)][b][nm]) - np.mean(acc[c][(d, l)]['Complete']))
                                                 / np.mean(acc[c][(d, l)]['Complete']) for d in DS for l in LEARNERS]))
    o['budgets']['half'] = {nm: float(np.mean([100 * (np.mean(acc[c][(d, l)][nm]) - np.mean(acc[c][(d, l)]['Complete']))
                                               / np.mean(acc[c][(d, l)]['Complete']) for d in DS for l in LEARNERS]))
                            for nm in o['budgets']['25']}
    o['free'] = {m: float(np.mean([100 * (np.mean(acc[c][(d, l)][m]) - np.mean(acc[c][(d, l)]['Complete'])) / np.mean(acc[c][(d, l)]['Complete'])
                                   for d in DS for l in LEARNERS])) for m in CARD_METHODS}
    LB[c] = o
S['label_budget'] = LB
# tilt curves (relative Brier change along the tilt path)
TC = {}
for tag, ls_ in [('both', LEARNERS), ('FasterRisk', ['FasterRisk']), ('AutoScore', ['AutoScore'])]:
    TC[tag] = {}
    for c in LT_CONDS:
        rel = []
        for d in DS:
            b = np.mean([v for l in ls_ for v in tilt_br[c][(d, l)]], 0)
            rel.append(100 * (b - b[D0]) / b[D0])
        TC[tag][c] = np.mean(rel, 0).tolist()
S['tilt_curves'] = TC
# NB at five thresholds
for mult in MULTS:
    o = {}
    for m in CARD_METHODS:
        num = np.mean([np.mean(nb_tau[(d, l, mult)][m]) for d in DS for l in LEARNERS])
        den = np.mean([np.mean(nb_tau[(d, l, mult)]['Complete']) for d in DS for l in LEARNERS])
        o[m] = float(100 * num / den)
    S['thresholds'][mult]['nb_retained'] = o
    S['thresholds'][mult]['nb_complete'] = float(np.mean([np.mean(nb_tau[(d, l, mult)]['Complete']) for d in DS for l in LEARNERS]))
# RMSE by the number of missing items
N['rmse_rows'] = {m: {str(k): float(np.sqrt(rmse[m][k][0] / max(1, rmse[m][k][1]))) for k in [1, 2, 3, 4]} for m in CARD_METHODS}
S['rmse_rows'] = N['rmse_rows']
# plug-in risk
PLA = np.vstack(PL)
bv, gap, se_e, se_p, nm = PLA.T
q = np.quantile(bv, [0.25, 0.5, 0.75, 0.9])
groups = [('<Q1', bv < q[0]), ('Q1-Q2', (bv >= q[0]) & (bv < q[1])), ('Q2-Q3', (bv >= q[1]) & (bv < q[2])), ('Q3-P90', (bv >= q[2]) & (bv < q[3])),
          ('>=P90', bv >= q[3])] + [(f'm={k}', nm == k) for k in [1, 2, 3]] + [('m>=4', nm >= 4)]
S['plugin'] = dict(quantiles=q.tolist(), bound_held=float(100 * np.mean(gap <= bv / (12 * np.sqrt(3)) + 3e-7)),  # risks are stored in single precision
                   groups=[dict(name=g, share=float(100 * sel.mean()), bvar=float(np.mean(bv[sel])), gap=float(np.mean(gap[sel])),
                                bound=float(np.mean(bv[sel] / (12 * np.sqrt(3)))),
                                brier_inc=float(100 * (se_p[sel].mean() - se_e[sel].mean()) / se_e[sel].mean())) for g, sel in groups])
# dependence strata
DEPS = {}
for c, lst in DEP.items():
    A = np.vstack(lst)
    dsi, nmm, vr, c90, c50, pf, fl, mae, pit = A.T
    rows = [('m=1', nmm == 1, 'all'), ('m>=2', nmm >= 2, 'all')]
    two = nmm >= 2
    for lo, hi in zip(VR_BINS[:-1], VR_BINS[1:]):
        rows.append((f'V[{lo},{hi})', two & (vr >= lo) & (vr < hi), 'two'))
    out = []
    for nm_, sel, base in rows:
        den = len(nmm) if base == 'all' else two.sum()
        out.append(dict(name=nm_, n=int(sel.sum()), share=float(100 * sel.sum() / max(1, den)),
                        cov90=float(np.mean((pit[sel] >= 0.05) & (pit[sel] <= 0.95))) if sel.any() else None,
                        cov50=float(np.mean((pit[sel] >= 0.25) & (pit[sel] <= 0.75))) if sel.any() else None,
                        cov90_c=float(np.mean(c90[sel])) if sel.any() else None, cov50_c=float(np.mean(c50[sel])) if sel.any() else None,
                        pflip=float(100 * np.mean(pf[sel])) if sel.any() else None, flip=float(100 * np.mean(fl[sel])) if sel.any() else None,
                        ece=(100 * flip_ece(pf[sel], fl[sel])) if sel.any() else None, mae=float(np.mean(mae[sel])) if sel.any() else None))
    DEPS[c] = dict(rows=out, strata=[dict(n=r['n'], cov90=r['cov90'] if r['cov90'] is not None else 0.0) for r in out[2:]],
                   vr_median_two=float(np.median(vr[two])), share_two=float(100 * two.mean()))
S['dependence'] = DEPS
log('records done')

# ================================================================================================ naturally incomplete data
nat = load_runs('natural', need=NSEEDS)
NDS = [d for d in ['pima', 'heart', 'thyroid', 'flchain', 'credit', 'hmeq', 'stroke'] if d in nat]
NT = None
if NDS:
    accn = {}; dfit = {}
    for d in NDS:
        for s in sorted(nat[d]):
            R = rec(d, s, 'natural_rec'); y = R['y'].astype(float); half = R['half'].astype(bool)
            for l in LEARNERS:
                aff = R[f'{l}|aff'].astype(bool)
                if aff.sum() < 2:
                    continue
                P = {m: R[f'{l}|{m}'].astype(float) for m in CARD_METHODS + ['PatternLR', 'GBDT']}
                key = (d, l)
                for m, p in P.items():
                    add(accn, key, m, brier(y[aff], p[aff]))
                for m in CARD_METHODS:
                    q, _ = crossfit(P[m], y, aff, half, 'shift'); add(accn, key, m + '+shift', brier(y[aff], q[aff]))
                tl = R[f'{l}|tilt'].astype(float)
                q, par = crossfit(P['EXAM'], y, aff, half, 'path', tl); add(accn, key, 'EXAM-tilt', brier(y[aff], q[aff]))
                dfit.setdefault(d, []).extend([DELTAS[k] for k in par if k is not None])
    dsb = {d: {nm: float(np.mean([np.mean(accn[(d, l)][nm]) for l in LEARNERS if (d, l) in accn])) for nm in accn[(d, 'FasterRisk')]} for d in NDS}
    NT = dict(datasets=NDS, free_brier={d: {m: dsb[d][m] for m in CARD_METHODS} for d in NDS})
    NT['brier_aff_7'] = rank_tests([[dsb[d][m] for m in CARD_METHODS] for d in NDS], CARD_METHODS, False)
    NT['adapt_rank'] = rank_tests([[dsb[d][m + '+shift'] for m in BASE] + [dsb[d]['EXAM-tilt']] for d in NDS], BASE + ['EXAM'], False)
    NT['certified'] = {d: {l: float(np.mean([nat[d][s]['metrics'][l]['_certified'] for s in nat[d] if nat[d][s]['metrics'][l]['_certified'] is not None]))
                           for l in LEARNERS} for d in NDS}
    NT['incomplete'] = {d: float(100 * np.mean([nat[d][s]['frac_incomplete_rows'] for s in nat[d]])) for d in NDS}
    NT['affected'] = {d: {l: float(100 * np.mean([nat[d][s]['metrics'][l]['_affected'] for s in nat[d]])) for l in LEARNERS} for d in NDS}
    NT['tilt_change'] = [100 * (dsb[d]['EXAM-tilt'] - dsb[d]['EXAM']) / dsb[d]['EXAM'] for d in NDS]
    NT['exam_shift_vs_tilt'] = dict(shift=[dsb[d]['EXAM+shift'] for d in NDS], tilt=[dsb[d]['EXAM-tilt'] for d in NDS])
    NT['median_delta'] = {d: float(np.median(dfit[d])) for d in NDS}
    NT['dsb'] = dsb
    NT['other_better_free'] = [d for d in NDS if min(dsb[d][m] for m in BASE) < dsb[d]['EXAM']]
    NT['best_other_free'] = {d: min(BASE, key=lambda m: dsb[d][m]) for d in NDS}
    NT['n_seeds'] = {d: len(nat[d]) for d in NDS}
S['natural'] = NT
log('natural')

# ================================================================================================ supporting studies
# extra: delta-adjusted MI, per-item tilts, MNAR-tails, measurement selection under grouped missingness
ext = load_runs('extra', need=3)
XDS = datasets_of(ext)
X = None
if XDS:
    from run_extra import DMI
    accx = {}
    tailP = ['Zero', 'Mode', 'Marginal', 'MeanImp', 'kNN', 'MICE', 'MissForest', 'MICE-MI', 'EXAM', 'PatternLR']
    XC = ['MNAR-normal@0.4', 'MNAR-abnormal@0.4', 'MNAR-mixed@0.4', 'MNAR-tails@0.4']
    for d in XDS:
        for s in sorted(ext[d]):
            R = rec(d, s, 'extra_rec'); y = R['y'].astype(float); half = R['half'].astype(bool)
            for l in LEARNERS:
                comp = R[f'{l}|Complete'].astype(float)
                for c in XC:
                    aff = R[f'{l}|{c}|aff'].astype(bool); key = (c, d, l)
                    add(accx, key, 'Complete', brier(y, comp))
                    ex = R[f'{l}|{c}|EXAM'].astype(float); tl = R[f'{l}|{c}|tilt'].astype(float); dm = R[f'{l}|{c}|dmi'].astype(float)
                    add(accx, key, 'EXAM', brier(y, ex))
                    add(accx, key, 'EXAM-tilt', brier(y, crossfit(ex, y, aff, half, 'path', tl)[0]))
                    add(accx, key, 'EXAM-items', brier(y, R[f'{l}|{c}|pitem'].astype(float)))
                    mi0 = dm[DMI.index(0)]
                    add(accx, key, 'MICE-MI', brier(y, mi0))
                    add(accx, key, 'MICE-MI+delta', brier(y, crossfit(mi0, y, aff, half, 'path', dm)[0]))
                    add(accx, key, 'MICE-MI+shift', brier(y, crossfit(mi0, y, aff, half, 'shift')[0]))
                    add(accx, key, 'EXAM+shift', brier(y, crossfit(ex, y, aff, half, 'shift')[0]))
                    if c == 'MNAR-tails@0.4':
                        for m in tailP:
                            if m in ('EXAM', 'MICE-MI'):
                                continue
                            p = R[f'{l}|{c}|{m}'].astype(float)
                            add(accx, key, m, brier(y, p))
                            add(accx, key, m + '+shift', brier(y, crossfit(p, y, aff, half, 'shift')[0]))
    X = dict(datasets=XDS, n_splits=min(len(ext[d]) for d in XDS), conds={})
    for c in XC:
        names = list(accx[(c, XDS[0], 'FasterRisk')].keys())
        mb = {(d, l): {nm: float(np.mean(accx[(c, d, l)][nm])) for nm in names} for d in XDS for l in LEARNERS}
        exc = {nm: {d: float(np.mean([100 * (mb[(d, l)][nm] - mb[(d, l)]['Complete']) / mb[(d, l)]['Complete'] for l in LEARNERS])) for d in XDS}
               for nm in names if nm != 'Complete'}
        dsb = {nm: {d: float(np.mean([mb[(d, l)][nm] for l in LEARNERS])) for d in XDS} for nm in names}
        o = dict(mean={nm: float(np.mean(list(exc[nm].values()))) for nm in exc}, excess_by_ds=exc)
        o['wins'] = {f'{a}>{b}': int(sum(dsb[a][d] < dsb[b][d] for d in XDS))
                     for a in ['EXAM-tilt', 'EXAM-items'] for b in ['MICE-MI+delta', 'MICE-MI+shift', 'EXAM-tilt', 'EXAM-items', 'EXAM'] if a != b}
        if c == 'MNAR-tails@0.4':
            free = [m for m in tailP]
            o['rank_free'] = rank_tests([[dsb[m][d] for m in free] for d in XDS], free, False)
            adapt = [m + '+shift' for m in tailP if m != 'EXAM'] + ['MICE-MI+delta', 'EXAM-tilt']
            o['rank_adapt'] = rank_tests([[dsb[m][d] for m in adapt] for d in XDS], adapt, False, ref='EXAM-tilt')
            o['free_methods'] = free; o['adapt_methods'] = adapt
        X['conds'][c] = o
    # measurement selection under grouped missingness
    vp = {}
    for key in ['voi_panel', 'voi_panel_highvr']:
        rows = [(d, s, l) for d in XDS for s in ext[d] for l in LEARNERS if key in ext[d][s]['out'][l]]
        if not rows:
            continue
        o = {}
        for p in POLS:
            o[p] = np.mean([np.mean([[1 - a for a in ext[d][s]['out'][l][key][p]['agree']] for (dd, s, ll) in rows if dd == d and ll == l], 0)
                            for d in XDS for l in LEARNERS if any(dd == d and ll == l for dd, _, ll in rows)], 0).tolist()
        o['same_first_choice'] = float(np.mean([ext[d][s]['out'][l][key]['same_first_choice'] for d, s, l in rows
                                                if ext[d][s]['out'][l][key]['same_first_choice'] is not None]))
        o['n_rows'] = int(sum(ext[d][s]['out'][l][key]['n_rows'] for d, s, l in rows))
        o['n_combos'] = len(set((d, l) for d, s, l in rows))
        vp[key] = o
    X['voi'] = vp
S['extra'] = X
log('extra')

# NPI
npi = load_runs('npi', key='x', need=NSEEDS).get('npi')
if npi:
    sd_ = sorted(npi)
    NP = dict(n=len(sd_), conds={})
    mets = list(npi[sd_[0]]['metrics'].keys())
    for c in mets:
        NP['conds'][c] = {m: {met: float(np.mean([npi[s]['metrics'][c][m][met] for s in sd_])) for met in ['brier', 'auc', 'logloss', 'nb', 'flip', 'flip_aff']
                              if met in npi[sd_[0]]['metrics'][c][m]} for m in npi[sd_[0]]['metrics'][c] if not m.startswith('_')}
    c = 'MCAR@0.4'
    NP['wins'] = {m: int(sum(npi[s]['metrics'][c][m]['brier'] < npi[s]['metrics'][c]['EXAM']['brier'] for s in sd_))
                  for m in npi[sd_[0]]['metrics'][c] if not m.startswith('_') and m != 'EXAM'}
    from sklearn.model_selection import train_test_split  # noqa
    nte = 0.25
    for m in ['Marginal', 'MICE-MI', 'PatternLR', 'Zero', 'MICE']:
        diff = np.array([npi[s]['metrics'][c][m]['brier'] - npi[s]['metrics'][c]['EXAM']['brier'] for s in sd_])
        NP.setdefault('corrected_t', {})[m] = dict(corrected_t(diff, 0.75, 0.25), mean=float(diff.mean()))
    NP['cert'] = float(100 * np.mean([npi[s]['dist'][c]['certified'] for s in sd_]))
    NP['cov90'] = float(100 * np.mean([npi[s]['dist'][c]['pit_cov']['0.9'] for s in sd_]))
    NP['cert_by_cond'] = {k: float(100 * np.mean([npi[s]['dist'][k]['certified'] for s in sd_])) for k in mets}
    NP['voi'] = {p: np.mean([[1 - a for a in npi[s]['voi'][p]['agree']] for s in sd_], 0).tolist() for p in npi[sd_[0]]['voi'] if isinstance(npi[sd_[0]]['voi'][p], dict)}
    NP['card'] = npi[sd_[0]]['card']
    S['npi'] = NP
log('npi')

# sequential version on the real datasets
sq = load_runs('seqreal', need=3)
SQDS = datasets_of(sq)
if SQDS:
    SQ = dict(datasets=SQDS, n_splits=min(len(sq[d]) for d in SQDS), conds={})
    for c in ['MCAR@0.4', 'Panel@0.4']:
        pooled = {nm: dict(c90=[], pf=[], fl=[], er2=[], hv=[]) for nm in ['EXAM', 'EXAM-seq']}
        n2 = hand = 0; tms = []
        for d in SQDS:
            for s in sorted(sq[d]):
                R = rec(d, s, 'seqreal_rec')
                for l in LEARNERS:
                    h = R[f'{l}|{c}|handled'].astype(bool); n2 += len(h); hand += int(h.sum())
                    vr = R[f'{l}|{c}|vr'].astype(float); yy = R[f'{l}|{c}|y'].astype(float)
                    for nm in ['EXAM', 'EXAM-seq']:
                        u = R[f'{l}|{c}|{nm}|pit'].astype(float)
                        pooled[nm]['c90'].append(((u >= 0.05) & (u <= 0.95))[h]); pooled[nm]['pf'].append(R[f'{l}|{c}|{nm}|pflip'].astype(float)[h])
                        pooled[nm]['fl'].append(R[f'{l}|{c}|{nm}|flip'].astype(float)[h]); pooled[nm]['hv'].append((vr >= 1.15)[h])
                        pooled[nm]['er2'].append(((R[f'{l}|{c}|{nm}|er'].astype(float) - yy) ** 2)[h])
                    tms.append(sq[d][s]['out'][l][c]['t_seq_ms'])
        o = dict(n_two=n2, handled=hand, handled_share=100 * hand / max(1, n2), t_seq_ms=float(np.median(tms)))
        for nm in pooled:
            c90 = np.concatenate(pooled[nm]['c90']); pf = np.concatenate(pooled[nm]['pf']); fl = np.concatenate(pooled[nm]['fl'])
            hv = np.concatenate(pooled[nm]['hv']); e2 = np.concatenate(pooled[nm]['er2'])
            o[nm] = dict(cov90=float(100 * c90.mean()), cov90_hv=float(100 * c90[hv].mean()) if hv.any() else None, ece=100 * flip_ece(pf, fl),
                         ece_hv=(100 * flip_ece(pf[hv], fl[hv])) if hv.any() else None, pflip=float(100 * pf.mean()), flip=float(100 * fl.mean()),
                         brier=float(100 * e2.mean()), n_hv=int(hv.sum()))
        SQ['conds'][c] = o
    S['seqreal'] = SQ
log('seqreal')

# cell models
cmr = load_runs('cellmodels', need=3)
CMDS = datasets_of(cmr)
if CMDS:
    CM = dict(datasets=CMDS, n_splits=min(len(cmr[d]) for d in CMDS))
    for fam in ['LR', 'GBDT']:
        CM[fam] = {k: float(np.mean([np.mean([cmr[d][s]['out'][l][fam][k] for s in cmr[d]]) for d in CMDS for l in LEARNERS]))
                   for k in ['cell_ll', 'auc', 'brier', 'logloss', 'cov90', 'ece_flip', 'pred_ms_per_1000']}
        CM[fam]['fit_s'] = float(np.median([cmr[d][s]['out'][l][fam]['fit_s'] for d in CMDS for s in cmr[d] for l in LEARNERS]))
    better = {}
    for k, low in [('cell_ll', False), ('auc', False), ('brier', True), ('logloss', True), ('ece_flip', True)]:
        cnt = 0
        for d in CMDS:
            a = np.mean([cmr[d][s]['out'][l]['LR'][k] for s in cmr[d] for l in LEARNERS])
            b = np.mean([cmr[d][s]['out'][l]['GBDT'][k] for s in cmr[d] for l in LEARNERS])
            cnt += int(a < b) if low else int(a > b)
        better[k] = cnt
    cnt = 0
    for d in CMDS:
        a = np.mean([cmr[d][s]['out'][l]['LR']['cov90'] for s in cmr[d] for l in LEARNERS])
        b = np.mean([cmr[d][s]['out'][l]['GBDT']['cov90'] for s in cmr[d] for l in LEARNERS])
        cnt += int(abs(a - 0.9) < abs(b - 0.9))
    better['cov90'] = cnt
    CM['lr_better_ds'] = better
    S['cellmodels'] = CM
log('cellmodels')

# synthetic data
syn = {}
for f in sorted(glob.glob(os.path.join(ROOT, 'synth', '*.json'))):
    r_ = os.path.basename(f)[1:].split('_rep')[0]
    syn.setdefault(r_, []).append(json.load(open(f)))
if syn:
    Y = {}
    for r_, lst in syn.items():
        Y[r_] = {m: {k: ci([x[m][k] for x in lst]) for k in lst[0][m]} for m in ['EXAM', 'Indep-true', 'Joint-true', 'EXAM-seq', 'MICE-MI']}
        Y[r_]['vr_true'] = ci([x['vr_true'] for x in lst]); Y[r_]['n_reps'] = len(lst)
    S['synth'] = Y
# scaling
fsc = os.path.join(ROOT, 'scaling.json')
if os.path.exists(fsc):
    S['scaling'] = json.load(open(fsc))

json.dump(S, open(os.path.join(ROOT, 'rev_summary.json'), 'w'), default=float)
json.dump(N, open(os.path.join(ROOT, 'paper_numbers.json'), 'w'), default=float)
log('wrote rev_summary.json and paper_numbers.json')
