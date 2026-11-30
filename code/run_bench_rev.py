"""Main benchmark of the revision. One job is one dataset and one split; it writes results_rev/raw/<dataset>_s<seed>.json and
per-record values to results_rev/rec/<dataset>_s<seed>.npz.

Beyond the original benchmark (MCAR at six rates, MAR, MNAR-N, MNAR-A), every job covers MNAR-mixed and grouped
missingness, the tilt path of EXAM under every mechanism at 40%, the variance ratio of every record, measurement
selection with five rules, one measurement at five thresholds, and the time of every output of EXAM."""
import os, sys, json, time, argparse, warnings
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.model_selection import train_test_split

warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(__file__))
import data, cards, exam, baselines as bl
import revlib as rv
from run_bench import RATES, MECH_RATE, LEVELS, risk_direction, make_mask, metrics, reliability, voi_choice

ROOT = os.path.join(os.path.dirname(__file__), '..', 'results_rev')
REC_CONDS = ['MCAR@0.4', 'MAR@0.4', 'MNAR-normal@0.4', 'MNAR-abnormal@0.4', 'MNAR-mixed@0.4', 'Panel@0.4']
CARD_METHODS = ['Zero', 'Mode', 'Marginal', 'MeanImp', 'kNN', 'MICE', 'MissForest', 'MICE-MI', 'EXAM']
MULTS = ['0.5', '0.75', '1.0', '1.5', '2.0']


def method_preds(card, k, Xm, C, R_full, prior, imputed, draws, pat, gbp, cm, cm_noaux):
    P = {'Complete': R_full}
    P['Zero'] = card.risk(bl.score_zero(card, C))
    P['Mode'] = card.risk(bl.score_mode(card, C, prior))
    P['Marginal'] = card.risk(bl.score_marginal(card, C, prior))
    for w, nm in [('mean', 'MeanImp'), ('knn', 'kNN'), ('mice', 'MICE'), ('missforest', 'MissForest')]:
        P[nm] = card.risk(card.score(imputed[(k, w)]))
    P['MICE-MI'] = np.mean([card.risk(card.score(Xd)) for Xd in draws[k]], 0)
    sd = exam.exam_predict(card, cm, Xm)
    P['EXAM'] = sd.expected_risk()
    P['EXAM-plug'] = sd.plug_risk()
    if cm_noaux is not cm:
        P['EXAM-noaux'] = exam.exam_predict(card, cm_noaux, Xm).expected_risk()
    P['PatternLR'] = pat.predict(C)
    if k in gbp:
        P['GBDT'] = gbp[k]
    return P


def run_job(name, seed):
    t_job = time.time()
    X, y, types, dom = data.load(name)
    tr, te = train_test_split(np.arange(len(y)), test_size=0.25, stratify=y, random_state=seed)
    Xtr, Xte = X.iloc[tr].reset_index(drop=True), X.iloc[te].reset_index(drop=True)
    ytr, yte = y[tr], y[te]
    rng = np.random.default_rng(10_000 + seed)
    T = {}
    imp = bl.Imputers(Xtr, types, seed=seed, mi_draws=10)
    gb = bl.GBDTRef(Xtr, ytr, types, seed=seed)
    enc = exam.Encoder().fit(Xtr, types)
    side = risk_direction(Xtr, ytr, types)
    nums = [c for c in X.columns if types[c] == 'num']
    anchor = max(nums, key=lambda c: abs(pd.Series(Xtr[c].values).rank().corr(pd.Series(ytr.astype(float))))) if nums else X.columns[0]
    learners = {'FasterRisk': cards.fit_fasterrisk(Xtr, ytr, types, k=8), 'AutoScore': cards.fit_autoscore(Xtr, ytr, types, m=6, seed=seed)}
    # masks in the order of the original benchmark, then the two added mechanisms
    conds = [('MCAR', r) for r in RATES] + [(m, MECH_RATE) for m in ['MAR', 'MNAR-normal', 'MNAR-abnormal']]
    masks = {f'{m}@{r}': make_mask(Xte, m, r, rng, side, anchor) for m, r in conds}
    rng2 = np.random.default_rng(20_000 + seed)
    masks['MNAR-mixed@0.4'], _ = rv.mixed_mask(Xte, MECH_RATE, rng2, side)
    groups = rv.variable_clusters(Xtr, types)
    masks['Panel@0.4'] = rv.panel_mask(Xte, MECH_RATE, rng2, groups)
    Xms = {k: bl.mask_frame(Xte, M) for k, M in masks.items()}
    imputed, draws = {}, {}
    for k, Xm in Xms.items():
        for w in ['mean', 'knn', 'mice', 'missforest']:
            t0 = time.perf_counter(); imputed[(k, w)] = imp.impute(Xm, w)
            if k == 'MCAR@0.4':
                T[f'pred_{w}'] = time.perf_counter() - t0
        t0 = time.perf_counter(); draws[k] = imp.draws(Xm)
        if k == 'MCAR@0.4':
            T['pred_mi'] = time.perf_counter() - t0
    gbp = {k: gb.predict(Xm) for k, Xm in Xms.items()}
    res = dict(dataset=name, domain=dom, seed=seed, n_train=int(len(tr)), n_test=int(len(te)), prev=float(ytr.mean()),
               n_vars=int(X.shape[1]), n_groups=int(groups.max() + 1), n_multi_groups=int(sum(np.bincount(groups) >= 2)),
               cards={}, metrics={}, dist={}, rel={}, voi={}, voi_tau={}, timing={}, mi_conv={}, time={})
    REC = {'y': yte}
    for lname, card in learners.items():
        tau = float(ytr.mean())
        res['cards'][lname] = dict(vars=[dict(col=v.col, kind=v.kind, points=v.points.tolist(), labels=v.labels) for v in card.vars],
                                   a=card.a, b=card.b, tau=tau)
        t0 = time.perf_counter(); cm = exam.CellModel(card, enc, seed=seed).fit(Xtr); T[f'fit_cell_{lname}'] = time.perf_counter() - t0
        cm_noaux = exam.CellModel(card, enc, use_aux=False, seed=seed).fit(Xtr)
        prior = bl.cell_prior(card, Xtr)
        pat = bl.PatternLR(card, Xtr, ytr)
        reps = rv.representative_values(card, Xtr)
        rho, _ = rv.residual_corr(card, cm, Xtr, np.random.default_rng(30_000 + seed))
        s_full = card.score(Xte); R_full = card.risk(s_full)
        REC[f'{lname}|Complete'] = R_full
        res['metrics'][lname], res['dist'][lname], res['rel'][lname] = {}, {}, {}
        for k, Xm in Xms.items():
            C = card.cells(Xm); aff = (C < 0).any(1)
            P = method_preds(card, k, Xm, C, R_full, prior, imputed, draws, pat, gbp, cm, cm_noaux)
            res['metrics'][lname][k] = {m: metrics(yte, p, R_full, tau, aff) for m, p in P.items()}
            res['metrics'][lname][k]['_affected'] = float(aff.mean())
            Q = cm.predict(Xm)
            sd = exam.ScoreDist(card, C, Q)
            er = P['EXAM']
            lo, hi, _, _ = sd.hard_interval()
            certified = (lo >= tau) | (hi < tau)
            u = sd.pit(s_full, rng)
            d, pflip = sd.decision_stats(tau, er)
            flip = (d == 1) != (R_full >= tau)
            a = aff
            fb = np.minimum((pflip * 10).astype(int), 9)
            cen_cov = {}
            for l in LEVELS:
                L, H = sd.central(l)
                cen_cov[str(l)] = float(np.mean(((s_full >= L) & (s_full <= H))[a]))
            res['dist'][lname][k] = dict(
                pit_hist=np.histogram(u[a], bins=10, range=(0, 1))[0].tolist(),
                pit_cov={str(l): float(np.mean((u[a] >= (1 - l) / 2) & (u[a] <= (1 + l) / 2))) for l in LEVELS}, central_cov=cen_cov,
                certified=float(np.mean(certified[a])), n_aff=int(a.sum()),
                flip_rate_uncertified=float(np.mean(flip[a & ~certified])) if (a & ~certified).any() else None,
                pflip_bins=dict(sp=np.bincount(fb[a], pflip[a], 10).tolist(), sf=np.bincount(fb[a], flip[a].astype(float), 10).tolist(),
                                n=np.bincount(fb[a], minlength=10).tolist()))
            if k in ('MCAR@0.4', 'MNAR-normal@0.4', 'MNAR-abnormal@0.4'):
                res['rel'][lname][k] = {m: reliability(yte, P[m]) for m in ['Complete', 'Zero', 'Marginal', 'MICE', 'MICE-MI', 'EXAM']}
            if k in REC_CONDS:
                for m in CARD_METHODS + ['EXAM-plug', 'PatternLR', 'GBDT']:
                    if m in P:
                        REC[f'{lname}|{k}|{m}'] = P[m]
                REC[f'{lname}|{k}|Complete'] = R_full
                REC[f'{lname}|{k}|aff'] = aff
                REC[f'{lname}|{k}|tilt'] = rv.tilt_path(card, C, Q)
                REC[f'{lname}|{k}|vr'] = rv.variance_ratio(card, C, Q, rho)
                REC[f'{lname}|{k}|bvar'] = card.b ** 2 * rv.missing_part_variance(card, C, Q)
                REC[f'{lname}|{k}|nmiss'] = (C < 0).sum(1)
                REC[f'{lname}|{k}|pit'] = u
                REC[f'{lname}|{k}|pflip'] = pflip
                REC[f'{lname}|{k}|flip'] = flip
                REC[f'{lname}|{k}|cert'] = certified
                L5, H5 = sd.central(0.5); L9, H9 = sd.central(0.9)
                REC[f'{lname}|{k}|cov50'] = (s_full >= L5) & (s_full <= H5)
                REC[f'{lname}|{k}|cov90c'] = (s_full >= L9) & (s_full <= H9)
            if seed == 0 and k == 'MCAR@0.4':
                res.setdefault('rows', {})[lname] = dict(
                    n_missing=(C < 0).sum(1).tolist(), **{m: P[m].tolist() for m in ['Complete', 'Zero', 'Marginal', 'MICE', 'MICE-MI', 'EXAM']})
        # time of every output at 40% MCAR (per 1,000 test records)
        k = 'MCAR@0.4'; Xm = Xms[k]
        t0 = time.perf_counter(); Q = cm.predict(Xm); t_cell = time.perf_counter() - t0
        t0 = time.perf_counter(); C = card.cells(Xm); sd = exam.ScoreDist(card, C, Q); er = sd.expected_risk(); t_dist = time.perf_counter() - t0
        t0 = time.perf_counter(); lo, hi, _, _ = sd.hard_interval(); certified = (lo >= tau) | (hi < tau); t_cert = time.perf_counter() - t0
        t0 = time.perf_counter(); sd.decision_stats(tau, er); t_flip = time.perf_counter() - t0
        unc = np.flatnonzero((C < 0).any(1) & ~certified)
        t0 = time.perf_counter()
        for r in unc:
            voi_choice(card, sd, r, list(np.flatnonzero(C[r] < 0)), Q, tau)
        t_next = time.perf_counter() - t0
        sc = 1000.0 * 1000.0 / len(Xm)
        res['timing'][lname] = dict(cell_model=t_cell * sc, distribution_risk=t_dist * sc, certificate=t_cert * sc, flip=t_flip * sc,
                                    next_item_per_1000_uncertified=(1000.0 * 1000.0 * t_next / max(1, len(unc))))
        # multiple imputation with 1 to 50 imputations and the cell log-likelihood (FasterRisk)
        if lname == 'FasterRisk':
            C = card.cells(Xm)
            big = draws[k] + [x for _ in range(4) for x in imp.draws(Xm)]
            Rd = np.stack([card.risk(card.score(Xd)) for Xd in big])
            conv = {str(Mn): dict(auc=float(roc_auc_score(yte, Rd[:Mn].mean(0))), brier=float(brier_score_loss(yte, Rd[:Mn].mean(0))))
                    for Mn in [1, 2, 5, 10, 20, 50]}
            Cd = np.stack([card.cells(Xd) for Xd in big])
            Qm = [np.stack([(Cd[:, :, j] == c).mean(0) for c in range(v.n_cells)], 1) for j, v in enumerate(card.vars)]
            Qm = [np.clip(q, 1e-9, None) / np.clip(q, 1e-9, None).sum(1, keepdims=True) for q in Qm]
            p_ind = exam.ScoreDist(card, C, Qm).expected_risk()
            conv['EXAM(MI marginals)'] = dict(auc=float(roc_auc_score(yte, p_ind)), brier=float(brier_score_loss(yte, p_ind)))
            res['mi_conv'] = conv
            Cf = card.cells(Xte); Ql = cm.predict(Xm); Qn = cm_noaux.predict(Xm)
            ll = {'cell': [], 'cell-noaux': [], 'mi': []}
            for j in range(len(card.vars)):
                mj = C[:, j] < 0
                ll['cell'] += np.log(Ql[j][mj, Cf[mj, j]]).tolist()
                ll['cell-noaux'] += np.log(Qn[j][mj, Cf[mj, j]]).tolist()
                ll['mi'] += np.log((np.round(Qm[j][mj, Cf[mj, j]] * len(big)) + 0.5) / (len(big) + 0.5 * card.vars[j].n_cells)).tolist()
            res['cell_ll'] = {kk: float(np.mean(v)) for kk, v in ll.items()}
        # measurement selection under five rules and one measurement at five thresholds
        t0 = time.perf_counter()
        res['voi'][lname] = rv.acquisition_rev(card, cm, Xms[k], Xte, tau, np.random.default_rng(seed), reps)
        T[f'voi_{lname}'] = time.perf_counter() - t0
        prev = float(ytr.mean())
        taus = {m: min(0.9, float(m) * prev) for m in MULTS}
        res['voi_tau'][lname] = rv.one_step_at_thresholds(card, cm, Xms[k], Xte, taus, np.random.default_rng(seed + 500))
    T['methods_ms_per_1000'] = {w: 1000.0 * 1000.0 * T[f'pred_{w}'] / len(te) for w in ['mean', 'knn', 'mice', 'missforest', 'mi']}
    T['n_test'] = int(len(te)); T['job'] = time.time() - t_job
    res['time'] = T
    for sub in ['raw', 'rec']:
        os.makedirs(os.path.join(ROOT, sub), exist_ok=True)
    np.savez_compressed(os.path.join(ROOT, 'rec', f'{name}_s{seed}.npz'),
                        **{kk: (np.asarray(v).astype(np.float32) if np.asarray(v).dtype.kind == 'f' else np.asarray(v)) for kk, v in REC.items()})
    tmp = os.path.join(ROOT, 'raw', f'.{name}_s{seed}.json.tmp')
    with open(tmp, 'w') as f:
        json.dump(res, f)
    os.replace(tmp, os.path.join(ROOT, 'raw', f'{name}_s{seed}.json'))
    return T['job']


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', default=','.join(data.LOADERS))
    ap.add_argument('--seeds', default='0-19')
    a = ap.parse_args()
    lo, hi = map(int, a.seeds.split('-'))
    for s in range(lo, hi + 1):
        for n in a.datasets.split(','):
            if os.path.exists(os.path.join(ROOT, 'raw', f'{n}_s{s}.json')):
                continue
            print(n, s, f'{run_job(n, s):.0f}s', flush=True)
