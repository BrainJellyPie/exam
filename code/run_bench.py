"""Main experiments. One job is one dataset and one split seed, and it writes results/raw/<dataset>_s<seed>.json.

Each job covers
  - MCAR blank rates 0.1 to 0.6 for both card learners and all methods of applying the card,
  - MAR and the two MNAR mechanisms at a blank rate of 0.4,
  - ablations (plug-in risk, card items only, cell model versus multiple-imputation frequencies, number of imputations),
  - calibration of the score distribution (randomized PIT) and of the flip probability,
  - decision certificates from the hard interval,
  - sequential measurement of blank card items under four selection rules.
"""
import os, sys, json, time, argparse, warnings
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss
from sklearn.model_selection import train_test_split

warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(__file__))
import data, cards, exam, baselines as bl

RATES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
MECH_RATE = 0.4
LEVELS = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]


# ------------------------------------------------------------------ missingness mechanisms
def risk_direction(X, y, types):
    """+1 if larger values (or a level) go with a higher outcome rate; used to define MNAR."""
    side = {}
    for c in X.columns:
        if types[c] == 'num':
            v = X[c].values.astype(float)
            r = pd.Series(v).rank().corr(pd.Series(y.astype(float)))
            med = np.median(v)
            side[c] = ('num', med, 1 if (r if np.isfinite(r) else 0) >= 0 else -1)
        else:
            rates = pd.Series(y).groupby(X[c].values).mean()
            side[c] = ('cat', set(rates[rates > y.mean()].index), 1)
    return side


def risky_indicator(X, side):
    Z = np.zeros(X.shape, dtype=bool)
    for i, c in enumerate(X.columns):
        kind, ref, sgn = side[c]
        v = X[c].values
        if kind == 'num':
            vv = v.astype(float)
            Z[:, i] = (vv > ref) if sgn > 0 else (vv < ref)
        else:
            Z[:, i] = np.array([x in ref for x in v])
    return Z


def make_mask(X, mech, r, rng, side, anchor):
    n, p = X.shape
    if mech == 'MCAR':
        return rng.uniform(size=(n, p)) < r
    if mech == 'MAR':
        z = X[anchor].values.astype(float)
        z = (z - z.mean()) / (z.std() + 1e-9)
        M = np.zeros((n, p), dtype=bool)
        for i, c in enumerate(X.columns):
            if c == anchor:
                continue
            beta = 2.0 * rng.choice([-1, 1])
            lo, hi = -20, 20
            for _ in range(60):  # solve the intercept so that the mean rate equals r
                mid = (lo + hi) / 2
                if (1 / (1 + np.exp(-(mid + beta * z)))).mean() > r:
                    hi = mid
                else:
                    lo = mid
            pr = 1 / (1 + np.exp(-(mid + beta * z)))
            M[:, i] = rng.uniform(size=n) < pr
        return M
    Z = risky_indicator(X, side)
    kappa = 0.6  # odds of being missing differ by a factor of four between normal and abnormal values
    if mech == 'MNAR-normal':      # normal (low-risk) values are left unmeasured more often
        P = np.where(Z, r * (1 - kappa), r * (1 + kappa))
    elif mech == 'MNAR-abnormal':  # abnormal (high-risk) values are left unmeasured more often
        P = np.where(Z, r * (1 + kappa), r * (1 - kappa))
    return rng.uniform(size=(n, p)) < np.clip(P, 0, 0.98)


# ------------------------------------------------------------------ metrics
def ece(y, p, bins=10):
    order = np.argsort(p)
    chunks = np.array_split(order, bins)
    return float(sum(len(ch) * abs(p[ch].mean() - y[ch].mean()) for ch in chunks if len(ch)) / len(y))


def metrics(y, p, ref, tau, aff):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    d, dref = p >= tau, ref >= tau
    n = len(y)
    tp, fp = np.sum(d & (y == 1)), np.sum(d & (y == 0))
    out = dict(auc=roc_auc_score(y, p), brier=brier_score_loss(y, p), logloss=log_loss(y, p), ece=ece(y, p),
               citl=float(p.mean() - y.mean()), mae=float(np.abs(p - ref).mean()), flip=float(np.mean(d != dref)),
               sens=float(tp / max(1, np.sum(y == 1))), spec=float(np.sum(~d & (y == 0)) / max(1, np.sum(y == 0))),
               nb=float(tp / n - fp / n * tau / (1 - tau)))
    if aff.sum() > 5 and len(np.unique(y[aff])) == 2:
        out.update(auc_aff=roc_auc_score(y[aff], p[aff]), brier_aff=brier_score_loss(y[aff], p[aff]),
                   mae_aff=float(np.abs(p - ref)[aff].mean()), flip_aff=float(np.mean((d != dref)[aff])))
    return {k: float(v) for k, v in out.items()}


def reliability(y, p, bins=20):
    b = np.minimum((np.clip(p, 0, 1) * bins).astype(int), bins - 1)
    return dict(sp=np.bincount(b, p, bins).tolist(), sy=np.bincount(b, y.astype(float), bins).tolist(),
                n=np.bincount(b, minlength=bins).tolist())


# ------------------------------------------------------------------ sequential acquisition
def voi_choice(card, sd, r, cand, Qrow, tau):
    """Candidate minimizing the expected probability that the complete-data decision differs."""
    best, best_val = None, np.inf
    D = exam.point_dists(card, [q[r:r + 1] for q in Qrow])
    pmin = card.pmin
    for j in cand:
        others = [k for k in cand if k != j]
        acc = np.ones((1, 1))
        for k in others:
            acc = exam.batch_convolve(acc, D[k])
        base = sd.s_obs[r] + pmin[others].sum() if others else sd.s_obs[r]
        val = 0.0
        v = card.vars[j]
        for c in range(v.n_cells):
            w = Qrow[j][r, c]
            if w < 1e-6:
                continue
            s = base + v.points[c] + np.arange(acc.shape[1])
            R = card.risk(s)
            er = acc[0] @ R
            hi = acc[0][R >= tau].sum()
            val += w * ((1 - hi) if er >= tau else hi)
        if val < best_val:
            best, best_val = j, val
    return best


def acquisition(card, cm, Xm, Xfull, tau, rng, max_steps=4):
    Cfull = card.cells(Xfull)
    dref = card.risk(card.score(Xfull)) >= tau
    rows = np.flatnonzero((card.cells(Xm) < 0).any(1))
    out = {}
    for pol in ['Random', 'MaxRange', 'MaxVariance', 'EXAM-VOI']:
        X = Xm.iloc[rows].reset_index(drop=True).copy()
        Xf = Xfull.iloc[rows].reset_index(drop=True)
        agree, cert, brier_like = [], [], []
        n_to_cert = np.full(len(rows), np.nan)
        for t in range(max_steps + 1):
            sd = exam.exam_predict(card, cm, X)
            er = sd.expected_risk()
            lo, hi, _, _ = sd.hard_interval()
            certified = (lo >= tau) | (hi < tau)
            n_to_cert[np.isnan(n_to_cert) & certified] = t
            agree.append(float(np.mean((er >= tau) == dref[rows])))
            cert.append(float(np.mean(certified)))
            if t == max_steps:
                break
            C = card.cells(X)
            Q = cm.predict(X) if pol in ('MaxVariance', 'EXAM-VOI') else None
            for r in range(len(X)):
                cand = list(np.flatnonzero(C[r] < 0))
                if not cand:
                    continue
                if pol == 'Random':
                    j = int(rng.choice(cand))
                elif pol == 'MaxRange':
                    j = max(cand, key=lambda k: card.pmax[k] - card.pmin[k])
                elif pol == 'MaxVariance':
                    def var_k(k):
                        q = Q[k][r]; pts = card.vars[k].points
                        m = q @ pts
                        return q @ (pts - m) ** 2
                    j = max(cand, key=var_k)
                else:
                    j = voi_choice(card, sd, r, cand, Q, tau)
                col = card.vars[j].col
                X.at[r, col] = Xf.at[r, col]
        out[pol] = dict(agree=agree, cert=cert, n_to_cert=float(np.nanmean(np.where(np.isnan(n_to_cert), max_steps + 1, n_to_cert))))
    out['n_rows'] = int(len(rows))
    return out


# ------------------------------------------------------------------ one job
def run_job(name, seed, outdir, quick=False):
    t_job = time.time()
    X, y, types, dom = data.load(name)
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=0.25, stratify=y, random_state=seed)
    Xtr, Xte = X.iloc[tr].reset_index(drop=True), X.iloc[te].reset_index(drop=True)
    ytr, yte = y[tr], y[te]
    rng = np.random.default_rng(10_000 + seed)
    T = {}

    t0 = time.time(); imp = bl.Imputers(Xtr, types, seed=seed, mi_draws=10); T['fit_imputers'] = time.time() - t0
    t0 = time.time(); gb = bl.GBDTRef(Xtr, ytr, types, seed=seed); T['fit_gbdt'] = time.time() - t0
    enc = exam.Encoder().fit(Xtr, types)
    side = risk_direction(Xtr, ytr, types)
    nums = [c for c in X.columns if types[c] == 'num']
    anchor = max(nums, key=lambda c: abs(pd.Series(Xtr[c].values).rank().corr(pd.Series(ytr.astype(float))))) if nums else X.columns[0]

    learners = {}
    t0 = time.time(); learners['FasterRisk'] = cards.fit_fasterrisk(Xtr, ytr, types, k=8); T['fit_fasterrisk'] = time.time() - t0
    t0 = time.time(); learners['AutoScore'] = cards.fit_autoscore(Xtr, ytr, types, m=6, seed=seed); T['fit_autoscore'] = time.time() - t0

    conds = [('MCAR', r) for r in RATES] + [(m, MECH_RATE) for m in ['MAR', 'MNAR-normal', 'MNAR-abnormal']]
    masks = {f'{m}@{r}': make_mask(Xte, m, r, rng, side, anchor) for m, r in conds}
    if quick:
        masks = {k: v for k, v in masks.items() if k in ('MCAR@0.4',)}
    Xms = {k: bl.mask_frame(Xte, M) for k, M in masks.items()}

    # card-independent imputations, shared by both learners
    imputed, draws = {}, {}
    for k, Xm in Xms.items():
        for w in ['mean', 'knn', 'mice', 'missforest']:
            t0 = time.time(); imputed[(k, w)] = imp.impute(Xm, w); T[f'pred_{w}'] = T.get(f'pred_{w}', 0) + time.time() - t0
        t0 = time.time(); draws[k] = imp.draws(Xm); T['pred_mi'] = T.get('pred_mi', 0) + time.time() - t0
    gbp = {k: gb.predict(Xm) for k, Xm in Xms.items()}

    res = dict(dataset=name, domain=dom, seed=seed, n_train=int(len(tr)), n_test=int(len(te)), prev=float(ytr.mean()),
               n_vars=int(X.shape[1]), anchor=anchor, cards={}, metrics={}, dist={}, rel={}, voi={}, mi_conv={}, time={})
    for lname, card in learners.items():
        tau = float(ytr.mean())
        res['cards'][lname] = dict(vars=[dict(col=v.col, kind=v.kind, points=v.points.tolist(), labels=v.labels)
                                         for v in card.vars], a=card.a, b=card.b, tau=tau)
        t0 = time.time(); cm = exam.CellModel(card, enc, seed=seed).fit(Xtr); T[f'fit_cell_{lname}'] = time.time() - t0
        cm_noaux = exam.CellModel(card, enc, use_aux=False, seed=seed).fit(Xtr)
        prior = bl.cell_prior(card, Xtr)
        pat = bl.PatternLR(card, Xtr, ytr)
        s_full = card.score(Xte); R_full = card.risk(s_full)
        res['metrics'][lname], res['dist'][lname], res['rel'][lname] = {}, {}, {}
        for k, Xm in Xms.items():
            C = card.cells(Xm); aff = (C < 0).any(1)
            P = {'Complete': R_full}
            P['Zero'] = card.risk(bl.score_zero(card, C))
            P['Mode'] = card.risk(bl.score_mode(card, C, prior))
            P['Marginal'] = card.risk(bl.score_marginal(card, C, prior))
            for w, nm in [('mean', 'MeanImp'), ('knn', 'kNN'), ('mice', 'MICE'), ('missforest', 'MissForest')]:
                P[nm] = card.risk(card.score(imputed[(k, w)]))
            P['MICE-MI'] = np.mean([card.risk(card.score(Xd)) for Xd in draws[k]], 0)
            t0 = time.time(); sd = exam.exam_predict(card, cm, Xm); er = sd.expected_risk()
            T[f'pred_exam_{lname}'] = T.get(f'pred_exam_{lname}', 0) + time.time() - t0
            P['EXAM'] = er
            P['EXAM-plug'] = sd.plug_risk()
            P['EXAM-noaux'] = exam.exam_predict(card, cm_noaux, Xm).expected_risk()
            P['PatternLR'] = pat.predict(C)
            P['GBDT'] = gbp[k]
            res['metrics'][lname][k] = {m: metrics(yte, p, R_full, tau, aff) for m, p in P.items()}
            res['metrics'][lname][k]['_affected'] = float(aff.mean())
            # distributional calibration and certificates (affected rows)
            lo, hi, slo, shi = sd.hard_interval()
            certified = (lo >= tau) | (hi < tau)
            u = sd.pit(s_full, rng)
            d, pflip = sd.decision_stats(tau, er)
            dref = R_full >= tau
            flip = (d == 1) != dref
            a = aff
            pit_cov = {str(l): float(np.mean((u[a] >= (1 - l) / 2) & (u[a] <= (1 + l) / 2))) for l in LEVELS}
            cen_cov = {}
            for l in LEVELS:
                L, H = sd.central(l)
                cen_cov[str(l)] = float(np.mean(((s_full >= L) & (s_full <= H))[a]))
            fb = np.minimum((pflip * 10).astype(int), 9)
            res['dist'][lname][k] = dict(
                pit_hist=np.histogram(u[a], bins=10, range=(0, 1))[0].tolist(), pit_cov=pit_cov, central_cov=cen_cov,
                certified=float(np.mean(certified[a])), n_aff=int(a.sum()),
                flip_rate_uncertified=float(np.mean(flip[a & ~certified])) if (a & ~certified).any() else None,
                flip_rate_certified=float(np.mean(flip[a & certified])) if (a & certified).any() else None,
                hard_width=float(np.mean((hi - lo)[a])),
                width90=float(np.mean((card.risk(sd.central(0.9)[1]) - card.risk(sd.central(0.9)[0]))[a])),
                pflip_bins=dict(sp=np.bincount(fb[a], pflip[a], 10).tolist(), sf=np.bincount(fb[a], flip[a].astype(float), 10).tolist(),
                                n=np.bincount(fb[a], minlength=10).tolist()))
            if k.startswith('MCAR@0.4') or k.startswith('MNAR'):
                res['rel'][lname][k] = {m: reliability(yte, P[m]) for m in ['Complete', 'Zero', 'Marginal', 'MICE', 'MICE-MI', 'EXAM', 'EXAM-plug']}
            # per-record values of the first split
            if seed == 0 and k == 'MCAR@0.4':
                res.setdefault('rows', {})[lname] = dict(
                    y=yte.tolist(), s_full=s_full.tolist(), s_obs=sd.s_obs.tolist(), n_missing=(C < 0).sum(1).tolist(),
                    exam_es=sd.expected_score().tolist(), lo=lo.tolist(), hi=hi.tolist(), pflip=pflip.tolist(),
                    **{m: P[m].tolist() for m in ['Complete', 'Zero', 'Marginal', 'MICE', 'MICE-MI', 'EXAM']},
                    zero_s=bl.score_zero(card, C).tolist())
        # multiple imputation with 1 to 50 imputations versus marginalization by convolution (FasterRisk, MCAR 0.4)
        if lname == 'FasterRisk':
            k = 'MCAR@0.4'; Xm = Xms[k]; C = card.cells(Xm)
            big = draws[k] + [x for _ in range(4) for x in imp.draws(Xm)]  # 50 draws
            Rd = np.stack([card.risk(card.score(Xd)) for Xd in big])
            conv = {}
            for Mn in [1, 2, 5, 10, 20, 50]:
                p = Rd[:Mn].mean(0)
                conv[str(Mn)] = dict(auc=float(roc_auc_score(yte, p)), brier=float(brier_score_loss(yte, p)))
            Cd = np.stack([card.cells(Xd) for Xd in big])
            Q = [np.stack([(Cd[:, :, j] == c).mean(0) for c in range(v.n_cells)], 1) for j, v in enumerate(card.vars)]
            Q = [np.clip(q, 1e-9, None) / np.clip(q, 1e-9, None).sum(1, keepdims=True) for q in Q]
            p_ind = exam.ScoreDist(card, C, Q).expected_risk()
            conv['EXAM(MI marginals)'] = dict(auc=float(roc_auc_score(yte, p_ind)), brier=float(brier_score_loss(yte, p_ind)))
            res['mi_conv'] = conv
            # cell-model log-likelihood of the true cells (missing entries): cell model vs MI draw frequencies
            Cf = card.cells(Xte); Ql = cm.predict(Xm); Qn = cm_noaux.predict(Xm)
            ll = {'cell': [], 'cell-noaux': [], 'mi': []}
            for j in range(len(card.vars)):
                mj = C[:, j] < 0
                ll['cell'] += np.log(Ql[j][mj, Cf[mj, j]]).tolist()
                ll['cell-noaux'] += np.log(Qn[j][mj, Cf[mj, j]]).tolist()
                ll['mi'] += np.log((np.round(Q[j][mj, Cf[mj, j]] * len(big)) + 0.5) / (len(big) + 0.5 * card.vars[j].n_cells)).tolist()
            res['cell_ll'] = {kk: float(np.mean(v)) for kk, v in ll.items()}
        # sequential measurement of blank card items
        k = 'MCAR@0.4'
        t0 = time.time()
        res['voi'][lname] = acquisition(card, cm, Xms[k], Xte, tau, np.random.default_rng(seed))
        T[f'voi_{lname}'] = time.time() - t0
    T['n_test'] = int(len(te)); T['job'] = time.time() - t_job
    res['time'] = T
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, f'{name}_s{seed}.json'), 'w') as f:
        json.dump(res, f)
    return T['job']


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', default=','.join(data.LOADERS))
    ap.add_argument('--seeds', default='0-19')
    ap.add_argument('--out', default=os.path.join(os.path.dirname(__file__), '..', 'results', 'raw'))
    ap.add_argument('--quick', action='store_true')
    a = ap.parse_args()
    lo, hi = map(int, a.seeds.split('-'))
    for s in range(lo, hi + 1):
        for n in a.datasets.split(','):
            f = os.path.join(a.out, f'{n}_s{s}.json')
            if os.path.exists(f):
                continue
            t = run_job(n, s, a.out, a.quick)
            print(f'{n} seed {s} done in {t:.0f}s', flush=True)
