"""Figures of the revised manuscript, drawn only from results_rev/paper_numbers.json and results_rev/rev_summary.json
(and the per-split JSON files for the tilt path). Writes figures to ../figs_rev as PDF and PNG with caption-free layouts."""
import os, sys, json, glob
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.patches import FancyBboxPatch
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(__file__))
from aggregate import DATASETS, CARD_METHODS, LEARNERS
from run_tilt import DELTAS

ROOT = os.path.join(os.path.dirname(__file__), '..', 'results_rev')
OUT = os.path.join(os.path.dirname(__file__), '..', 'figs_rev')
os.makedirs(OUT, exist_ok=True)

INK, INK2, BG = '#0f172a', '#334155', '#f4f5fa'
plt.rcParams.update({
    'font.family': 'Inter', 'font.size': 15, 'axes.titlesize': 16, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left',
    'axes.titlepad': 8, 'axes.labelsize': 15, 'xtick.labelsize': 14, 'ytick.labelsize': 14, 'legend.fontsize': 13.5,
    'axes.facecolor': BG, 'axes.edgecolor': 'none', 'axes.grid': True, 'grid.color': 'white', 'grid.linewidth': 1.5,
    'axes.axisbelow': True, 'text.color': INK2, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
    'axes.titlecolor': INK, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'xtick.major.size': 0, 'ytick.major.size': 0,
    'xtick.major.pad': 4, 'ytick.major.pad': 4, 'axes.labelpad': 4,
    'legend.frameon': False, 'legend.handletextpad': 0.4, 'legend.columnspacing': 1.1, 'legend.handlelength': 1.6,
    'figure.dpi': 100, 'savefig.dpi': 220, 'lines.linewidth': 2.3, 'lines.markersize': 8})

COL = {'Zero': '#f43f5e', 'Mode': '#94a3b8', 'Marginal': '#f59e0b', 'MeanImp': '#78716c', 'kNN': '#db2777', 'MICE': '#059669',
       'MissForest': '#65a30d', 'MICE-MI': '#0284c7', 'EXAM': '#6d3aed', 'EXAM-tilt': '#3b0764', 'EXAM-seq': '#c026d3',
       'Indep-true': '#94a3b8', 'Joint-true': '#0f172a', 'GBDT': '#475569', 'PatternLR': '#a16207'}
MARK = {'Zero': 'X', 'Mode': 'h', 'Marginal': 's', 'MeanImp': 'p', 'kNN': 'v', 'MICE': 'D', 'MissForest': 'P', 'MICE-MI': '^',
        'EXAM': 'o', 'EXAM-tilt': 'o', 'EXAM-seq': 'D', 'Indep-true': 's', 'Joint-true': '*'}
NAME = {'Zero': 'Zero points', 'Mode': 'Mode cell', 'Marginal': 'Marginal points', 'MeanImp': 'Mean/mode', 'kNN': 'kNN',
        'MICE': 'MICE', 'MissForest': 'MissForest', 'MICE-MI': 'MICE-MI', 'EXAM': 'EXAM'}
SHORT = {'Zero': 'Zero', 'Mode': 'Mode', 'Marginal': 'Marginal', 'MeanImp': 'Mean', 'kNN': 'kNN', 'MICE': 'MICE',
         'MissForest': 'MissF', 'MICE-MI': 'MICE-MI'}
MECH = {'MCAR@0.4': ('MCAR', '#334155'), 'MAR@0.4': ('MAR', '#0ea5e9'), 'MNAR-normal@0.4': ('MNAR-N', '#0d9488'),
        'MNAR-abnormal@0.4': ('MNAR-A', '#ea580c'), 'MNAR-mixed@0.4': ('MNAR-mixed', '#a855f7'), 'Panel@0.4': ('Grouped', '#64748b')}
PRETTY = dict(stroke='Stroke', heart='Heart', diabetes='Diabetes', biopsy='Biopsy', pima='Pima', thyroid='Thyroid',
              rotterdam='Rotterdam', flchain='FLChain', credit='CreditScoring', german='German', lending='LendingClub',
              cardapp='CardApproval', hmda='HMDA', hmeq='HMEQ')
MLS = {'MCAR@0.4': '-', 'MAR@0.4': '--', 'MNAR-normal@0.4': '-', 'MNAR-abnormal@0.4': '-', 'MNAR-mixed@0.4': '-.', 'Panel@0.4': ':'}
MMK = {'MCAR@0.4': 'o', 'MAR@0.4': 's', 'MNAR-normal@0.4': '^', 'MNAR-abnormal@0.4': 'v', 'MNAR-mixed@0.4': 'D', 'Panel@0.4': 'P'}
MLW = {'MCAR@0.4': 4.0, 'MAR@0.4': 1.8, 'MNAR-normal@0.4': 2.2, 'MNAR-abnormal@0.4': 2.2, 'MNAR-mixed@0.4': 2.0, 'Panel@0.4': 2.2}
MMS = {'MCAR@0.4': 8.5, 'MAR@0.4': 5.5, 'MNAR-normal@0.4': 6.5, 'MNAR-abnormal@0.4': 6.5, 'MNAR-mixed@0.4': 6.0, 'Panel@0.4': 6.5}
ZM = {'MCAR@0.4': 2, 'MAR@0.4': 4, 'MNAR-normal@0.4': 2, 'MNAR-abnormal@0.4': 2, 'MNAR-mixed@0.4': 3, 'Panel@0.4': 2}
DLS = {'EXAM': '-', 'EXAM-seq': '--', 'Indep-true': ':', 'Joint-true': '-'}
DODGE = [-0.018, -0.006, 0.006, 0.018]
PLS = {'Random': ':', 'MaxRange': '--', 'MaxVariance': '-.', 'EXAM-VOI': '-'}
PDG = {'Random': -0.09, 'MaxRange': -0.03, 'MaxVariance': 0.03, 'EXAM-VOI': 0.0}
W = 8.6      # figure width (in); every main figure is one row of panels about three and a half times wider than tall
H = 2.45     # height of the panel row (in), legend excluded


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + '.pdf'), bbox_inches='tight', pad_inches=0.04)
    fig.savefig(os.path.join(OUT, name + '.png'), bbox_inches='tight', pad_inches=0.04)
    plt.close(fig)


def title(ax, s):
    ax.set_title(s, loc='left')


def row(ratios, h=H, extra=0.0):
    """One row of panels under constrained layout, so that the plotting boxes share the row height and the widths follow
    the ratios after the tick labels of each panel are accommodated."""
    fig = plt.figure(figsize=(W, h + extra), layout='constrained')
    fig.get_layout_engine().set(w_pad=0.04, h_pad=0.03, wspace=0.06, hspace=0.0)
    gs = fig.add_gridspec(1, len(ratios), width_ratios=ratios)
    return fig, [fig.add_subplot(gs[0, i]) for i in range(len(ratios))]


def top_legend(fig, handles, ncol=None, fs=13, cs=1.2, hl=1.5):
    fig.legend(handles=handles, loc='outside upper center', ncol=ncol or len(handles), fontsize=fs,
               handlelength=hl, columnspacing=cs, handletextpad=0.5, borderaxespad=0.1)


def mline(m, label=None, **kw):
    d = dict(marker=MARK.get(m, 'o'), color=COL[m], mec='white', mew=1.1, label=label or NAME.get(m, m), lw=2.3)
    d.update(kw)
    return Line2D([], [], **d)


def lollipop(ax, rt, fs=12):
    """Average ranks (1 = best) with the best rank plus CD band; an asterisk marks a significant Holm-adjusted test."""
    ar = rt['avg_rank']
    order = sorted(ar, key=lambda m: ar[m])
    n = len(order)
    y = np.arange(n)[::-1]
    best = min(ar.values())
    ax.axvspan(best, best + rt['cd'], color='#ede9fe', zorder=0)
    ax.text(best + 0.15, n - 0.35, f"CD = {rt['cd']:.2f}", ha='left', va='bottom', color='#6d3aed', fontsize=fs - 0.5,
            fontweight='semibold')
    for yi, m in zip(y, order):
        ax.plot([1, ar[m]], [yi, yi], color=COL[m], alpha=0.45, lw=4.5, solid_capstyle='round', zorder=1)
        ax.plot([ar[m]], [yi], marker=MARK[m], color=COL[m], ms=8.5 if m != 'EXAM' else 11.5, mec='white', mew=1.2, zorder=3)
        star = '*' if (m != 'EXAM' and rt['tests'][m]['p_holm'] < 0.05) else ''
        ax.text(ar[m] + (0.5 if m == 'EXAM' else 0.38), yi, f'{ar[m]:.2f}{star}', va='center', ha='left', fontsize=fs, color=INK2)
    ax.set_yticks(y)
    ax.set_yticklabels([NAME[m] for m in order], fontsize=12.5)
    for t, m in zip(ax.get_yticklabels(), order):
        if m == 'EXAM':
            t.set_fontweight('bold'); t.set_color(INK)
    ax.set_xlim(0.5, n + 2.6)
    ax.set_xticks([1, 3, 5, 7, 9][:(n + 1) // 2])
    ax.set_ylim(-0.6, n + 0.5)
    ax.set_xlabel('Average rank (1 = best)')
    ax.grid(axis='y', visible=False)


# ================================================================================================ main-text figures (one row)
def fig_overview(N):
    fig, axs = row([1, 1, 1])
    rates = ['MCAR@0.1', 'MCAR@0.2', 'MCAR@0.3', 'MCAR@0.4', 'MCAR@0.5', 'MCAR@0.6']
    x = [10, 20, 30, 40, 50, 60]
    ms = ['Zero', 'Marginal', 'kNN', 'MICE', 'MICE-MI', 'EXAM']
    ax = axs[0]
    R = N['rmse_rows']
    for m in ['Zero', 'Marginal', 'MICE', 'MICE-MI', 'EXAM']:
        v = [R[m][str(k)] for k in [1, 2, 3, 4]]
        ax.plot([1, 2, 3, 4], v, marker=MARK[m], color=COL[m], mec='white', mew=1.1, lw=2.8 if m == 'EXAM' else 2.0,
                zorder=3 if m == 'EXAM' else 2)
    ax.set_xticks([1, 2, 3, 4]); ax.set_xticklabels(['1', '2', '3', '4+'])
    ax.set_xlabel('Missing items'); ax.set_ylabel('RMSE of the risk')
    title(ax, '(a) Error per record')
    for ax, key, yl, tt, ref in [(axs[1], 'excess', 'Excess Brier (%)', '(b) Excess Brier', 0),
                                 (axs[2], 'nb', 'NB retained (%)', '(c) Net benefit', 100)]:
        for m in ms:
            mu = np.array([N['overview'][m][c][key]['mean'] for c in rates])
            ax.plot(x, mu, marker=MARK[m], color=COL[m], mec='white', mew=1.1, lw=2.8 if m == 'EXAM' else 2.0,
                    zorder=3 if m == 'EXAM' else 2)
        ax.axhline(ref, ls='--', color=INK2, lw=1.3)
        ax.set_xticks([10, 30, 50]); ax.set_xlabel('Missing rate (%)'); ax.set_ylabel(yl); title(ax, tt)
    top_legend(fig, [mline(m) for m in ms])
    save(fig, 'fig_overview')


def heatmap(ax, M, rows, cols, sig=None, fs=11.5, top=False, rot=0):
    """Relative Brier reduction (%) on a signed logarithmic color scale; bold numbers mark a significant difference."""
    M = np.asarray(M, float)
    T = np.sign(M) * np.log1p(np.abs(M))
    cmap = LinearSegmentedColormap.from_list('red', ['#0d9488', '#f8fafc', '#ede9fe', '#a78bfa', '#6d3aed', '#3b0764'])
    vmax = max(np.log1p(80), T.max()); vmin = min(-np.log1p(5), T.min())
    ax.imshow(T, cmap=cmap, norm=TwoSlopeNorm(vmin=vmin, vcenter=0, vmax=vmax), aspect='auto')
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            txt = f'{v:.0f}' if abs(v) >= 9.95 else f'{v:.1f}'
            txt = '0.0' if abs(v) < 0.05 else txt
            dark = T[i, j] > 0.62 * vmax
            ax.text(j, i, txt, ha='center', va='center', fontsize=fs, color='white' if dark else INK,
                    fontweight='bold' if (sig is not None and sig[i][j]) else 'normal')
    ax.set_xticks(range(M.shape[1])); ax.set_yticks(range(M.shape[0]))
    ax.set_xticklabels(cols, rotation=rot, ha='right' if rot else 'center', rotation_mode='anchor', fontsize=fs + 0.5)
    ax.set_yticklabels(rows, fontsize=fs + 0.5)
    if top:
        ax.xaxis.tick_top()
    ax.grid(False)
    ax.set_xlim(-0.5, M.shape[1] - 0.5); ax.set_ylim(M.shape[0] - 0.5, -0.5)

def fig_stats(N, S):
    fig, axs = row([1, 1.55], h=2.95)
    st = S['statistics']['MCAR@0.4']
    lollipop(axs[0], st['brier']['datasets14'])
    title(axs[0], '(a) Brier rank')
    ax = axs[1]
    base = [m for m in CARD_METHODS if m != 'EXAM']
    ds = N['datasets']
    tab = st['brier']['corrected_t']['table']
    order = sorted(base, key=lambda m: -np.mean([np.mean([N['heat'][l][d][m] for l in LEARNERS]) for d in ds]))
    for i, m in enumerate(order[::-1]):
        v = np.array([np.mean([N['heat'][l][d][m] for l in LEARNERS]) for d in ds])
        sg = np.array([tab[f'{d}|{m}']['p'] < 0.05 and tab[f'{d}|{m}']['better'] for d in ds])
        jit = (np.random.default_rng(i).uniform(size=len(v)) - 0.5) * 0.36
        ax.scatter(v[sg], i + jit[sg], s=46, color=COL[m], edgecolor='white', lw=0.8, zorder=3)
        ax.scatter(v[~sg], i + jit[~sg], s=46, facecolor='white', edgecolor=COL[m], lw=1.6, zorder=3)
        med = np.mean(v)
        ax.plot([med, med], [i - 0.36, i + 0.36], color=INK, lw=2.6, zorder=4, solid_capstyle='round')
        ax.text(80, i, f'{med:.1f}', va='center', ha='left', fontsize=13, color=INK2)
    ax.set_xscale('symlog', linthresh=1, linscale=0.6)
    ax.set_xlim(-0.6, 160); ax.set_xticks([0, 1, 3, 10, 30]); ax.set_xticklabels(['0', '1', '3', '10', '30'])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.axvline(0, color=INK2, lw=1.2, ls='--', zorder=1)
    ax.set_yticks(range(len(order))); ax.set_yticklabels([NAME[m] for m in order[::-1]])
    ax.set_ylim(-0.6, len(order) - 0.4); ax.grid(axis='y', visible=False)
    ax.set_xlabel('Brier reduction by EXAM (%)')
    title(ax, '(b) Reduction on each dataset')
    save(fig, 'fig_stats')


def tilt_curves(sub='raw'):
    from analyze_rev import rec
    runs = {}
    for f in sorted(glob.glob(os.path.join(ROOT, sub, '*.json'))):
        r = json.load(open(f)); runs.setdefault(r['dataset'], []).append(r['seed'])
    out = {}
    for learners, tag in [(LEARNERS, 'both'), (['FasterRisk'], 'FasterRisk'), (['AutoScore'], 'AutoScore')]:
        out[tag] = {}
        for c in ['MCAR@0.4', 'MAR@0.4', 'MNAR-normal@0.4', 'MNAR-abnormal@0.4', 'MNAR-mixed@0.4']:
            rel = []
            for d, seeds in runs.items():
                if len(seeds) < 20 and '--partial' not in sys.argv:
                    continue
                per = []
                for l in learners:
                    for s in seeds:
                        R = rec(d, s)
                        y = R['y'].astype(float); tl = R[f'{l}|{c}|tilt'].astype(float)
                        per.append(np.mean((tl - y[None, :]) ** 2, 1))
                b = np.mean(per, 0)
                rel.append(100 * (b - b[DELTAS.index(0)]) / b[DELTAS.index(0)])
            out[tag][c] = np.mean(rel, 0)
    return out


TILT_CACHE = os.path.join(ROOT, 'tilt_curves.json')


def get_tilt_curves():
    S_ = json.load(open(os.path.join(ROOT, 'rev_summary.json')))
    return {k: {c: np.array(v) for c, v in d.items()} for k, d in S_['tilt_curves'].items()}


MECH5 = ['MCAR@0.4', 'MAR@0.4', 'MNAR-normal@0.4', 'MNAR-abnormal@0.4', 'MNAR-mixed@0.4']


def fig_mechanisms(N, S):
    fig, axs = row([0.95, 1.18, 1.17])
    ax = axs[0]
    TC = get_tilt_curves()['both']
    for c in MECH5:
        v = TC[c]
        ax.plot(DELTAS, v, color=MECH[c][1], lw=MLW[c], ls=MLS[c], marker=MMK[c], ms=MMS[c], mec='white', mew=0.8, zorder=ZM[c])
        k = int(np.argmin(v))
        ax.plot(DELTAS[k], v[k], marker='*', color=MECH[c][1], ms=15, mec='white', mew=1.0, zorder=3)
    ax.axvline(0, ls='--', color=INK2, lw=1.2, zorder=1)
    ax.set_yscale('symlog', linthresh=10, linscale=1.3); ax.set_ylim(-12, 200); ax.set_yticks([-10, 0, 10, 100])
    ax.set_yticklabels(['−10', '0', '10', '100']); ax.set_xticks([-4, -2, 0, 2, 4])
    ax.set_xlabel('Tilt δ'); ax.set_ylabel('Brier change (%)')
    title(ax, '(a) Tilt path')
    ax = axs[1]
    LT = S['label_tiers']
    cs = ['MNAR-normal@0.4', 'MNAR-abnormal@0.4', 'MNAR-mixed@0.4']
    BASE = [m for m in CARD_METHODS if m != 'EXAM']
    tiers = []
    for c in cs:
        fr, ad = LT[c]['free_mean'], LT[c]['adapt_mean']
        tiers.append([min(fr[m] for m in BASE), fr['EXAM'], min(ad[m + '+shift'] for m in BASE), ad['EXAM-tilt']])
    tiers = np.array(tiers)
    ys = np.array([0, 1, 2.5, 3.5])
    hb = 0.27
    for i, c in enumerate(cs):
        ax.barh(ys + (i - 1) * hb, tiers[i], height=hb * 0.9, color=MECH[c][1], zorder=2)
    ax.axhline(1.75, color='#94a3b8', lw=1.2, ls='--', zorder=1)
    xmax = tiers.max() * 1.08
    ax.set_xlim(0, xmax); ax.set_xticks([t for t in [0, 10, 20, 30, 40] if t <= xmax])
    ax.set_yticks(ys); ax.set_yticklabels(['best\ncompetitor', 'EXAM', 'best competitor\n+ shift', 'EXAM\n+ tilt'], fontsize=12.5, linespacing=0.95)
    for t in [ax.get_yticklabels()[1], ax.get_yticklabels()[3]]:
        t.set_fontweight('bold'); t.set_color(INK)
    ax.set_ylim(3.95, -0.45)
    ax.set_xlabel('Excess Brier score (%)'); ax.grid(axis='y', visible=False)
    title(ax, '(b) Outcome labels')
    ax = axs[2]
    LB = S['label_budget']
    bud = ['25', '50', '100', '200', '400', 'half']
    for c in ['MNAR-normal@0.4', 'MNAR-abnormal@0.4']:
        ax.plot(range(len(bud)), [LB[c]['budgets'][b]['MICE-MI+shift'] for b in bud], marker='^', ls='--', color=MECH[c][1],
                ms=8, mfc='white', mec=MECH[c][1], mew=1.6, lw=1.9, zorder=2)
        ax.plot(range(len(bud)), [LB[c]['budgets'][b]['EXAM-tilt'] for b in bud], marker='o', color=MECH[c][1], ms=8, mec='white', lw=2.6, zorder=3)
    ax.set_xticks(range(len(bud))); ax.set_xticklabels(['25', '50', '100', '200', '400', 'all'], fontsize=12)
    ax.set_xlabel('Labeled records'); ax.set_ylabel('Excess Brier (%)')
    ax.set_ylim(0, ax.get_ylim()[1] * 1.05); ax.set_yticks([t for t in [0, 10, 20, 30, 40] if t <= ax.get_ylim()[1]])
    title(ax, '(c) Number of labels')
    top_legend(fig, [Line2D([], [], color=MECH[c][1], lw=2.4, ls=MLS[c], marker=MMK[c], ms=7, mec='white', label=MECH[c][0]) for c in MECH5] +
               [Line2D([], [], color=INK2, marker='o', mec='white', lw=2.4, label='EXAM + tilt'),
                Line2D([], [], color=INK2, marker='^', mfc='white', mec=INK2, mew=1.6, ls='--', lw=1.9, label='MICE-MI + shift')], fs=11.5, cs=0.45, hl=1.7)
    save(fig, 'fig_mechanisms')


def fig_natural(S):
    NT = S['natural']
    fig, axs = row([1.05, 1, 1], h=3.15)
    lollipop(axs[0], NT['brier_aff_7'])
    title(axs[0], '(a) Brier rank')
    ds = NT['datasets']
    order = sorted(range(len(ds)), key=lambda i: np.mean([NT['certified'][ds[i]][l] for l in LEARNERS]))
    ys = np.arange(len(ds))
    ax = axs[1]
    for j, (l, col) in enumerate([('FasterRisk', '#6d3aed'), ('AutoScore', '#c4b5fd')]):
        ax.barh(ys + (0.5 - j) * 0.4, [100 * NT['certified'][ds[i]][l] for i in order], height=0.38, color=col, zorder=2)
    ax.set_yticks(ys); ax.set_yticklabels([PRETTY[ds[i]] for i in order])
    ax.set_xlim(0, 100); ax.set_xticks([0, 25, 50, 75, 100]); ax.set_xlabel('With certificate (%)')
    ax.set_ylim(-0.6, len(ds) - 0.4); ax.grid(axis='y', visible=False)
    title(ax, '(b) Certificates')
    ax = axs[2]
    F = NT['free_brier']; ad = NT['exam_shift_vs_tilt']
    for r, i in enumerate(order):
        d = ds[i]
        tch = NT['tilt_change'][i]
        sch = 100 * (ad['shift'][i] - F[d]['EXAM']) / F[d]['EXAM']
        ax.barh(r, tch, height=0.55, color='#ea580c' if NT['median_delta'][d] > 0 else '#0d9488' if NT['median_delta'][d] < 0 else '#94a3b8',
                zorder=2)
        ax.plot([sch], [r], marker='s', color=INK2, ms=7.5, mec='white', zorder=3)
    ax.axvline(0, color=COL['EXAM'], lw=2)
    ax.set_yticks(ys); ax.set_yticklabels([])
    ax.set_ylim(-0.6, len(ds) - 0.4)
    ax.set_xlabel('Brier change (%)'); ax.grid(axis='y', visible=False)
    title(ax, '(c) With labels')
    top_legend(fig, [Line2D([], [], color='#6d3aed', lw=7, label='FasterRisk'), Line2D([], [], color='#c4b5fd', lw=7, label='AutoScore'),
                     Line2D([], [], color='#ea580c', lw=7, label=r'tilt, $\hat\delta>0$'), Line2D([], [], color='#0d9488', lw=7, label=r'tilt, $\hat\delta<0$'),
                     Line2D([], [], marker='s', color=INK2, lw=0, ms=8, mec='white', label='logit shift')])
    save(fig, 'fig_natural')


def fig_sources(N, S):
    fig, axs = row([1.0, 1.05, 1.15], h=2.85)
    ax = axs[0]
    ks = ['1', '2', '5', '10', '20', '50']; xx = [1, 2, 5, 10, 20, 50]
    ax.fill_between(xx, [N['mi_conv_ci'][k]['lo'] for k in ks], [N['mi_conv_ci'][k]['hi'] for k in ks], color=COL['MICE-MI'], alpha=0.14, lw=0)
    ax.plot(xx, [N['mi_conv_ci'][k]['mean'] for k in ks], marker='^', color=COL['MICE-MI'], mec='white')
    ax.axhline(N['mi_conv_ci']['EXAM(MI marginals)']['mean'], ls='--', color='#8b5cf6', lw=1.9)
    ax.axhline(0, color=COL['EXAM'], lw=2.6)
    ax.set_xscale('log'); ax.set_xticks([1, 10, 50]); ax.set_xticklabels(['1', '10', '50'])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel('Imputations K'); ax.set_ylabel('Brier above EXAM (%)')
    title(ax, '(a) Sampling error')
    ax = axs[1]
    A = N['ablation']
    abl = [('EXAM-plug', 'plug-in\nrisk', '#a78bfa'), ('EXAM-noaux', 'scorecard\nitems only', '#7c3aed'), ('Marginal', 'marginal\npoints', COL['Marginal'])]
    for k, (m, nm, col) in enumerate(abl):
        r = 100 * (np.array(A[m]['ratios']) - 1)
        jit = (np.random.default_rng(k).uniform(size=len(r)) - 0.5) * 0.42
        ax.scatter(r, k + jit, s=30, color=col, alpha=0.85, edgecolor='white', lw=0.7, zorder=3)
        g = A[m]['gmean']
        ax.plot([g, g], [k - 0.34, k + 0.34], color=INK, lw=3, zorder=4, solid_capstyle='round')
    ax.axvline(0, color=COL['EXAM'], lw=2.4, zorder=1)
    ax.set_xscale('symlog', linthresh=1, linscale=0.5)
    ax.set_xticks([0, 1, 3, 10, 30]); ax.set_xticklabels(['0', '1', '3', '10', '30'])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    rmax = max(100 * (np.max(A[m]['ratios']) - 1) for m, _, _ in abl)
    ax.set_xlim(-0.5, max(45, rmax * 1.25))
    ax.set_yticks(range(3)); ax.set_yticklabels([nm for _, nm, _ in abl], fontsize=13, linespacing=0.95); ax.set_ylim(2.6, -0.6)
    ax.set_xlabel('Brier above EXAM (%)'); ax.grid(axis='y', visible=False)
    title(ax, '(b) Ablations')
    ax = axs[2]
    T = S['timing']
    items = [('MICE-MI', T['methods_ms_per_1000']['MICE-MI'], COL['MICE-MI']), ('kNN', T['methods_ms_per_1000']['kNN'], COL['kNN']),
             ('MissForest', T['methods_ms_per_1000']['MissForest'], COL['MissForest']), ('MICE', T['methods_ms_per_1000']['MICE'], COL['MICE']),
             ('EXAM', T['methods_ms_per_1000']['EXAM (FasterRisk)'], COL['EXAM']),
             ('+ certificate', T['FasterRisk']['certificate'], '#a78bfa'), ('+ flip prob.', T['FasterRisk']['flip'], '#a78bfa'),
             ('+ next item', T['FasterRisk']['next_item_per_1000_uncertified'], '#a78bfa')]
    for i, (nm, v, col) in enumerate(items[::-1]):
        ax.plot([v['min'], v['max']], [i, i], color=col, lw=3.2, alpha=0.45, solid_capstyle='round')
        ax.plot(v['median'], i, marker='o', color=col, ms=8.5, mec='white', mew=1.1)
    ax.set_xscale('log'); ax.set_yticks(range(len(items))); ax.set_yticklabels([n for n, _, _ in items[::-1]], fontsize=12.5)
    for t in ax.get_yticklabels()[:3]:
        t.set_color('#7c3aed')
    ax.set_xlim(min(v['min'] for _, v, _ in items) / 2.5, max(v['max'] for _, v, _ in items) * 2.5)
    lo_, hi_ = ax.get_xlim()
    ax.set_xticks([10.0 ** k for k in range(int(np.ceil(np.log10(lo_))), int(np.floor(np.log10(hi_))) + 1) if k % 2 == 1])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel('ms per 1,000 records'); ax.grid(axis='y', visible=False)
    ax.set_ylim(-0.6, len(items) - 0.4)
    title(ax, '(c) Prediction time')
    top_legend(fig, [Line2D([], [], color=COL['EXAM'], lw=2.8, label='EXAM'),
                     Line2D([], [], color=COL['MICE-MI'], marker='^', mec='white', label='MICE-MI, K imputations'),
                     Line2D([], [], color='#8b5cf6', ls='--', lw=1.9, label='convolution of MI cell frequencies')])
    save(fig, 'fig_sources')


def fig_distribution(N):
    fig, axs = row([1, 1, 1])
    ax = axs[0]
    for j, (l, col) in enumerate([('FasterRisk', '#6d3aed'), ('AutoScore', '#c4b5fd')]):
        ax.bar(np.arange(10) * 0.1 + 0.05 + (j - 0.5) * 0.042, N['pit_density'][l], width=0.04, color=col, zorder=2)
    ax.axhline(1, ls='--', color=INK2, lw=1.3)
    ax.set_xlabel('Randomized PIT'); ax.set_ylabel('Density'); ax.set_ylim(0, 1.3)
    ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(['0', '0.5', '1'])
    title(ax, '(a) Score distribution')
    ax = axs[1]
    b = N['pflip_bins']
    sp, sf, n = np.array(b['sp']), np.array(b['sf']), np.array(b['n'])
    ok = n > 0
    ax.plot([0, 100], [0, 100], ls='--', color=INK2, lw=1.3)
    ax.scatter(100 * sp[ok] / n[ok], 100 * sf[ok] / n[ok], s=30 + 300 * n[ok] / n.max(), color=COL['EXAM'], alpha=0.75,
               edgecolor='white', lw=1, zorder=3)
    ax.set_xlim(-3, 103); ax.set_ylim(-3, 103); ax.set_xticks([0, 50, 100]); ax.set_yticks([0, 50, 100])
    ax.set_xlabel('Predicted (%)'); ax.set_ylabel('Observed (%)')
    title(ax, '(b) Flip probability')
    ax = axs[2]
    rates = ['MCAR@0.1', 'MCAR@0.2', 'MCAR@0.3', 'MCAR@0.4', 'MCAR@0.5', 'MCAR@0.6']
    x = [10, 20, 30, 40, 50, 60]
    for l, ls in [('FasterRisk', '-'), ('AutoScore', '--')]:
        for key_, mk_, col_ in [('cert_l', 'o', COL['EXAM']), ('flip_l', 's', '#ea8a00')]:
            hollow = l == 'AutoScore'
            ax.plot(x, [100 * N['dist'][c][key_][l]['mean'] for c in rates], ls=ls, marker=mk_, color=col_, lw=2.2,
                    mfc='white' if hollow else col_, mec=col_ if hollow else 'white', mew=1.7 if hollow else 1.0, ms=8, zorder=3 if hollow else 2)
    ax.set_xticks([10, 30, 50]); ax.set_xlabel('Missing rate (%)'); ax.set_ylabel('Records (%)')
    ax.set_ylim(0, ax.get_ylim()[1])
    title(ax, '(c) Certificates')
    from matplotlib.legend_handler import HandlerTuple
    hs = [(Line2D([], [], color='#6d3aed', lw=7), Line2D([], [], color=INK2, lw=2, marker='o', mec='white', ms=7)),
          (Line2D([], [], color='#c4b5fd', lw=7), Line2D([], [], color=INK2, lw=2, ls='--', marker='o', mfc='white', mec=INK2, mew=1.5, ms=7)),
          Line2D([], [], color=COL['EXAM'], marker='o', mec='white', lw=2.2), Line2D([], [], color='#ea8a00', marker='s', mec='white', lw=2.2)]
    fig.legend(hs, ['FasterRisk', 'AutoScore', 'certificate', 'flip rate'], loc='outside upper center', ncol=4,
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)}, handlelength=2.6, fontsize=13, columnspacing=1.3)
    save(fig, 'fig_distribution')


def fig_acquisition(N, S):
    fig, axs = row([1, 1, 1])
    V = S['voi']
    pols = [('Random', 'random', '#94a3b8', 's'), ('MaxRange', 'point range', '#f59e0b', 'D'), ('MaxVariance', 'point variance', '#0284c7', '^'),
            ('EXAM-VOI', 'EXAM rule', COL['EXAM'], 'o'), ('EXAM-VOI-upd', 'updated rule', '#c026d3', '*')]
    ax = axs[0]
    for p, nm, col, mk in pols:
        if p == 'EXAM-VOI-upd':
            ax.plot(np.arange(5) + 0.09, 100 * np.array(V[p]['disagree']), marker='*', ls='none', ms=15, mfc='none', mec=col, mew=1.8, zorder=5)
        else:
            ax.plot(np.arange(5) + PDG[p], 100 * np.array(V[p]['disagree']), marker=mk, color=col, mec='white', ms=7.5, ls=PLS[p],
                    lw=2.6 if p == 'EXAM-VOI' else 2.1, zorder=3 if p == 'EXAM-VOI' else 2)
    ax.set_yscale('log'); ax.set_xticks(range(5)); ax.set_xlabel('Measured items'); ax.set_ylabel('Disagreement (%)')
    ax.set_ylim(0.07, ax.get_ylim()[1] * 1.3); ax.set_yticks([0.1, 1, 10])
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, p: f'{v:g}'))
    title(ax, '(a) Item by item')
    ax = axs[1]
    TH = S['thresholds']
    mults = ['0.5', '0.75', '1.0', '1.5', '2.0']
    ax.plot(range(5), [100 * TH[m]['disagree_before'] for m in mults], marker='x', color=INK2, ms=8, mew=2)
    for p, nm, col, mk in pols[:4]:
        ax.plot(range(5), [100 * TH[m]['disagree_after'][p] for m in mults], marker=mk, color=col, mec='white', ms=7.5, ls=PLS[p],
                lw=2.6 if p == 'EXAM-VOI' else 2.1, zorder=3 if p == 'EXAM-VOI' else 2)
    ax.set_xticks(range(5)); ax.set_xticklabels(['0.5', '0.75', '1', '1.5', '2'])
    ax.set_ylim(0, ax.get_ylim()[1])
    ax.set_xlabel('Threshold / prevalence'); ax.set_ylabel('Disagreement (%)')
    title(ax, '(b) Thresholds')
    ax = axs[2]
    pr = np.array(N['voi']['block_pairs']); dom = N['voi']['block_domain']
    lim = [0, 100 * pr.max() * 1.1]
    ax.fill_between(lim, [0, 0], lim, color='#ede9fe', zorder=0)
    ax.plot(lim, lim, ls='--', color=INK2, lw=1.2)
    for (a, b), dd in zip(pr, dom):
        ax.plot(100 * a, 100 * b, marker='o' if dd == 'clinical' else 'D', color=COL['EXAM'] if dd == 'clinical' else '#0d9488',
                alpha=0.9, ms=8, mec='white', zorder=3)
    ax.legend([Line2D([], [], marker='o', color=COL['EXAM'], lw=0, ms=8), Line2D([], [], marker='D', color='#0d9488', lw=0, ms=7.5)],
              ['clinical', 'credit'], loc='upper left', fontsize=12.5, handletextpad=0.2, borderaxespad=0.2)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel('Point-range rule (%)'); ax.set_ylabel('EXAM rule (%)')
    title(ax, '(c) One measurement')
    h = [(Line2D([], [], marker='*', ls='none', ms=15, mfc='none', mec=col, mew=1.8, label=nm) if p == 'EXAM-VOI-upd' else
          Line2D([], [], marker=mk, color=col, mec='white', ms=7.5, ls=PLS[p], lw=2.2, label=nm)) for p, nm, col, mk in pols] + \
        [Line2D([], [], marker='x', color=INK2, mew=2, label='no measurement')]
    top_legend(fig, h, fs=12, hl=1.8, cs=0.6)
    save(fig, 'fig_acquisition')


def fig_dependence(S):
    Y = S['synth']; D = S['dependence']
    rs = sorted(Y, key=float); x = [float(r) for r in rs]
    fig, axs = row([1, 1, 1.05])
    meths = [('EXAM', 'EXAM'), ('EXAM-seq', 'EXAM, sequential'), ('Indep-true', 'true marginals, independent'), ('Joint-true', 'true joint')]
    for ax, key, yl, tt in [(axs[0], 'cov90', 'Coverage (%)', '(a) 90% intervals'),
                            (axs[1], 'ece_flip', 'Error (pp)', '(b) Flip calibration')]:
        for k_, (m, nm) in enumerate(meths):
            mu = np.array([Y[r][m][key]['mean'] for r in rs]) * 100
            lo = np.array([Y[r][m][key]['lo'] for r in rs]) * 100; hi = np.array([Y[r][m][key]['hi'] for r in rs]) * 100
            xd = np.array(x) + DODGE[k_]
            ax.errorbar(xd, mu, yerr=[mu - lo, hi - mu], fmt='none', ecolor=COL[m], elinewidth=1.3, alpha=0.7, capsize=0, zorder=1)
            ax.plot(xd, mu, marker=MARK[m], color=COL[m], mec='white', ms=11 if m == 'Joint-true' else 7.5,
                    ls=DLS[m], lw=2.6 if m == 'EXAM' else 2.1, zorder=3 if m == 'EXAM' else 2)
        if key == 'cov90':
            ax.axhline(90, color=INK2, ls=':', lw=1.2); ax.set_ylim(80, 93)
        ax.set_xticks([0, 0.4, 0.8]); ax.set_xticklabels(['0', '0.4', '0.8']); ax.set_xlabel('Item correlation r given A'); ax.set_ylabel(yl)
        title(ax, tt)
    axs[1].set_ylim(0, max(axs[1].get_ylim()[1], 3))
    ax = axs[2]
    lab = ['<1.05', '1.05–\n1.15', '1.15–\n1.3', '≥1.3']
    for j, (c, ls, mfc) in enumerate([('MCAR@0.4', '-', COL['EXAM']), ('Panel@0.4', '-.', 'white')]):
        v = [100 * s_['cov90'] if s_['n'] > 0 else np.nan for s_ in D[c]['strata']]
        ax.plot(np.arange(4), v, marker='o', color=COL['EXAM'], ls=ls, ms=10, mfc=mfc, mec=COL['EXAM'] if mfc == 'white' else 'white',
                mew=1.8 if mfc == 'white' else 1.2, lw=2.4, zorder=3 + j)
    ax.axhline(90, color=INK2, ls=':', lw=1.2)
    ax.set_ylim(80, 93); ax.set_xlim(-0.4, 3.4)
    ax.set_xticks(range(4)); ax.set_xticklabels(lab, fontsize=11.5)
    ax.set_xlabel('Variance ratio V'); ax.set_ylabel('Coverage (%)')
    ax.grid(axis='x', visible=False)
    title(ax, '(c) EXAM on real data')
    h = [Line2D([], [], marker=MARK[m], color=COL[m], mec='white', ls=DLS[m], lw=2.4, ms=11 if m == 'Joint-true' else 7.5,
                label=nm) for m, nm in meths]
    h += [Line2D([], [], color=COL['EXAM'], marker='o', mec='white', ms=9, lw=2.4, label='MCAR, real data'),
          Line2D([], [], color=COL['EXAM'], marker='o', mfc='white', mec=COL['EXAM'], mew=1.8, ms=9, ls='-.', lw=2.4, label='grouped, real data')]
    top_legend(fig, h, ncol=3, fs=12.5, hl=2.3)
    save(fig, 'fig_dependence')


# ================================================================================================ supplementary figures
def figS_ranks(S):
    fig = plt.figure(figsize=(W, 3.6))
    gs = fig.add_gridspec(1, 2, wspace=0.75)
    st = S['statistics']['MCAR@0.4']
    ax = fig.add_subplot(gs[0, 0]); lollipop(ax, st['auc']['datasets14']); title(ax, '(a) AUROC rank')
    ax = fig.add_subplot(gs[0, 1]); lollipop(ax, st['logloss']['datasets14']); title(ax, '(b) Log-loss rank')
    save(fig, 'figS_ranks')


def figS_heat_learners(N, S):
    fig, axs = row([1, 1], h=5.0)
    base = [m for m in CARD_METHODS if m != 'EXAM']
    tabl = S['statistics']['MCAR@0.4']['brier']['corrected_t_learner']['table']
    for k, l in enumerate(LEARNERS):
        M = np.array([[N['heat'][l][d][m] for m in base] for d in N['datasets']])
        sig = [[tabl[f'{d}|{l}|{m}']['p'] < 0.05 and tabl[f'{d}|{l}|{m}']['better'] for m in base] for d in N['datasets']]
        heatmap(axs[k], M, [PRETTY[d] for d in N['datasets']], [NAME[m] for m in base], sig, fs=10.5, rot=45)
        if k == 1:
            axs[k].set_yticklabels([])
        title(axs[k], f'({"ab"[k]}) {l}')
    save(fig, 'figS_heat_learners')


def figS_tilt(N, S):
    fig, axs = row([1, 1])
    ax = axs[0]
    TC = get_tilt_curves()
    for c in MECH5:
        ax.plot(DELTAS, TC['FasterRisk'][c], color=MECH[c][1], lw=2.2, marker=MMK[c], ms=6, mec='white', mew=0.8, zorder=ZM[c])
        ax.plot(DELTAS, TC['AutoScore'][c], color=MECH[c][1], lw=1.7, ls='--', marker=MMK[c], ms=6, mfc='white', mec=MECH[c][1], mew=1.2, zorder=ZM[c])
    ax.axvline(0, ls='--', color=INK2, lw=1.1); ax.set_ylim(-16, 30); ax.set_xticks([-4, -2, 0, 2, 4])
    ax.set_xlabel('Tilt δ'); ax.set_ylabel('Brier change (%)')
    title(ax, '(a) Tilt path by learner')
    ax = axs[1]
    LT = S['label_tiers']
    for i, c in enumerate(MECH5):
        v = list(LT[c]['median_delta'].values())
        vals, cnt = np.unique(v, return_counts=True)
        ax.scatter(vals, [i] * len(vals), s=45 * cnt, color=MECH[c][1], alpha=0.85, edgecolor='white')
    ax.axvline(0, ls='--', color=INK2, lw=1.1)
    ax.set_yticks(range(len(MECH5))); ax.set_yticklabels([MECH[c][0] for c in MECH5]); ax.set_ylim(len(MECH5) - 0.5, -0.5)
    ax.set_xlabel('Median fitted δ per dataset'); ax.grid(axis='y', visible=False)
    title(ax, '(b) Fitted tilt')
    top_legend(fig, [Line2D([], [], color=MECH[c][1], lw=2.4, marker=MMK[c], ms=7, mec='white', label=MECH[c][0]) for c in MECH5] +
               [Line2D([], [], color=INK2, lw=2.4, label='FasterRisk'), Line2D([], [], color=INK2, lw=1.7, ls='--', label='AutoScore')], fs=12, cs=0.9, hl=2.0)
    save(fig, 'figS_tilt')


def figS_cells(N):
    fig, ax = plt.subplots(1, 1, figsize=(W * 0.72, 3.7))
    ll = N['cell_ll']
    ds = sorted(N['datasets'], key=lambda d: ll['cell'][d])
    for i, d in enumerate(ds):
        vals = [ll['mi'][d], ll['cell-noaux'][d], ll['cell'][d]]
        ax.plot([min(vals), max(vals)], [i, i], color='#cbd5e1', lw=4, solid_capstyle='round', zorder=1)
        ax.plot(ll['cell'][d], i, marker='o', color=COL['EXAM'], ms=9, mec='white', zorder=2)
        ax.plot(ll['cell-noaux'][d], i, marker='s', color='#a78bfa', ms=8, mec='white', zorder=3)
        ax.plot(ll['mi'][d], i, marker='^', color='#0284c7', ms=8, mec='white', zorder=4)
    ax.set_yticks(range(len(ds))); ax.set_yticklabels([PRETTY[d] for d in ds], fontsize=12.5)
    ax.set_xlabel('Log-likelihood per missing item'); ax.grid(axis='y', visible=False)
    ax.legend([Line2D([], [], marker='o', color=COL['EXAM'], lw=0), Line2D([], [], marker='s', color='#a78bfa', lw=0),
               Line2D([], [], marker='^', color='#0284c7', lw=0)], ['EXAM', 'scorecard items only', 'imputation frequencies'], fontsize=12,
              loc='lower center', bbox_to_anchor=(0.45, 1.0), ncol=3, columnspacing=1.0, handletextpad=0.2, borderaxespad=0.2)
    save(fig, 'figS_cells')


def main():
    N = json.load(open(os.path.join(ROOT, 'paper_numbers.json')))
    S = json.load(open(os.path.join(ROOT, 'rev_summary.json')))
    which = [a for a in sys.argv[1:] if not a.startswith('--')] or ['overview', 'stats', 'mechanisms', 'natural', 'sources', 'distribution',
                                                                    'acquisition', 'dependence', 'S_ranks', 'S_heat', 'S_tilt', 'S_cells']
    F = {'overview': lambda: fig_overview(N), 'stats': lambda: fig_stats(N, S), 'mechanisms': lambda: fig_mechanisms(N, S),
         'natural': lambda: fig_natural(S), 'sources': lambda: fig_sources(N, S), 'distribution': lambda: fig_distribution(N),
         'acquisition': lambda: fig_acquisition(N, S), 'dependence': lambda: fig_dependence(S), 'S_ranks': lambda: figS_ranks(S),
         'S_heat': lambda: figS_heat_learners(N, S), 'S_tilt': lambda: figS_tilt(N, S), 'S_cells': lambda: figS_cells(N)}
    for w in which:
        try:
            F[w](); print('ok', w)
        except Exception:
            import traceback; traceback.print_exc(); print('FAILED', w)


if __name__ == '__main__':
    main()
