"""Overview figure of EXAM (Figure 1 of the manuscript), drawn with matplotlib from a worked toy record.

The record has two observed scorecard items (Age, +2 points; Smoking, +1 point) and two missing items (Systolic BP with
points 0/1/2 and a lab marker with points 0/3). Every bar, dot, and curve below is computed from the cell probabilities
of this record, the convolution, the risk link, the tilt, and Eq. (12), so the picture matches the method exactly."""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle, FancyArrowPatch

OUT = os.path.join(os.path.dirname(__file__), '..', 'figs_rev')
plt.rcParams.update({'font.family': 'Inter', 'mathtext.fontset': 'custom', 'mathtext.rm': 'Inter',
                     'mathtext.it': 'Inter:italic', 'mathtext.bf': 'Inter:bold', 'mathtext.sf': 'Inter',
                     'pdf.fonttype': 42, 'ps.fonttype': 42})

INK, INK2, MUTED = '#0f172a', '#334155', '#64748b'
PUR, PUR_L, PUR_M, PUR_D, PUR_BG = '#6d3aed', '#c4b5fd', '#a78bfa', '#3b0764', '#f5f3ff'
RED, BORDER, GRID = '#f43f5e', '#e2e8f0', '#cbd5e1'
OBS = '#111827'

# ---------------------------------------------------------------- the toy record
S_OBS = 3                                   # Age +2, Smoking +1
BP_PTS, BP_Q = np.array([0, 1, 2]), np.array([0.45, 0.38, 0.17])
LAB_PTS, LAB_Q = np.array([0, 3]), np.array([0.72, 0.28])
A_, B_ = -4.948, 0.835                      # risk link R(s) = sigma(a + b s)
TAU = 0.45
R = lambda s: 1 / (1 + np.exp(-(A_ + B_ * np.asarray(s, float))))


def dist(items, s0=S_OBS):
    f = {s0: 1.0}
    for pts, q in items:
        g = {}
        for s, p in f.items():
            for v, w in zip(pts, q):
                g[s + v] = g.get(s + v, 0) + p * w
        f = g
    ss = np.array(sorted(f)); return ss, np.array([f[s] for s in ss])


SS, PS = dist([(BP_PTS, BP_Q), (LAB_PTS, LAB_Q)])
RHAT = float(np.sum(PS * R(SS))); DHAT = int(RHAT >= TAU)


def pflip(ss, ps):
    d = int(np.sum(ps * R(ss)) >= TAU)
    return float(np.sum(ps * ((R(ss) >= TAU).astype(int) != d)))


def tilt(pts, q, d):
    pt = (pts - pts.min()) / max(1, pts.max() - pts.min()); w = q * np.exp(d * pt); return w / w.sum()


def voi(j):
    items = [(BP_PTS, BP_Q), (LAB_PTS, LAB_Q)]
    pts, q = items[j]; other = items[1 - j]
    return float(sum(qc * pflip(*dist([other], S_OBS + v)) for v, qc in zip(pts, q)))


EVOI = [voi(0), voi(1)]
DELTA = np.linspace(-9, 9, 181)
TPATH = np.array([np.sum(dist([(BP_PTS, tilt(BP_PTS, BP_Q, d)), (LAB_PTS, tilt(LAB_PTS, LAB_Q, d))])[1] *
                         R(dist([(BP_PTS, BP_Q), (LAB_PTS, LAB_Q)])[0])) for d in DELTA])
SMIN, SMAX = int(SS.min()), int(SS.max())

# ---------------------------------------------------------------- drawing helpers
FW, FH = 16.0, 7.05
KS = 0.66    # physical size of one drawing unit (in); smaller values enlarge all text relative to the drawing
fig = plt.figure(figsize=(FW * KS, FH * KS))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, FW); ax.set_ylim(0, FH); ax.axis('off')


def rbox(x, y, w, h, fc='white', ec=BORDER, lw=1.2, r=0.12, ls='-', z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))


def T(x, y, s, size=13, color=INK, weight='normal', ha='left', va='center', z=5, style='normal'):
    ax.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va=va, zorder=z, fontstyle=style)


def arrow(x0, y0, x1, y1, color=MUTED, lw=1.4, ms=10):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=ms, color=color, lw=lw, zorder=4))


def chevron(x, y, h=0.5):
    ax.plot([x - 0.1, x + 0.1, x - 0.1], [y + h / 2, y, y - h / 2], color=PUR_L, lw=3.2, solid_capstyle='round', solid_joinstyle='round', zorder=3)


def header(x, y, n, s):
    ax.add_patch(Circle((x + 0.22, y), 0.17, fc=PUR, ec='none', zorder=5))
    T(x + 0.22, y - 0.005, str(n), 11.5, 'white', 'bold', 'center')
    T(x + 0.5, y, s, 15, INK, 'bold')


def formula(x, y, w, s, size=12.5):
    rbox(x, y - 0.17, w, 0.34, fc=PUR_BG, ec='#ddd6fe', lw=1.0, r=0.08)
    T(x + w / 2, y, s, size, INK, ha='center')


def bars(x0, base, width, heights, colors, gap=0.08, labels=None, lab_y=None, size=12):
    k = len(heights)
    bw = (width - gap * (k - 1)) / k
    for i, (hh, col) in enumerate(zip(heights, colors)):
        ax.add_patch(Rectangle((x0 + i * (bw + gap), base), bw, hh, fc=col, ec='none', zorder=3))
        if labels is not None:
            T(x0 + i * (bw + gap) + bw / 2, lab_y, labels[i], size, INK2, ha='center')
    return bw


SHADES = [PUR_L, PUR_M, PUR, '#5b21b6', '#4c1d95', PUR_D]
top_y, top_h = 3.62, 3.33
PX = [0.1, 4.08, 8.06, 12.04]; PW = 3.78
for i, x in enumerate(PX):
    rbox(x, top_y, PW, top_h, ec=BORDER, lw=1.3, r=0.16)
    if i < 3:
        chevron(x + PW + 0.1, top_y + top_h / 2)

# ---------------------------------------------------------------- (1) missing items
x = PX[0]
header(x + 0.08, 6.67, 1, 'Missing items')
rbox(x + 0.12, 4.26, PW - 0.24, 2.12, fc='#fafafe', ec=BORDER, lw=1.0, r=0.1)
T(x + 0.3, 6.18, 'Item', 11.5, MUTED); T(x + PW - 0.3, 6.18, 'Points per cell', 11.5, MUTED, ha='right')
rows = [('Age', 'obs', ['0', '+1', '+2'], 2), ('Systolic BP', 'mis', ['?', '?', '?'], None), ('Lab marker', 'mis', ['?', '?'], None),
        ('Smoking', 'obs', ['0', '+1'], 1)]
for r_, (nm, kind, cells, hit) in enumerate(rows):
    yy = 5.78 - r_ * 0.43
    if kind == 'mis':
        rbox(x + 0.18, yy - 0.19, PW - 0.36, 0.38, fc=PUR_BG, ec='none', r=0.07)
    T(x + 0.3, yy, nm, 13.5, PUR if kind == 'mis' else INK, 'semibold' if kind == 'mis' else 'normal')
    for k, cv in enumerate(cells[::-1]):
        cx = x + PW - 0.52 - k * 0.42
        kk = len(cells) - 1 - k
        if kind == 'mis':
            rbox(cx - 0.16, yy - 0.15, 0.32, 0.3, fc='white', ec=PUR_M, lw=1.2, ls=(0, (2, 1.5)), r=0.06, z=4)
            T(cx, yy, '?', 12, PUR, 'bold', 'center')
        else:
            on = kk == hit
            rbox(cx - 0.16, yy - 0.15, 0.32, 0.3, fc=OBS if on else '#eef0f4', ec='none', r=0.06, z=4)
            T(cx, yy, cv, 11.5, 'white' if on else MUTED, 'bold' if on else 'normal', 'center')
rbox(x + 0.3, 4.03, 0.26, 0.22, fc=OBS, ec='none', r=0.04); T(x + 0.66, 4.14, 'observed', 11.5, INK2)
rbox(x + 1.95, 4.03, 0.26, 0.22, fc='white', ec=PUR_M, ls=(0, (2, 1.5)), r=0.04); T(x + 2.08, 4.14, '?', 10, PUR, 'bold', 'center')
T(x + 2.31, 4.14, 'missing', 11.5, INK2)
formula(x + 0.15, 3.82, PW - 0.3, r'$s_{\mathrm{obs}}=\Sigma_{j\in\mathcal{J}\cap\mathcal{O}}\;p_j(c_j(x_j))$')

# ---------------------------------------------------------------- (2) cell probabilities
x = PX[1]
header(x + 0.08, 6.67, 2, 'Cell probabilities')
T(x + 0.25, 6.3, 'Observed inputs', 11.5, MUTED)
for (nm, xx, w, dark) in [('Age', 0.16, 0.58, True), ('Smoking', 0.82, 1.0, True), ('Other inputs', 1.9, 1.74, False)]:
    rbox(x + xx, 5.86, w, 0.3, fc=OBS if dark else '#e8ebf2', ec='none', r=0.05)
    T(x + xx + w / 2, 6.01, nm, 10.5, 'white' if dark else INK2, 'semibold', 'center')
    arrow(x + xx + w / 2, 5.84, x + xx + w / 2, 5.6, ms=8)
rbox(x + 0.22, 5.0, PW - 0.44, 0.58, fc='#4c1d95', ec='none', r=0.1)
T(x + PW / 2, 5.38, r'Cell model  $q_j(c\mid x_{\mathrm{obs}})$', 13, 'white', 'bold', 'center')
T(x + PW / 2, 5.15, 'any set of observed inputs', 11, '#ddd6fe', ha='center')
arrow(x + 1.0, 4.98, x + 1.0, 4.82, color=PUR_M, ms=8); arrow(x + 2.8, 4.98, x + 2.8, 4.82, color=PUR_M, ms=8)
T(x + 1.0, 4.66, 'Systolic BP', 12, PUR, 'bold', 'center'); T(x + 2.8, 4.66, 'Lab marker', 12, PUR, 'bold', 'center')
sc = 0.52
bars(x + 0.45, 4.2, 1.1, BP_Q * sc, [PUR_M, PUR_M, PUR], labels=['0', '+1', '+2'], lab_y=4.09, size=11)
bars(x + 2.4, 4.2, 0.8, LAB_Q * sc, [PUR_M, PUR], labels=['0', '+3'], lab_y=4.09, size=11)
ax.plot([x + 0.38, x + 1.62], [4.2, 4.2], color=GRID, lw=1, zorder=2); ax.plot([x + 2.33, x + 3.27], [4.2, 4.2], color=GRID, lw=1, zorder=2)
formula(x + 0.15, 3.82, PW - 0.3, r'$\pi_j(v)=\Sigma_{p_j(c)=v}\;q_j(c\mid x_{\mathrm{obs}})$')

# ---------------------------------------------------------------- (3) score convolution
x = PX[2]
header(x + 0.08, 6.67, 3, 'Score convolution')
ax.add_patch(Rectangle((x + 0.45, 6.02), 0.12, 0.32, fc=OBS, ec='none', zorder=3))
T(x + 0.51, 5.86, r'$e_{s_{\mathrm{obs}}}$', 12, INK2, ha='center')
T(x + 0.9, 6.12, r'$*$', 16, PUR, ha='center')
bars(x + 1.15, 6.02, 0.7, BP_Q * 0.7, [PUR_M, PUR_M, PUR], gap=0.06)
T(x + 1.5, 5.86, r'$\pi_{\mathrm{BP}}$', 12, INK2, ha='center')
T(x + 2.15, 6.12, r'$*$', 16, PUR, ha='center')
for v, q_ in zip(LAB_PTS, LAB_Q):
    ax.add_patch(Rectangle((x + 2.42 + v * 0.2, 6.02), 0.14, q_ * 0.45, fc=PUR_M if v == 0 else PUR, ec='none', zorder=3))
T(x + 2.78, 5.86, r'$\pi_{\mathrm{Lab}}$', 12, INK2, ha='center')
arrow(x + 3.3, 6.15, x + 3.3, 5.5, color=PUR_M, ms=8)
T(x + 0.3, 5.5, r'$P(S=s\mid x_{\mathrm{obs}})$', 13, INK)
nb = len(SS); bw = 0.38; gx = 0.1; bx0 = x + 0.45
hmax = 0.72 / PS.max()
for i, (s_, p_) in enumerate(zip(SS, PS)):
    ax.add_patch(Rectangle((bx0 + i * (bw + gx), 4.27), bw, p_ * hmax, fc=SHADES[min(i, 5)], ec='none', zorder=3))
    T(bx0 + i * (bw + gx) + bw / 2, 4.15, str(int(s_)), 12, INK2, ha='center')
x0b, x1b = bx0 + bw / 2, bx0 + (nb - 1) * (bw + gx) + bw / 2
ax.plot([x0b, x0b, x1b, x1b], [5.04, 5.11, 5.11, 5.04], color=RED, lw=1.5, zorder=4)
T((x0b + x1b) / 2, 5.14, r'score range $[s_{\min}, s_{\max}]$', 11.5, RED, ha='center', va='bottom')
formula(x + 0.15, 3.82 - 0.0, PW - 0.3, r'$e_{s_{\mathrm{obs}}}*\pi_{j_1}*\cdots*\pi_{j_m}$')

# ---------------------------------------------------------------- (4) expected risk
x = PX[3]
header(x + 0.08, 6.67, 4, 'Expected risk')
gx0, gx1, gy0, gy1 = x + 0.55, x + PW - 0.2, 4.35, 6.2
smin_, smax_ = 0.0, 12.0
X_ = lambda s: gx0 + (np.asarray(s, float) - smin_) / (smax_ - smin_) * (gx1 - gx0)
Y_ = lambda r: gy0 + np.asarray(r, float) * (gy1 - gy0)
ax.plot([gx0, gx0], [gy0, gy1], color=GRID, lw=1.2, zorder=2); ax.plot([gx0, gx1], [gy0, gy0], color=GRID, lw=1.2, zorder=2)
ss_ = np.linspace(smin_, smax_, 200)
ax.plot(X_(ss_), Y_(R(ss_)), color=PUR_L, lw=6, alpha=0.45, solid_capstyle='round', zorder=3)
ax.plot(X_(ss_), Y_(R(ss_)), color=PUR, lw=2.2, zorder=4)
for s_, p_ in zip(SS, PS):
    ax.scatter([X_(s_)], [Y_(R(s_))], s=30 + 320 * p_, color=PUR, edgecolor='white', lw=1.2, zorder=6)
ax.plot([gx0, gx1], [Y_(TAU)] * 2, ls='--', color=MUTED, lw=1.1, zorder=2)
T(gx0 - 0.12, Y_(TAU), r'$\tau$', 13, RED, ha='right')
ax.plot([gx0, gx1 - 0.6], [Y_(RHAT)] * 2, ls=':', color=PUR, lw=1.4, zorder=2)
ax.scatter([gx0], [Y_(RHAT)], marker='D', s=46, color=PUR, zorder=7)
T(gx1 - 0.5, Y_(RHAT), r'$\hat r$', 13, PUR, ha='left')
T(gx0 - 0.12, gy1, '1', 11.5, INK2, ha='right'); T(gx0 - 0.12, gy0, '0', 11.5, INK2, ha='right')
T(gx1 - 0.05, gy1 + 0.17, r'$R(s)=\sigma(a+bs)$', 12.5, PUR, ha='right')
T((gx0 + gx1) / 2, gy0 - 0.17, 'score  $s$', 11.5, MUTED, ha='center')
formula(x + 0.15, 3.82, PW - 0.3, r'$\hat r=\Sigma_s\;P(S=s\mid x_{\mathrm{obs}})\,R(s)$')
arrow(PX[3] + PW / 2, 3.63, PX[3] + PW / 2, 3.33, color=PUR_M, ms=11)

# ---------------------------------------------------------------- outputs
rbox(0.1, 0.08, FW - 0.2, 3.2, fc='#f8f9fc', ec=BORDER, lw=1.3, r=0.16)
T(0.3, 2.98, 'Outputs of the same scorecard', 15, INK, 'bold')
T(5.75, 2.98, 'all computed from the score distribution, without sampling', 12, MUTED)
QX = [0.3, 4.22, 8.14, 12.06]; QW = 3.62
for qx in QX:
    rbox(qx, 0.22, QW, 2.5, fc='white', ec=BORDER, lw=1.1, r=0.12)

# hard interval and certificate
x = QX[0]
T(x + 0.18, 2.48, 'Hard interval', 13.5, INK, 'bold')
for k_, (lab, lo, hi, col) in enumerate([('certificate', 0.06, 0.38, '#059669'), ('no certificate', 0.2, 0.86, PUR)]):
    yy = 1.85 - k_ * 0.62
    T(x + 0.3, yy + 0.2, lab, 12, col, 'semibold')
    ax.plot([x + 0.3, x + QW - 0.3], [yy, yy], color='#e5e7eb', lw=6, solid_capstyle='round', zorder=2)
    a_, b_ = x + 0.3 + lo * (QW - 0.6), x + 0.3 + hi * (QW - 0.6)
    ax.plot([a_, b_], [yy, yy], color=PUR if k_ else PUR, lw=6, solid_capstyle='round', zorder=3)
    tx = x + 0.3 + 0.8 * (QW - 0.6)
    ax.plot([tx, tx], [yy - 0.16, yy + 0.16], color=RED, lw=2.2, zorder=4)
    T(tx, yy + 0.27, r'$\tau$', 12, RED, ha='center')
formula(x + 0.15, 0.48, QW - 0.3, r'$R(s_{\min})\;\leq\;R(S)\;\leq\;R(s_{\max})$')

# flip probability
x = QX[1]
T(x + 0.18, 2.48, 'Flip probability', 13.5, INK, 'bold')
side = R(SS) >= TAU
bx0 = x + 0.4; bw = 0.4; gx = 0.08
hmax = 1.15 / PS.max()
for i, (s_, p_) in enumerate(zip(SS, PS)):
    ax.add_patch(Rectangle((bx0 + i * (bw + gx), 0.82), bw, p_ * hmax, fc=RED if side[i] != DHAT else PUR_L, ec='none', zorder=3))
ax.plot([bx0 - 0.05, bx0 + nb * (bw + gx)], [0.82, 0.82], color=GRID, lw=1, zorder=2)
kcut = int(np.argmax(side)) if side.any() else nb
xc = bx0 + kcut * (bw + gx) - gx / 2
ax.plot([xc, xc], [0.8, 2.2], ls='--', color=RED, lw=1.4, zorder=4)
T(xc + 0.08, 2.12, r'$R(s)\geq\tau$', 11.5, RED)
T(bx0, 2.12, r'decision $\hat d$', 11.5, PUR)
formula(x + 0.15, 0.48, QW - 0.3, r'$P_{\mathrm{flip}}=P(\mathbf{1}[R(S)\geq\tau]\neq\hat d\mid x_{\mathrm{obs}})$', size=12)

# tilt path
x = QX[2]
T(x + 0.18, 2.48, 'MNAR tilt path', 13.5, INK, 'bold')
gx0, gx1, gy0, gy1 = x + 0.75, x + QW - 0.2, 1.0, 2.05
lo_r, hi_r = R(SMIN), R(SMAX)
Xd = lambda d: gx0 + (d - DELTA.min()) / (DELTA.max() - DELTA.min()) * (gx1 - gx0)
Yr = lambda r: gy0 + (r - lo_r) / (hi_r - lo_r) * (gy1 - gy0)
ax.plot([gx0, gx1], [Yr(hi_r)] * 2, ls=':', color=PUR_M, lw=1.2); ax.plot([gx0, gx1], [Yr(lo_r)] * 2, ls=':', color=PUR_M, lw=1.2)
T(gx0 - 0.08, Yr(hi_r), r'$R(s_{\max})$', 11, PUR, ha='right'); T(gx0 - 0.08, Yr(lo_r), r'$R(s_{\min})$', 11, PUR, ha='right')
ax.plot(Xd(DELTA), Yr(TPATH), color=PUR_L, lw=6, alpha=0.45, zorder=3); ax.plot(Xd(DELTA), Yr(TPATH), color=PUR, lw=2.2, zorder=4)
r0 = float(TPATH[np.argmin(np.abs(DELTA))])
ax.scatter([Xd(0)], [Yr(r0)], s=60, facecolor='white', edgecolor=PUR, lw=2, zorder=6)
T(Xd(0) + 0.12, Yr(r0) - 0.14, r'MAR, $\delta=0$', 11.5, PUR_D, 'semibold')
T(gx0 + 0.05, 0.83, r'$\delta\to-\infty$', 11, INK2); T(gx1 - 0.05, 0.83, r'$\delta\to+\infty$', 11, INK2, ha='right')
formula(x + 0.15, 0.48, QW - 0.3, r'$q_j^{\delta}(c\mid x_{\mathrm{obs}})\propto q_j(c\mid x_{\mathrm{obs}})\,e^{\delta\tilde p_j(c)}$', size=12)

# next item
x = QX[3]
T(x + 0.18, 2.48, 'Next item to measure', 13.5, INK, 'bold')
T(x + 0.18, 2.17, r'expected $P_{\mathrm{flip}}$ after measuring', 11, MUTED)
jbest = int(np.argmin(EVOI))
for k_, (nm, v) in enumerate(zip(['Systolic BP', 'Lab marker'], EVOI)):
    yy = 1.72 - k_ * 0.5
    T(x + 0.18, yy, nm, 12.5, INK, 'semibold')
    ax.plot([x + 2.05, x + QW - 0.2], [yy, yy], color='#e5e7eb', lw=7, solid_capstyle='round', zorder=2)
    L_ = 2.05 + v / max(EVOI) * (QW - 0.2 - 2.05) * 0.9
    ax.plot([x + 2.05, x + L_], [yy, yy], color=PUR if k_ == jbest else PUR_L, lw=7, solid_capstyle='round', zorder=3)
    T(x + 2.05, yy + 0.2, f'{v:.2f}', 10.5, MUTED)
T(x + QW - 0.2, 1.72 - jbest * 0.5 - 0.28, r'$\uparrow$ measure next', 11.5, PUR, 'bold', ha='right')
formula(x + 0.15, 0.48, QW - 0.3, r'$j^{*}=\arg\min_{j\in\mathcal{M}}\;\mathrm{E}_{c\sim q_j}[P_{\mathrm{flip}}\mid C_j=c]$', size=12)

os.makedirs(OUT, exist_ok=True)
fig.savefig(os.path.join(OUT, 'fig1_method.pdf'), bbox_inches='tight', pad_inches=0.02)
fig.savefig(os.path.join(OUT, 'fig1_method.png'), bbox_inches='tight', pad_inches=0.02, dpi=110)
print('toy record: P(S) =', dict(zip(SS.tolist(), np.round(PS, 3).tolist())), 'r_hat =', round(RHAT, 3), 'P_flip =', round(pflip(SS, PS), 3),
      'expected P_flip after measuring =', np.round(EVOI, 3).tolist())
