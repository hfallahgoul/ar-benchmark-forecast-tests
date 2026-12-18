"""Figures 1 and 2: output/figures/fig_simulations.png and output/figures/fig_application.png.
Inputs: output/calib_v2/<design>_pilot_allexp/rep_075..149.json/.npz (code/run_simulations.py),
output/app/app_{vix_P5,est_P25}_z1.json/.npz (code/run_application.py), and the data (for the trading-day calendar).
Usage (from the repository root): python code/figures.py"""
import os, json, numpy as np, pandas as pd
from pathlib import Path
from importlib.machinery import SourceFileLoader
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
B = Path(__file__).resolve().parent.parent
O = B / 'output'; (O / 'figures').mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9, 'legend.fontsize': 8, 'xtick.labelsize': 7,
                     'ytick.labelsize': 7, 'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 400,
                     'savefig.bbox': 'tight', 'axes.titlelocation': 'left', 'xtick.direction': 'out', 'ytick.direction': 'out'})
CE, CT = '#1f4e8c', '#c46a1a'
_g = json.load(open(O / 'calib_v2' / 'calibration.json'))['garch']
S2 = _g['omega'] / (1 - _g['alpha'] - _g['beta'])          # unconditional innovation variance of the calibration

def bm(x, l):
    nb = len(x) // l; b = x[:nb * l].reshape(nb, l).mean(1); return l * b.var(ddof=1)

order = ['est_t', 'vix_t', 'lags25_t', 'lags99_t']
names = {'est_t': 'Estimators', 'vix_t': 'Implied\nvariance', 'lags25_t': 'Own lags\n$P=25$', 'lags99_t': 'Own lags\n$P=99$'}
sim = {}
for d in order:
    rows = []
    for r in range(75, 150):
        f = O / 'calib_v2' / f'{d}_pilot_allexp' / f'rep_{r:03d}.json'
        if not f.exists(): continue
        j = json.load(open(f)); z = np.load(str(f)[:-5] + '.npz'); T = int(j['T'])
        dE = z['dE'].astype(float); dT = z['dT'].astype(float); N = dE - dT; vN = N.var(ddof=1)
        rows.append((j['t']['dE_recB2'], j['t']['dT_recB2'], bm(dT, 4 * T) / bm(dE, 4 * T), np.sqrt(vN / 2) / S2 * bm(N, 4 * T) / vN))
    sim[d] = np.array(rows)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(width_ratios=[1.15, 1]))
rng = np.random.default_rng(0)
for i, d in enumerate(order):
    for off, col, m_, k in ((-0.18, CE, 'o', 0), (0.18, CT, '^', 1)):
        v = sim[d][:, k]; x = i + off + rng.uniform(-0.07, 0.07, len(v))
        a1.scatter(x, v, s=7, color=col, marker=m_, alpha=0.55, lw=0)
        a1.plot([i + off - 0.12, i + off + 0.12], [np.median(v)] * 2, color='black', lw=1.2, zorder=3)
a1.axhline(1.645, color='#6B6B6B', lw=0.8, ls=':')
a1.text(3.45, 1.645, '5% critical\nvalue', ha='left', va='center', fontsize=7, color='#6B6B6B')
a1.set_xticks(range(4)); a1.set_xticklabels([names[d] for d in order]); a1.set_ylabel('Null $t$-statistic')
a1.set_title(r'Size: $d^\tau$ over-rejects where the penalty dominates')
a1.legend(handles=[Line2D([], [], marker='o', ls='', color=CE, label='$d^E$'), Line2D([], [], marker='^', ls='', color=CT, label=r'$d^\tau$')],
          loc='lower right', frameon=False, ncol=2, handletextpad=0.2)
a1.set_xlim(-0.5, 4.1); a1.set_ylim(-4.6, 4.0)
a1.text(-0.18, 1.02, 'a', transform=a1.transAxes, fontweight='bold', fontsize=10)
mk = {'est_t': 'o', 'vix_t': 's', 'lags25_t': '^', 'lags99_t': 'D'}
cl = {'est_t': '#1f4e8c', 'vix_t': '#7a7a7a', 'lags25_t': '#a8a8a8', 'lags99_t': '#4d4d4d'}
for d in order:
    a2.scatter(sim[d][:, 3], sim[d][:, 2], s=10, marker=mk[d], color=cl[d], alpha=0.7, lw=0, label=names[d].replace('\n', ' '))
a2.set_xscale('log'); a2.set_yscale('log'); a2.axhline(1, color='#6B6B6B', lw=0.8, ls=':')
a2.set_xlabel(r'$\|a\|^2\hat m_n$ (overlap of the weights)'); a2.set_ylabel(r'LRV ratio $d^\tau$ / $d^E$')
a2.set_title('Efficiency: the cost grows with $\\|a\\|^2 m_n$')
fmt = FuncFormatter(lambda v, p: f'{v:g}'); a2.xaxis.set_major_formatter(fmt); a2.yaxis.set_major_formatter(fmt)
a2.legend(loc='upper left', frameon=False, handletextpad=0.2, markerscale=1.3); a2.margins(0.05)
a2.text(-0.18, 1.02, 'b', transform=a2.transAxes, fontweight='bold', fontsize=10)
fig.tight_layout(w_pad=2.0); fig.savefig(O / 'figures' / 'fig_simulations.png'); plt.close(fig)

app = SourceFileLoader('p2_application', str(B / 'code' / 'p2_application.py')).load_module()
dates = pd.to_datetime(app.load_data('vix', 'c5')[0])
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
spec = {'vix': ('a', 'Implied variance', 5, (0.98, 0.50, 'right', 'center')),
        'est': ('b', "Other estimators of the day's variance", 25, (0.02, 0.04, 'left', 'bottom'))}
for ax, enl in zip(axes, ('vix', 'est')):
    let, title, P, (tx, ty, ha, va) = spec[enl]
    j = json.load(open(O / 'app' / f'app_{enl}_P{P}_z1.json')); z = np.load(O / 'app' / f'app_{enl}_P{P}_z1.npz')
    k0 = int(np.where(dates == pd.Timestamp(j['first_forecast']))[0][0]); fd = dates[k0:k0 + j['n']]
    ax.plot(fd, np.cumsum(z['dE'].astype(float)), color=CE, lw=1.4, label='$d^E$ (encompassing)')
    ax.plot(fd, np.cumsum(z['dT'].astype(float)), color=CT, lw=1.1, ls='--', label=r'$d^\tau$ (squared error)')
    ax.axhline(0, color='#6B6B6B', lw=0.6); ax.set_title(title); ax.set_ylabel('Cumulative sum over origins')
    ax.text(tx, ty, f"final $t$: $d^E$ {j['t']['dE_recB2']:.2f}, $d^\\tau$ {j['t']['dT_recB2']:.2f}", transform=ax.transAxes,
            ha=ha, va=va, fontsize=8, color='#333333')
    ax.margins(x=0.01, y=0.06); ax.text(-0.18, 1.02, let, transform=ax.transAxes, fontweight='bold', fontsize=10)
axes[0].legend(loc='upper left', frameon=False)
fig.tight_layout(w_pad=2.5); fig.savefig(O / 'figures' / 'fig_application.png'); plt.close(fig)
print('saved output/figures/fig_simulations.png and output/figures/fig_application.png')
