"""Sensibilidade da habilidade fora da amostra ao parâmetro de regularização (ridge) e figuras da nova versão."""
import os, sys, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
os.environ.setdefault('B', '200')
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'analise_sistema.py')).read().split('# ------------------------------------------------------------------ R1')[0].replace("resultados/analise_sistema.log", "resultados/_aux.log"))
os.makedirs('figuras', exist_ok=True)
INK, INK2, MUTED, GRID, BASE = '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7'
COR = {'second-crop maize': '#eb6834', 'first-crop maize South': '#f2c14e', 'soybean South': '#2a78d6', 'soybean Centre-North': '#1baf7a'}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.edgecolor': BASE, 'axes.labelcolor': INK2, 'xtick.color': MUTED, 'ytick.color': INK2,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.5, 'savefig.dpi': 300})
ib_ = prepara('ibge')
S = {'second-crop maize': prepara('conab2'), 'first-crop maize South': prepara('conab1'),
     'soybean South': ib_[ib_.grupo == 'soybean South'].copy(), 'soybean Centre-North': ib_[ib_.grupo == 'soybean Centre-North'].copy()}
# ---------------- hiperparâmetro do ridge (habilidade deixando um ano de fora)
rows = []
for nome, d in S.items():
    d = d.dropna(subset=WH).copy()
    for alpha in [0.01, 0.1, 1, 10, 30, 100, 300, 1000]:
        e0, e1 = [], []
        for ano in sorted(d.ano.unique()):
            tr, te = d[d.ano != ano], d[d.ano == ano]
            ytr = anomalia(tr); m = ytr.notna(); fte = pd.Series(index=te.index, dtype=float)
            for k, g in tr.groupby('chave'):
                z = np.polyfit(g.ano - 2000, g.ly, 2); mk = te.chave == k; fte[te.index[mk]] = np.polyval(z, te.ano[mk] - 2000)
            r = Ridge(alpha=alpha).fit(tr.loc[m, WH], ytr[m]); e0 += list(te.ly - fte); e1 += list(te.ly - fte - r.predict(te[WH]))
        e0, e1 = np.array(e0), np.array(e1); ok = ~np.isnan(e0)
        rows.append(dict(grupo=nome, alpha=alpha, skill=1 - (e1[ok] ** 2).sum() / (e0[ok] ** 2).sum()))
H = pd.DataFrame(rows); H.to_csv('resultados/hiperparametro_ridge.csv', index=False)
print(H.pivot(index='alpha', columns='grupo', values='skill').round(3))

# ---------------- Fig. 1: calendário do sistema e janelas simuladas (média 1990–2025)
F = carrega_fases(); F = F[(F.ano >= 1990)]
fig, ax = plt.subplots(figsize=(7.2, 2.6))
lin = [('soybean Centre-North', 'MT', 'Soybean, Centre-North (MT)'), ('soybean South', 'RS', 'Soybean, South (RS)'),
       ('maize second crop', 'MT', 'Second-crop maize (MT)'), ('maize second crop', 'PR', 'Second-crop maize (PR)'), ('maize first crop (South)', 'RS', 'First-crop maize (RS)')]
import datetime as dt
def doy(m, d): return (dt.date(2001, m, d) - dt.date(2000, 9, 1)).days
for i, (g, uf, rot) in enumerate(lin):
    x = F[(F.grupo == g) & (F.uf == uf)].iloc[0]
    sm_, sd_ = map(int, x['sem'].split('-')); s0 = (dt.date(2000 if sm_ >= 8 else 2001, sm_, sd_) - dt.date(2000, 9, 1)).days
    if g.startswith('soy'):
        fl, fi = ((50, 80), (80, 120)) if 'South' in g else ((40, 70), (70, 105))
        seg = [(0, 30, 'est'), (fl[0], fl[1], 'flo'), (fi[0], fi[1], 'fill')]
    else:
        ss = F[(F.grupo == g) & (F.uf == uf)]; k = ss.dias_sem_silk.mean(); mt = ss.dias_sem_mat.mean()
        seg = [(-20 if 'second' in g else 0, 25 if 'second' in g else 30, 'est'), (k - 12, k + 12, 'flo'), (k + 12, mt, 'fill')]
    for a, b, f in seg:
        ax.barh(i, b - a, left=s0 + a, height=0.55, color=COR[g.replace('maize ', '').replace(' crop', '-crop maize') if 'maize' in g else g] if False else {'est': '#c3c2b7', 'flo': '#eb6834', 'fill': '#2a78d6'}[f], edgecolor='white', linewidth=1)
    ax.text(-5, i, rot, ha='right', va='center', fontsize=7.5, color=INK2)
fe = F[(F.grupo == 'maize second crop') & (F.uf == 'MT')].fim_chuvas
for q, ls in [(fe.quantile(0.1), ':'), (fe.median(), '-'), (fe.quantile(0.9), ':')]:
    xx = doy(3, 1) + q; ax.axvline(xx, color=INK2, lw=0.8, ls=ls)
ax.text(doy(3, 1) + fe.quantile(0.9) + 3, -0.45, 'End of the rains, MT\n(median, solid; 10th and\n90th percentiles, dotted)', fontsize=6.5, color=INK2, va='top')
meses = [(9, 'Sep'), (10, 'Oct'), (11, 'Nov'), (12, 'Dec'), (1, 'Jan'), (2, 'Feb'), (3, 'Mar'), (4, 'Apr'), (5, 'May'), (6, 'Jun'), (7, 'Jul'), (8, 'Aug')]
ax.set_xticks([doy(m, 1) if m < 9 else (dt.date(2000, m, 1) - dt.date(2000, 9, 1)).days for m, _ in meses]); ax.set_xticklabels([s for _, s in meses])
ax.set_yticks([]); ax.invert_yaxis(); ax.set_xlim(0, 365); ax.grid(axis='y', visible=False)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=c, label=f) for f, c in [('Establishment', '#c3c2b7'), ('Flowering', '#eb6834'), ('Grain filling', '#2a78d6')]], frameon=False, ncol=3, fontsize=7, loc='lower center', bbox_to_anchor=(0.5, -0.32), labelcolor=INK2)
fig.savefig('figuras/Fig1_calendar_windows.png', bbox_inches='tight', facecolor='white'); plt.close(fig)

# ---------------- Fig. 2: modelo conjunto chuva + EDD, por grupo
R = pd.read_csv('resultados/analise_sistema.csv'); r1 = R[(R.analise == 'R1') & (R.modelo == 'rain+EDD')]
MAP = {'second-crop maize (CONAB, 6 states)': 'second-crop maize', 'first-crop maize South (CONAB, RS+SC)': 'first-crop maize South',
       'soybean South (IBGE)': 'soybean South', 'soybean Centre-North (IBGE)': 'soybean Centre-North'}
lab = {'P_est_z': 'Rain, establishment', 'P_flo_z': 'Rain, flowering', 'P_fill_z': 'Rain, grain filling', 'E_est_z': 'Heat (EDD), establishment',
       'E_flo_z': 'Heat (EDD), flowering', 'E_fill_z': 'Heat (EDD), grain filling'}
fig, axs = plt.subplots(1, 4, figsize=(7.4, 2.9), sharey=True)
for ax, (s, g) in zip(axs, MAP.items()):
    x = r1[r1.serie == s].set_index('var').loc[WH]
    y = np.arange(len(WH))
    ax.hlines(y, x.lo, x.hi, color=COR[g], lw=2); ax.plot(x.slope, y, 'o', color=COR[g], ms=4.5, mec='white', mew=0.8)
    ax.axvline(0, color=BASE, lw=1); ax.set_title(g[0].upper() + g[1:], fontsize=8, loc='left', color=INK)
    ax.set_yticks(y); ax.set_yticklabels([lab[v] for v in WH]); ax.grid(axis='y', visible=False)
axs[0].invert_yaxis(); axs[0].set_ylabel(''); fig.supxlabel('Yield response (log-points per SD)', fontsize=8, color=INK2)
fig.tight_layout(); fig.savefig('figuras/Fig2_joint_model.png', bbox_inches='tight', facecolor='white'); plt.close(fig)

# ---------------- Fig. 3: safrinha — robustez do modelo parcimonioso
X = pd.read_csv('resultados/analise_extra.csv'); X = X[X.modelo.str.startswith('parsimonious')]
vars3 = ['fim_chuvas_z', 'P_flo_z', 'E_fill_z', 'chuva_dias_colheita_z']
tit = {'fim_chuvas_z': 'End of the rainy season', 'P_flo_z': 'Rain at flowering', 'E_fill_z': 'Heat (EDD) at grain filling', 'chuva_dias_colheita_z': 'Rain days at soybean harvest'}
ordem = [m for m in X.modelo.unique()]
rot = {m: m.replace('parsimonious ', '').replace('quad', 'quadratic trend (main)').replace('lin', 'linear trend').replace('loess', 'LOESS trend').replace('diff', 'first differences') for m in ordem}
fig, axs = plt.subplots(1, 4, figsize=(7.4, 3.4), sharey=True)
for ax, v in zip(axs, vars3):
    x = X[X['var'] == v].set_index('modelo').loc[ordem]; y = np.arange(len(ordem))
    cor = ['#eb6834' if 'quad' in m else '#52514e' for m in ordem]
    ax.hlines(y, x.lo, x.hi, color=cor, lw=1.6); ax.scatter(x.slope, y, c=cor, s=14, zorder=3, edgecolors='white', linewidths=0.6)
    ax.axvline(0, color=BASE, lw=1); ax.set_title(tit[v], fontsize=7.5, loc='left', color=INK)
    ax.set_yticks(y); ax.set_yticklabels([rot[m] for m in ordem], fontsize=6.8); ax.grid(axis='y', visible=False)
axs[0].invert_yaxis()
fig.supxlabel('Second-crop maize yield response (log-points per SD)', fontsize=8, color=INK2)
fig.tight_layout(); fig.savefig('figuras/Fig3_second_crop_robustness.png', bbox_inches='tight', facecolor='white'); plt.close(fig)

# ---------------- Fig. 4: comparação pareada safrinha × milho total
r3 = R[R.analise == 'R3']
fig, ax = plt.subplots(figsize=(4.2, 2.8)); y = np.arange(len(WH))
for k, (s, c, dy) in enumerate([('CONAB second crop', '#eb6834', -0.14), ('IBGE total maize', '#898781', 0.14)]):
    x = r3[r3.serie == s].set_index('var').loc[WH]
    ax.hlines(y + dy, x.lo, x.hi, color=c, lw=2); ax.plot(x.slope, y + dy, 'o', color=c, ms=4.5, mec='white', mew=0.8, label=s.replace('CONAB second crop', 'Second-crop maize (CONAB)').replace('IBGE total maize', 'Total maize (IBGE)'))
ax.axvline(0, color=BASE, lw=1); ax.set_yticks(y); ax.set_yticklabels([lab[v] for v in WH]); ax.invert_yaxis(); ax.grid(axis='y', visible=False)
ax.set_xlabel('Yield response (log-points per SD)'); ax.legend(frameon=False, fontsize=7, loc='lower center', bbox_to_anchor=(0.4, 1.0), ncol=2, labelcolor=INK2)
fig.tight_layout(); fig.savefig('figuras/Fig4_matched_series.png', bbox_inches='tight', facecolor='white'); plt.close(fig)
print('figuras ok')
