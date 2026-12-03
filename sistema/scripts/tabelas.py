"""Gera as tabelas (markdown) do manuscrito e do suplemento a partir dos CSV de resultados."""
import os, numpy as np, pandas as pd
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
R = pd.read_csv('resultados/analise_sistema.csv'); X = pd.read_csv('resultados/analise_extra.csv'); H = pd.read_csv('resultados/hiperparametro_ridge.csv')
def s(v, d=1): return ('+' if v > 0 else '−' if v < 0 else '') + f'{abs(v):.{d}f}'
def c(r, d=1):
    t = f'{s(r.slope, d)} ({s(r.lo, d)} to {s(r.hi, d)})'
    return f'**{t}**' if (r.lo > 0 or r.hi < 0) else t
G = [('second-crop maize (CONAB, 6 states)', 'Second-crop maize (6 states, CONAB)'), ('first-crop maize South (CONAB, RS+SC)', 'First-crop maize, South (RS, SC; CONAB)'),
     ('soybean South (IBGE)', 'Soybean, South (PR, SC, RS; IBGE)'), ('soybean Centre-North (IBGE)', 'Soybean, Centre-North (13 states; IBGE)')]
L = {'P': 'Rainfall', 'E': 'Heat (EDD)', 'G': 'Soil wetness', 'T': 'Tmax'}; F = {'est': 'Establishment', 'flo': 'Flowering', 'fill': 'Grain filling'}
def joint(modelo, v1, v2):
    o = [f'| Crop group (n; R²) | Phase | {L[v1]} | {L[v2]} |', '|---|---|---|---|']
    for k, rot in G:
        x = R[(R.analise == 'R1') & (R.serie == k) & (R.modelo == modelo)].set_index('var')
        for i, f in enumerate(F):
            o.append(f"| {rot + f' ({int(x.n.iloc[0])}; {x.r2.iloc[0]:.2f})' if i == 0 else ''} | {F[f]} | {c(x.loc[f'{v1}_{f}_z'])} | {c(x.loc[f'{v2}_{f}_z'])} |")
    return '\n'.join(o)
T = {}
T['T1'] = joint('rain+EDD', 'P', 'E')
# T2: safrinha — modelo parcimonioso e testes do atraso
N = {'fim_chuvas_z': 'End of the rainy season', 'P_flo_z': 'Rainfall at flowering', 'E_fill_z': 'Heat (EDD) at grain filling', 'chuva_dias_colheita_z': 'Rain days at soybean harvest'}
x = X[X.modelo == 'parsimonious quad'].set_index('var')
o = ['| Model | Term | Slope (95% interval) |', '|---|---|---|']
for i, v in enumerate(N): o.append(f"| {'System model (n = 205; R² = %.2f)' % x.r2.iloc[0] if i == 0 else ''} | {N[v]} | {c(x.loc[v])} |")
y = R[(R.analise == 'R2') & (R.modelo == 'harvest rain days × end of rains')].set_index('var')
for i, (v, rot) in enumerate([('chuva_dias_colheita_z', 'Rain days at soybean harvest'), ('fim_chuvas_z', 'End of the rainy season'), ('HxF', 'Interaction')]):
    o.append(f"| {'Sowing-delay test: interaction' if i == 0 else ''} | {rot} | {c(y.loc[v])} |")
y = R[R.analise == 'R2area'].iloc[0]; o.append(f'| Sowing-delay test: second-crop area | Rain days at soybean harvest | {c(y)} |')
y = X[X.modelo == 'second crop ~ soybean anomaly + climate'].set_index('var'); o.append(f"| Coupling with the preceding soybean | Soybean yield anomaly (same state and season) | {c(y.loc['anom_soja_z'])} |")
T['T2'] = '\n'.join(o)
# T3: pareada
o = ['| Phase | Variable | Second-crop maize (CONAB) | Total maize (IBGE) |', '|---|---|---|---|']
a = R[(R.analise == 'R3') & (R.serie == 'CONAB second crop')].set_index('var'); b = R[(R.analise == 'R3') & (R.serie == 'IBGE total maize')].set_index('var')
for v in 'PE':
    for f in F: o.append(f"| {F[f]} | {L[v]} | {c(a.loc[f'{v}_{f}_z'])} | {c(b.loc[f'{v}_{f}_z'])} |")
o.append(f'| R² |  | {a.r2.iloc[0]:.2f} | {b.r2.iloc[0]:.2f} |'); T['T3'] = '\n'.join(o)
# T4: ONI
o = ['| Crop group | Variable | Establishment | Flowering | Grain filling | Yield (% per °C) |', '|---|---|---|---|---|---|']
for k, rot in G:
    yv = R[(R.analise == 'R6yield') & (R.serie == k)].iloc[0]
    yv2 = yv.copy(); yv2[['slope', 'lo', 'hi']] = 100 * (np.exp(yv[['slope', 'lo', 'hi']].astype(float) / 100) - 1)
    for i, v in enumerate(['P', 'G', 'E']):
        z = R[(R.analise == 'R6clima') & (R.serie == k)].set_index('modelo')
        o.append(f"| {rot.split(' (')[0] if i == 0 else ''} | {L[v]} | " + ' | '.join(c(z.loc[f'{v}_{f}_z'], 2) for f in F) + f" | {c(yv2) if i == 0 else ''} |")
T['T4'] = '\n'.join(o)
# Suplemento
T['S2a'] = joint('soilwet+EDD', 'G', 'E'); T['S2b'] = joint('rain+Tmax', 'P', 'T')
def sens(analise, ordem, rot):
    o = ['| Crop group | Variant | ' + ' | '.join(f'{L[v]}, {F[f].lower()}' for v in 'PE' for f in F) + ' |', '|---|---|' + '---|' * 6]
    for k, r_ in [G[0], G[2], G[3]]:
        for i, m in enumerate(ordem):
            x = R[(R.analise == analise) & (R.serie == k) & (R.modelo == m)].set_index('var')
            if len(x) == 0 or 'P_est_z' not in x.index or 'E_est_z' not in x.index: continue
            o.append(f"| {r_.split(' (')[0] if i == 0 else ''} | {rot[m]} | " + ' | '.join(c(x.loc[f'{v}_{f}_z']) for v in 'PE' for f in F) + ' |')
    return '\n'.join(o)
T['S3'] = sens('R4detrend', ['quad', 'lin', 'cub', 'loess', 'diff'], {'quad': 'Quadratic (main)', 'lin': 'Linear', 'cub': 'Cubic', 'loess': 'LOESS', 'diff': 'First differences'})
T['S4'] = sens('R4window', ['sowing -15 d', 'sowing +15 d', 'equal cell weights'], {'sowing -15 d': 'Sowing 15 d earlier', 'sowing +15 d': 'Sowing 15 d later', 'equal cell weights': 'Equal cell weights'})
w = R[(R.analise == 'R4window') & R.modelo.str.contains('rain\\+Tmax')]
o = ['| Windows | ' + ' | '.join(f'{L[v]}, {F[f].lower()}' for v in 'PT' for f in F) + ' |', '|---|' + '---|' * 6]
for m, rot in [('fixed calendar months, rain+Tmax', 'Fixed calendar months (Jan–Feb, Mar–Apr, May–Jun)'), ('calendar+thermal time, rain+Tmax', 'State sowing date and thermal time (this study)')]:
    x = w[w.modelo == m].set_index('var'); o.append(f'| {rot} | ' + ' | '.join(c(x.loc[f'{v}_{f}_z']) for v in 'PT' for f in F) + ' |')
T['S4b'] = '\n'.join(o)
o = ['| Crop group | State (n) | ' + ' | '.join(f'{L[v]}, {F[f].lower()}' for v in 'PE' for f in F) + ' |', '|---|---|' + '---|' * 6]
for k, r_ in [G[0], G[2], G[3]]:
    xs = R[(R.analise == 'R5state') & (R.serie == k)]
    for i, uf in enumerate(sorted(xs.modelo.unique())):
        x = xs[xs.modelo == uf].set_index('var'); o.append(f"| {r_.split(' (')[0] if i == 0 else ''} | {uf} ({int(x.n.iloc[0])}) | " + ' | '.join(c(x.loc[f'{v}_{f}_z']) for v in 'PE' for f in F) + ' |')
    lo = R[(R.analise == 'R5loso') & (R.serie == k)].groupby('var').slope.agg(['min', 'max'])
    o.append('|  | Range leaving one state out | ' + ' | '.join(f"{s(lo.loc[f'{v}_{f}_z', 'min'])} to {s(lo.loc[f'{v}_{f}_z', 'max'])}" for v in 'PE' for f in F) + ' |')
    mx = R[(R.analise == 'R5mixed') & (R.serie == k)].set_index('var')
    o.append('|  | Mixed model, fixed slope [SD of state slopes] | ' + ' | '.join(c(mx.loc[f'{v}_{f}_z']) + (f" [{mx.loc[f'{v}_{f}_z', 're_sd']:.1f}]" if not np.isnan(mx.loc[f'{v}_{f}_z', 're_sd']) else '') for v in 'PE' for f in F) + ' |')
T['S5'] = '\n'.join(o)
x = X[X.modelo.str.startswith('parsimonious')]
rot = lambda m: m.replace('parsimonious ', '').replace('quad', 'Quadratic trend (main)').replace('lin', 'Linear trend').replace('loess', 'LOESS trend').replace('diff', 'First differences').replace('sowing -15 d', 'Sowing 15 d earlier').replace('sowing +15 d', 'Sowing 15 d later').replace('equal weights', 'Equal cell weights').replace('without', 'Without')
o = ['| Variant (n) | ' + ' | '.join(N.values()) + ' | R² |', '|---|---|---|---|---|---|']
for m in x.modelo.unique():
    y = x[x.modelo == m].set_index('var'); o.append(f'| {rot(m)} ({int(y.n.iloc[0])}) | ' + ' | '.join(c(y.loc[v]) for v in N) + f' | {y.r2.iloc[0]:.2f} |')
T['S6'] = '\n'.join(o)
sk = R[R.analise == 'R7'].set_index('serie').slope
hp = H.pivot(index='alpha', columns='grupo', values='skill'); cols = ['second-crop maize', 'first-crop maize South', 'soybean South', 'soybean Centre-North']
o = ['| Ridge penalty (α) | Second-crop maize | First-crop maize, South | Soybean, South | Soybean, Centre-North |', '|---|---|---|---|---|']
o.append('| Chosen by internal cross-validation (main) | ' + ' | '.join(f'{sk[k]:.2f}' for k in [G[0][0], G[1][0], G[2][0], G[3][0]]) + ' |')
for a_, r_ in hp.iterrows(): o.append(f'| {a_:g} | ' + ' | '.join(f'{r_[k]:.2f}' for k in cols) + ' |')
T['S7'] = '\n'.join(o)
# S1 calendário
Fz = pd.read_csv('dados/painel_fases.csv'); Fz = Fz[Fz.ano >= 1990]
o = ['| Crop | State | Central sowing date (day/month) | Days from sowing to silking, mean (SD) | Days from sowing to maturity, mean (SD) | End of the rainy season, days after 1 March, mean (SD) |', '|---|---|---|---|---|---|']
for g, rot_, ufs in [('maize second crop', 'Second-crop maize', ['MT', 'PR', 'MS', 'GO', 'SP', 'MG']), ('maize first crop (South)', 'First-crop maize', ['RS', 'SC']),
                     ('soybean South', 'Soybean', ['PR', 'SC', 'RS']), ('soybean Centre-North', 'Soybean', ['MT', 'MS', 'GO', 'MG', 'SP', 'BA', 'TO', 'MA', 'PI', 'PA', 'RO', 'DF', 'RR'])]:
    for uf in ufs:
        y = Fz[(Fz.grupo == g) & (Fz.uf == uf)]
        if len(y) == 0: continue
        mm, dd = y['sem'].iloc[0].split('-'); ms = g.startswith('maize')
        o.append(f"| {rot_} | {uf} | {int(dd)}/{int(mm)} | " + (f'{y.dias_sem_silk.mean():.0f} ({y.dias_sem_silk.std():.0f}) | {y.dias_sem_mat.mean():.0f} ({y.dias_sem_mat.std():.0f})' if ms else ('50–80 (fixed) | 120 (fixed)' if 'South' in g else '40–70 (fixed) | 105 (fixed)'))
                 + f" | {'%.0f (%.0f)' % (y.fim_chuvas.mean(), y.fim_chuvas.std()) if 'second' in g else '—'} |")
T['S1'] = '\n'.join(o)
import json; json.dump(T, open('resultados/tabelas.json', 'w'), ensure_ascii=False)
for k in ['T1', 'T2', 'T3', 'T4', 'S6']: print(k); print(T[k]); print()
