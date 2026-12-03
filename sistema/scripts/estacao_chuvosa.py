"""Início e fim da estação chuvosa por estado e safra (acumulado anômalo de Liebmann) e teste do mecanismo do atraso
com a posição da safrinha dentro da estação: início tardio → soja e milho mais tardios → menos estação para o milho."""
import os, sys, numpy as np, pandas as pd
os.environ.setdefault('B', '1000')
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'analise_sistema.py')).read().split('# ------------------------------------------------------------------ R1')[0].replace("resultados/analise_sistema.log", "resultados/estacao_chuvosa.log"))
Z = np.load('dados/clima_diario_celulas.npz'); datas = pd.to_datetime(Z['datas']); cel = [tuple(c) for c in Z['cel']]; P = Z['P'].copy()
for i in range(P.shape[0]):
    m = np.isnan(P[i]) | (P[i] < -900)
    if m.any(): P[i, m] = np.interp(np.flatnonzero(m), np.flatnonzero(~m), P[i, ~m])
idx = {c: i for i, c in enumerate(cel)}
w = pd.read_csv('dados/pesos_municipais.csv', dtype={'uf': str}); w['clat'] = np.floor(w.lat) + 0.5; w['clon'] = np.floor(w.lon) + 0.5
COD = {'MT': 51, 'PR': 41, 'MS': 50, 'GO': 52, 'SP': 35, 'MG': 31}
rows = []
for uf, cod in COD.items():
    q = w[w.uf == str(cod)].groupby(['clat', 'clon'])['Milho (em grão)'].sum().reset_index()
    q = q[q.apply(lambda r: (r.clat, r.clon) in idx, axis=1) & (q['Milho (em grão)'] > 0)]
    pe = (P[[idx[(a, b)] for a, b in zip(q.clat, q.clon)]] * (q['Milho (em grão)'] / q['Milho (em grão)'].sum()).values[:, None]).sum(0)
    s = pd.Series(pe, index=datas); pbar = s.mean()
    for ano in range(1990, 2026):
        h = s[pd.Timestamp(ano - 1, 7, 1):pd.Timestamp(ano, 7, 31)]; A = (h - pbar).cumsum()
        ini = A[pd.Timestamp(ano - 1, 8, 1):pd.Timestamp(ano - 1, 12, 31)].idxmin()
        fim = A[pd.Timestamp(ano, 2, 1):pd.Timestamp(ano, 7, 15)].idxmax()
        rows.append(dict(uf=uf, ano=ano, inicio=(ini - pd.Timestamp(ano - 1, 8, 1)).days, fim_lieb=(fim - pd.Timestamp(ano, 2, 1)).days, duracao=(fim - ini).days))
E = pd.DataFrame(rows); E.to_csv('dados/estacao_chuvosa.csv', index=False)
log(E.groupby('uf')[['inicio', 'fim_lieb', 'duracao']].agg(['mean', 'std']).round(0).to_string())
d2 = prepara('conab2').merge(E, on=['uf', 'ano']); d2 = padroniza(d2, ['inicio', 'fim_lieb', 'duracao'])
log('corr (dentro do estado):', d2[['inicio_z', 'fim_lieb_z', 'fim_chuvas_z', 'chuva_dias_colheita_z', 'P_flo_z', 'E_fill_z']].corr().round(2).to_string())
out = []
def roda(rot, d, cols):
    tab, n, r2 = boot(d, cols); tab['modelo'] = rot; tab['n'] = n; tab['r2'] = r2; out.append(tab); log(rot, n, round(r2, 2)); log(tab.round(2).to_string(index=False))
roda('system model with Liebmann end', d2, ['fim_lieb_z', 'P_flo_z', 'E_fill_z', 'chuva_dias_colheita_z'])
roda('onset + end + flowering rain + heat', d2, ['inicio_z', 'fim_lieb_z', 'P_flo_z', 'E_fill_z'])
roda('onset + end + flowering rain + heat + harvest rain', d2, ['inicio_z', 'fim_lieb_z', 'P_flo_z', 'E_fill_z', 'chuva_dias_colheita_z'])
roda('season length + flowering rain + heat', d2, ['duracao_z', 'P_flo_z', 'E_fill_z'])
for a, b in [(1990, 2007), (2008, 2025)]:
    dd = d2[(d2.ano >= a) & (d2.ano <= b)].copy(); cols0 = ['inicio', 'fim_lieb', 'P_flo', 'E_fill', 'chuva_dias_colheita']
    dd = padroniza(dd.drop(columns=[c + '_z' for c in cols0]), cols0)
    roda(f'onset + end + flowering rain + heat + harvest rain, {a}-{b}', dd, [c + '_z' for c in cols0])
# soja: o início tardio atrasa/prejudica a soja nos mesmos estados?
s = prepara('ibge'); s6 = s[(s.cultura == 'soja') & s.uf.isin(SEIS)].merge(E, on=['uf', 'ano']); s6 = padroniza(s6, ['inicio'])
roda('soybean (six states) ~ onset', s6, ['inicio_z'])
# área da safrinha responde ao início da estação?
da = d2[d2.area > 0].copy(); da['ly'] = np.log(da.area); roda('second-crop area ~ onset', da, ['inicio_z'])
pd.concat(out).to_csv('resultados/estacao_chuvosa.csv', index=False); LOG.close()
