"""Sensibilidade do efeito do fim das chuvas à definição (15/11/2026): limiares de 20–50 mm em 30 dias,
janelas de 20 e 45 dias, início da busca em 15/2 e 15/3; comparação com o fim pelo acumulado anômalo (Liebmann)."""
import os, numpy as np, pandas as pd
os.environ.setdefault('B', '500')
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'analise_sistema.py')).read().split('# ------------------------------------------------------------------ R1')[0].replace("resultados/analise_sistema.log", "resultados/fim_chuvas_sensibilidade.log"))
Z = np.load('dados/clima_diario_celulas.npz'); datas = pd.to_datetime(Z['datas']); cel = [tuple(c) for c in Z['cel']]; P = Z['P'].copy()
for i in range(P.shape[0]):
    m = np.isnan(P[i]) | (P[i] < -900)
    if m.any(): P[i, m] = np.interp(np.flatnonzero(m), np.flatnonzero(~m), P[i, ~m])
idx = {c: i for i, c in enumerate(cel)}
w = pd.read_csv('dados/pesos_municipais.csv', dtype={'uf': str}); w['clat'] = np.floor(w.lat) + 0.5; w['clon'] = np.floor(w.lon) + 0.5
COD = {'MT': 51, 'PR': 41, 'MS': 50, 'GO': 52, 'SP': 35, 'MG': 31}
SER = {}
for uf, cod in COD.items():
    q = w[w.uf == str(cod)].groupby(['clat', 'clon'])['Milho (em grão)'].sum().reset_index()
    q = q[q.apply(lambda r: (r.clat, r.clon) in idx, axis=1) & (q['Milho (em grão)'] > 0)]
    SER[uf] = pd.Series((P[[idx[(a, b)] for a, b in zip(q.clat, q.clon)]] * (q['Milho (em grão)'] / q['Milho (em grão)'].sum()).values[:, None]).sum(0), index=datas)
def fim(s, ano, mm, jan, ini=(3, 1), maxd=130):
    t0 = pd.Timestamp(ano, *ini); x = s[t0:t0 + pd.Timedelta(days=maxd + jan + 5)].values
    r = np.convolve(x, np.ones(jan), 'valid')[:maxd + 1]; k = np.flatnonzero(r < mm)
    return int(k[0]) if len(k) else maxd
VAR = {'30 mm/30 d from 1 Mar (main)': (30, 30, (3, 1)), '20 mm/30 d': (20, 30, (3, 1)), '40 mm/30 d': (40, 30, (3, 1)),
       '50 mm/30 d': (50, 30, (3, 1)), '15 mm/20 d': (15, 20, (3, 1)), '45 mm/45 d': (45, 45, (3, 1)),
       '30 mm/30 d from 15 Feb': (30, 30, (2, 15)), '30 mm/30 d from 15 Mar': (30, 30, (3, 15))}
rows = []
for uf, s in SER.items():
    for ano in range(1990, 2026):
        r = dict(uf=uf, ano=ano)
        for k, (mm, jan, ini) in VAR.items(): r[k] = fim(s, ano, mm, jan, ini)
        rows.append(r)
E = pd.DataFrame(rows)
d2 = prepara('conab2'); L = pd.read_csv('dados/estacao_chuvosa.csv')
d2 = d2.merge(E, on=['uf', 'ano']).merge(L[['uf', 'ano', 'fim_lieb']], on=['uf', 'ano'])
log('corr (bruta) da reconstrução principal com fim_chuvas do painel:', round(d2[['fim_chuvas', '30 mm/30 d from 1 Mar (main)']].corr().iloc[0, 1], 3))
out = []
for k in list(VAR) + ['fim_lieb']:
    dd = padroniza(d2.rename(columns={k: 'FIM'}), ['FIM'])
    cz = dd.groupby('uf')[['FIM_z', 'fim_chuvas_z']].corr().xs('FIM_z', level=1)['fim_chuvas_z'].mean()
    for semPR in (False, True):
        de = dd[dd.uf != 'PR'] if semPR else dd
        tab, n, r2 = boot(de, ['FIM_z', 'P_flo_z', 'E_fill_z', 'chuva_dias_colheita_z'])
        t = tab[tab['var'] == 'FIM_z'].iloc[0]
        out.append(dict(definicao=('Liebmann anomalous accumulation' if k == 'fim_lieb' else k), sem_PR=semPR, n=n, slope=t.slope, lo=t.lo, hi=t.hi, p=t.p,
                        r_com_principal=cz, P_flo=tab.set_index('var').slope['P_flo_z'], E_fill=tab.set_index('var').slope['E_fill_z']))
        log(out[-1])
O = pd.DataFrame(out); O.to_csv('resultados/fim_chuvas_sensibilidade.csv', index=False); log(O.round(2).to_string(index=False))
