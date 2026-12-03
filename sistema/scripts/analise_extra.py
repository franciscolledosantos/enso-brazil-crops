"""Complementos: fim das chuvas (ENSO, sensibilidade), modelo parcimonioso da safrinha e acoplamento soja → safrinha."""
import os, sys, numpy as np, pandas as pd
sys.argv = ['x']; os.environ.setdefault('B', '1000')
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'analise_sistema.py')).read().split('# ------------------------------------------------------------------ R1')[0].replace("resultados/analise_sistema.log", "resultados/_aux.log"))
LOG = open('resultados/analise_extra.log', 'w')
out = []
d2 = prepara('conab2')
# 1 modelo parcimonioso do sistema: fim das chuvas + chuva no florescimento + calor no enchimento + dias de chuva na colheita da soja
cols = ['fim_chuvas_z', 'P_flo_z', 'E_fill_z', 'chuva_dias_colheita_z']
for met in ['quad', 'lin', 'loess', 'diff']:
    tab, n, r2 = boot(d2, cols, metodo=met); tab['modelo'] = 'parsimonious ' + met; tab['n'] = n; tab['r2'] = r2; out.append(tab)
for f, rot in [('dados/painel_fases_desl-15.csv', 'sowing -15 d'), ('dados/painel_fases_desl+15.csv', 'sowing +15 d'), ('dados/painel_fases_pesoigual.csv', 'equal weights')]:
    tab, n, r2 = boot(prepara('conab2', f), cols); tab['modelo'] = 'parsimonious ' + rot; tab['n'] = n; tab['r2'] = r2; out.append(tab)
for uf in SEIS:
    tab, n, r2 = boot(d2[d2.uf != uf], cols, B=300); tab['modelo'] = 'parsimonious without ' + uf; tab['n'] = n; tab['r2'] = r2; out.append(tab)
# 2 fim das chuvas: média (dias após 1º de março), correlação com umidade do solo no enchimento, resposta ao ONI
print('fim das chuvas (dias após 1/3) por estado:', d2.groupby('uf').fim_chuvas.agg(['mean', 'std']).round(0).to_dict('index'), file=LOG)
print('corr fim_chuvas × G_fill, P_fill, E_fill:', d2[['fim_chuvas_z', 'G_fill_z', 'P_fill_z', 'E_fill_z']].corr().iloc[0].round(2).to_dict(), file=LOG)
tab, n, r2 = boot(d2.dropna(subset=['oni_ndj']), ['oni_ndj'], yfun=lambda x: x['fim_chuvas_z'], B=1000); tab['modelo'] = 'end of rains ~ ONI (SD per degC)'; tab[['slope', 'lo', 'hi']] /= 100; tab['n'] = n; out.append(tab)
# 3 acoplamento: anomalia da safrinha × anomalia da soja no mesmo estado e safra
s = prepara('ibge'); s = s[(s.cultura == 'soja') & s.uf.isin(SEIS)].copy(); s['anom_soja'] = anomalia(s)
d2['anom_milho2'] = anomalia(d2)
j = d2.merge(s[['uf', 'ano', 'anom_soja']], on=['uf', 'ano']).dropna(subset=['anom_milho2', 'anom_soja'])
r = np.corrcoef(j.anom_soja, j.anom_milho2)[0, 1]
print('correlação anomalia soja × safrinha (mesma safra, 6 estados):', round(r, 2), 'n =', len(j), file=LOG)
j = padroniza(j, ['anom_soja']); 
tab, n, r2 = boot(j, ['anom_soja_z', 'fim_chuvas_z', 'P_flo_z', 'E_fill_z']); tab['modelo'] = 'second crop ~ soybean anomaly + climate'; tab['n'] = n; tab['r2'] = r2; out.append(tab)
# perdas conjuntas: anos com as duas culturas abaixo de -10%
j['ambas'] = (j.anom_soja < -0.10) & (j.anom_milho2 < -0.10)
print('estado-anos com soja e safrinha < -10%:', int(j.ambas.sum()), 'de', len(j), '; anos:', sorted(j[j.ambas].ano.unique().tolist()), file=LOG)
O = pd.concat(out); O.to_csv('resultados/analise_extra.csv', index=False)
LOG.close(); print(open('resultados/analise_extra.log').read())
pd.set_option('display.width', 200); print(O.round(2).to_string(index=False))
