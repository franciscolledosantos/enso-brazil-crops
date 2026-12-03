"""Verificações pedidas na triagem: subperíodos do modelo de sistema, censura do fim das chuvas, teto de 75 dias,
correlações do proxy de colheita, soja nos seis estados, perdas conjuntas esperadas, ONI nos seis estados (soja)."""
import os, sys, numpy as np, pandas as pd
os.environ.setdefault('B', '1000')
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'analise_sistema.py')).read().split('# ------------------------------------------------------------------ R1')[0].replace("LOG = open('resultados/analise_sistema.log', 'w')", "LOG = open('resultados/analise_triagem.log', 'w')"))
d2 = prepara('conab2'); cols = ['fim_chuvas_z', 'P_flo_z', 'E_fill_z', 'chuva_dias_colheita_z']; out = []
for rot, a, b in [('1990-2007', 1990, 2007), ('2008-2025', 2008, 2025)]:
    dd = d2[(d2.ano >= a) & (d2.ano <= b)].copy()
    dd = padroniza(dd.drop(columns=[c for c in dd if c.endswith('_z')]), [c[:-2] for c in cols])
    tab, n, r2 = boot(dd, cols); tab['modelo'] = 'system model ' + rot; tab['n'] = n; tab['r2'] = r2; out.append(tab); log(rot, n, round(r2, 2)); log(tab.round(2).to_string(index=False))
log('fim_chuvas censurado (=130):', d2.groupby('uf').apply(lambda g: int((g.fim_chuvas >= 130).sum())).to_dict(), 'de', d2.groupby('uf').size().to_dict())
F = carrega_fases(); m = F[(F.grupo == 'maize second crop') & F.uf.isin(SEIS) & (F.ano >= 1990)]
log('teto de 75 dias no enchimento (dias_sem_mat - dias_sem_silk == 75):', m.groupby('uf').apply(lambda g: round(((g.dias_sem_mat - g.dias_sem_silk) >= 75).mean(), 2)).to_dict(), 'geral', round(((m.dias_sem_mat - m.dias_sem_silk) >= 75).mean(), 2))
log('DP interanual de dias até o pendoamento por estado:', m.groupby('uf').dias_sem_silk.std().round(1).to_dict())
log('corr dentro do estado: proxy × P_est, G_est; G_fill × T_fill, E_fill:', d2[['chuva_dias_colheita_z', 'P_est_z', 'G_est_z']].corr().iloc[0].round(2).to_dict(), d2[['G_fill_z', 'T_fill_z', 'E_fill_z']].corr().iloc[0].round(2).to_dict())
# sem PR (fim das chuvas censurado) já está em analise_extra; sem PR e MS:
tab, n, r2 = boot(d2[~d2.uf.isin(['PR'])], cols); log('sem PR'); log(tab.round(2).to_string(index=False))
# soja nos seis estados da safrinha: modelo de seis termos
s = prepara('ibge'); s6 = s[(s.cultura == 'soja') & s.uf.isin(SEIS)]
tab, n, r2 = boot(s6, WH); tab['modelo'] = 'soybean six second-crop states'; tab['n'] = n; tab['r2'] = r2; out.append(tab); log('soja 6 estados', n, round(r2, 2)); log(tab.round(2).to_string(index=False))
# perdas conjuntas esperadas sob independência
s6 = s6.copy(); s6['a_s'] = anomalia(s6); d2['a_m'] = anomalia(d2); j = d2.merge(s6[['uf', 'ano', 'a_s']], on=['uf', 'ano']).dropna(subset=['a_s', 'a_m'])
ps, pm = (j.a_s < -0.10).mean(), (j.a_m < -0.10).mean()
log('perdas >10%: soja', int((j.a_s < -0.10).sum()), 'safrinha', int((j.a_m < -0.10).sum()), 'conjuntas', int(((j.a_s < -0.10) & (j.a_m < -0.10)).sum()), 'esperadas', round(ps * pm * len(j), 1), 'n', len(j))
pd.concat(out).to_csv('resultados/analise_triagem.csv', index=False); LOG.close()
