"""Reanálise para a nova submissão à Field Crops Research (resposta ao editor, FIELD-D-26-04261).

R1  modelo conjunto água + calor por fase (chuva e graus-dia extremos na mesma regressão; variante com umidade do solo),
    com VIF e interação água × calor no enchimento de grãos
R2  mecanismo de atraso da safrinha: dias de chuva na colheita da soja, interação com o fim da estação chuvosa,
    resposta da área semeada da safrinha (CONAB)
R3  comparação pareada: milho safrinha (CONAB) × milho total (IBGE), mesmos estados e anos
R4  sensibilidade: remoção de tendência (linear, quadrática, cúbica, LOESS, primeira diferença), datas de semeadura ±15 d,
    janelas por meses fixos (versão anterior), ponderação igual das células
R5  heterogeneidade regional: inclinações por estado, deixando um estado de fora, modelo misto com inclinações aleatórias
R6  ENSO: associação do ONI com as variáveis de fase e com a produtividade (sem inferência causal)
R7  habilidade fora da amostra (deixando um ano de fora) do modelo conjunto, por grupo
"""
import os, sys, warnings, numpy as np, pandas as pd
import statsmodels.api as sm, statsmodels.formula.api as smf
from statsmodels.nonparametric.smoothers_lowess import lowess
from sklearn.linear_model import RidgeCV
warnings.filterwarnings('ignore')
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
rng = np.random.default_rng(1)
B = int(os.environ.get('B', 1000))
LOG = open('resultados/analise_sistema.log', 'w')
def log(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); LOG.write(s + '\n'); LOG.flush()

SEIS = ['MT', 'PR', 'MS', 'GO', 'SP', 'MG']
FASES = ['est', 'flo', 'fill']

# ------------------------------------------------------------------ dados
def carrega_fases(f='dados/painel_fases.csv'):
    return pd.read_csv(f)
ib = pd.read_csv('dados/painel_uf_ano.csv')[['cod_uf', 'ano', 'cultura', 'rend_kgha', 'prod_t', 'area_ha']]
ib = ib[(ib.ano >= 1990) & (ib.ano <= 2025) & (ib.rend_kgha > 0)]
grandes = ib[ib.ano == 2025].query('prod_t > 2e5')[['cod_uf', 'cultura']]
def conab(k):
    c = pd.read_csv(f'dados/conab_{k}_uf_ano.csv'); c = c[(c.ano >= 1990) & (c.ano <= 2025) & (c.rend > 0)]
    return c.rename(columns={'rend': 'rend_kgha'})
c2, c1 = conab('milho2'), conab('milho1')
oni = pd.read_csv('dados/oni_1980_2026.csv').pivot(index='ano', columns='estacao', values='oni')
ONI = pd.DataFrame({'ano': oni.index + 1, 'oni_ndj': oni['NDJ'].values})  # NDJ antes da colheita

def painel(fases, serie):
    """serie: 'ibge' (todos os grupos, estados > 0.2 Mt), 'conab2' (safrinha, 6 estados), 'conab1' (1ª safra RS/SC),
    'ibge_milho6' (milho total IBGE nos 6 estados, com as fases da safrinha)."""
    if serie == 'ibge':
        d = ib.merge(grandes, on=['cod_uf', 'cultura']).merge(fases, on=['cod_uf', 'ano', 'cultura'])
    elif serie == 'conab2':
        d = c2[c2.uf.isin(SEIS)].merge(fases[fases.grupo == 'maize second crop'], on=['uf', 'ano'])
    elif serie == 'conab1':
        d = c1[c1.uf.isin(['RS', 'SC'])].merge(fases[fases.grupo == 'maize first crop (South)'], on=['uf', 'ano'])
    elif serie == 'ibge_milho6':
        f = fases[fases.grupo == 'maize second crop']
        d = ib[ib.cultura == 'milho'].merge(f, on=['cod_uf', 'ano', 'cultura'])
        d = d[d.uf.isin(SEIS)]
    d = d.merge(ONI, on='ano', how='left').copy()
    d['ly'] = np.log(d.rend_kgha); d['chave'] = d.uf + '_' + d.get('cultura', pd.Series('m', index=d.index)).astype(str)
    return d

def padroniza(d, cols):
    d = d.copy()
    for c in cols:
        g = d.groupby('chave')[c]; d[c + '_z'] = (d[c] - g.transform('mean')) / (g.transform('std') + 1e-9)
    return d

def anomalia(d, metodo='quad'):
    out = pd.Series(index=d.index, dtype=float)
    for k, g in d.groupby('chave'):
        g = g.sort_values('ano'); x = g.ano.values - 2000.0; y = g.ly.values
        if len(g) < 8: continue
        if metodo in ('lin', 'quad', 'cub'):
            z = np.polyfit(x, y, {'lin': 1, 'quad': 2, 'cub': 3}[metodo]); out[g.index] = y - np.polyval(z, x)
        elif metodo == 'loess':
            out[g.index] = y - lowess(y, x, frac=0.5, return_sorted=False)
        elif metodo == 'diff':
            out[g.index] = np.r_[np.nan, np.diff(y)]
    return out

def ols(X, y):
    X = np.column_stack([np.ones(len(y)), X]); b, *_ = np.linalg.lstsq(X, y, rcond=None); return b[1:]

def _detrend_np(ano, ly, grp, metodo):
    out = np.full(len(ly), np.nan)
    for g in np.unique(grp):
        m = grp == g
        if m.sum() < 8: continue
        x = ano[m] - 2000.0; y = ly[m]
        if metodo in ('lin', 'quad', 'cub'):
            z = np.polyfit(x, y, {'lin': 1, 'quad': 2, 'cub': 3}[metodo]); out[m] = y - np.polyval(z, x)
        elif metodo == 'loess':
            o = np.argsort(x, kind='stable'); r = np.empty(m.sum()); r[o] = y[o] - lowess(y[o], x[o], frac=0.5, return_sorted=False); out[m] = r
    return out

def boot(d, cols, metodo='quad', yfun=None, B=B, bloco=3):
    """OLS empilhado da anomalia nas colunas; bootstrap de blocos móveis de anos (tendência reajustada a cada réplica)."""
    d = d.dropna(subset=cols).copy()
    if metodo == 'diff' and yfun is None:
        d = d.sort_values(['chave', 'ano'])
        for c in cols + ['ly']: d[c] = d.groupby('chave')[c].diff()
        d = d.dropna(subset=cols + ['ly'])
        yv = lambda idx: d.ly.values[idx]
    elif yfun is not None:
        yfix = yfun(d).values; yv = lambda idx: yfix[idx]
    else:
        ano_a, ly_a, grp_a = d.ano.values.astype(float), d.ly.values, d.chave.astype('category').cat.codes.values
        yv = lambda idx: _detrend_np(ano_a[idx], ly_a[idx], grp_a[idx], metodo)
    X = d[cols].values; base = np.arange(len(d))
    y0 = yv(base); m = ~np.isnan(y0)
    b0 = ols(X[m], y0[m])
    res = y0[m] - X[m] @ b0; res = res - res.mean(); r2 = 1 - res.var() / y0[m].var()
    anos = np.array(sorted(d.ano.unique())); n = len(anos)
    por_ano = {a: np.flatnonzero(d.ano.values == a) for a in anos}
    bs = []
    for _ in range(B):
        st = rng.integers(0, n - bloco + 1, size=int(np.ceil(n / bloco)))
        sel = np.concatenate([anos[s:s + bloco] for s in st])[:n]
        idx = np.concatenate([por_ano[a] for a in sel])
        yb = yv(idx); mm = ~np.isnan(yb)
        if mm.sum() < len(cols) + 5: continue
        bs.append(ols(X[idx][mm], yb[mm]))
    bs = np.array(bs); lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    p = 2 * np.minimum((bs <= 0).mean(0), (bs >= 0).mean(0))
    return pd.DataFrame(dict(var=cols, slope=100 * b0, lo=100 * lo, hi=100 * hi, p=p)), int(m.sum()), r2

def vif(d, cols):
    X = d[cols].dropna().values; out = {}
    for i, c in enumerate(cols):
        y = X[:, i]; Xo = np.column_stack([np.ones(len(y)), np.delete(X, i, 1)])
        r2 = 1 - np.var(y - Xo @ np.linalg.lstsq(Xo, y, rcond=None)[0]) / np.var(y); out[c] = 1 / (1 - r2)
    return out

VARS = ['P', 'G', 'T', 'E']
def prepara(serie, f='dados/painel_fases.csv'):
    d = painel(carrega_fases(f), serie)
    extra = [c for c in ['chuva_dias_colheita', 'fim_chuvas', 'oni_ndj'] if c in d]
    return padroniza(d, [f'{v}_{x}' for v in VARS for x in FASES] + extra)

WH = [f'P_{f}_z' for f in FASES] + [f'E_{f}_z' for f in FASES]                  # chuva + calor extremo
GH = [f'G_{f}_z' for f in FASES] + [f'E_{f}_z' for f in FASES]                  # umidade do solo + calor extremo
TT = [f'P_{f}_z' for f in FASES] + [f'T_{f}_z' for f in FASES]                  # chuva + Tmax média
R = []
def guarda(tab, **kw):
    for _, r in tab.iterrows(): R.append(dict(**kw, **r.to_dict()))

# ------------------------------------------------------------------ R1 modelo conjunto
log('== R1: modelo conjunto água + calor por fase ==')
series = {'second-crop maize (CONAB, 6 states)': prepara('conab2'), 'first-crop maize South (CONAB, RS+SC)': prepara('conab1')}
ibg = prepara('ibge')
for g in ['soybean Centre-North', 'soybean South']:
    series[g + ' (IBGE)'] = ibg[ibg.grupo == g].copy()
for nome, d in series.items():
    for mod, cols in [('rain+EDD', WH), ('soilwet+EDD', GH), ('rain+Tmax', TT)]:
        tab, n, r2 = boot(d, cols); guarda(tab, analise='R1', serie=nome, modelo=mod, n=n, r2=r2)
        log(f'{nome} | {mod} | n={n} R2={r2:.2f}'); log(tab.round(2).to_string(index=False))
    log('VIF rain+EDD:', {k: round(v, 2) for k, v in vif(d, WH).items()})
    log('VIF soilwet+EDD:', {k: round(v, 2) for k, v in vif(d, GH).items()})
    # interação água × calor no enchimento
    d = d.copy(); d['GxE_fill'] = d.G_fill_z * d.E_fill_z
    tab, n, r2 = boot(d, GH + ['GxE_fill']); guarda(tab, analise='R1x', serie=nome, modelo='soilwet+EDD+GxE_fill', n=n, r2=r2)
    log(nome, 'interação G×E fill:', tab.round(2).tail(1).to_string(index=False))

# ------------------------------------------------------------------ R2 mecanismo do atraso da semeadura
log('\n== R2: atraso da safrinha ==')
d2 = series['second-crop maize (CONAB, 6 states)'].copy()
log('correlações (dentro do estado) chuva_dias_colheita × P_est, G_est:',
    round(d2[['chuva_dias_colheita_z', 'P_est_z']].corr().iloc[0, 1], 2), round(d2[['chuva_dias_colheita_z', 'G_est_z']].corr().iloc[0, 1], 2))
for mod, cols in [('rain days at soybean harvest + EDD + rain', ['chuva_dias_colheita_z'] + [c for c in WH if c != 'P_est_z']),
                  ('... + end of rainy season', ['chuva_dias_colheita_z', 'fim_chuvas_z'] + [c for c in WH if c != 'P_est_z'])]:
    tab, n, r2 = boot(d2, cols); guarda(tab, analise='R2', serie='second-crop maize (CONAB, 6 states)', modelo=mod, n=n, r2=r2)
    log(mod, f'n={n}'); log(tab.round(2).to_string(index=False))
d2['HxF'] = d2.chuva_dias_colheita_z * d2.fim_chuvas_z
tab, n, r2 = boot(d2, ['chuva_dias_colheita_z', 'fim_chuvas_z', 'HxF']); guarda(tab, analise='R2', serie='second-crop maize (CONAB, 6 states)', modelo='harvest rain days × end of rains', n=n, r2=r2)
log('interação:'); log(tab.round(2).to_string(index=False))
# área semeada da safrinha (anomalia do log da área) em resposta aos dias de chuva na colheita da soja
d2a = d2[d2.area > 0].copy(); d2a['ly'] = np.log(d2a.area)
tab, n, r2 = boot(d2a, ['chuva_dias_colheita_z']); guarda(tab, analise='R2area', serie='second-crop maize area (CONAB)', modelo='log area anomaly ~ harvest rain days', n=n, r2=r2)
log('área:'); log(tab.round(2).to_string(index=False))
# a data de florescimento simulada atrasa quando o calendário atrasa? (verificação interna)
log('dias semeadura→pendoamento (média, dp):', round(d2.dias_sem_silk.mean(), 1), round(d2.dias_sem_silk.std(), 1))

# ------------------------------------------------------------------ R3 comparação pareada
log('\n== R3: safrinha (CONAB) × milho total (IBGE), mesmos estados e anos ==')
a = prepara('conab2'); b = prepara('ibge_milho6')
comum = a[['uf', 'ano']].merge(b[['uf', 'ano']]).drop_duplicates()
for nome, d in [('CONAB second crop', a), ('IBGE total maize', b)]:
    dd = d.merge(comum, on=['uf', 'ano'])
    tab, n, r2 = boot(dd, WH); guarda(tab, analise='R3', serie=nome, modelo='rain+EDD (matched)', n=n, r2=r2)
    log(nome, f'n={n} R2={r2:.2f}'); log(tab.round(2).to_string(index=False))
# participação da 2ª safra no milho total dos seis estados
sh = c2[c2.uf.isin(SEIS)].groupby('ano')['prod'].sum() / (c2[c2.uf.isin(SEIS)].groupby('ano')['prod'].sum() + c1[c1.uf.isin(SEIS)].groupby('ano')['prod'].sum())
log('participação da safrinha no milho dos 6 estados:', {k: round(sh.get(k, np.nan), 2) for k in [1995, 2005, 2015, 2025]})

# ------------------------------------------------------------------ R4 sensibilidade
log('\n== R4: sensibilidade ==')
CHAVE = {'second-crop maize (CONAB, 6 states)': 'conab2', 'soybean South (IBGE)': 'ibge', 'soybean Centre-North (IBGE)': 'ibge'}
def serie_d(nome, f='dados/painel_fases.csv'):
    d = prepara(CHAVE[nome], f)
    if 'soybean' in nome: d = d[d.grupo == nome.replace(' (IBGE)', '')]
    return d
for nome in CHAVE:
    for met in ['lin', 'quad', 'cub', 'loess', 'diff']:
        tab, n, r2 = boot(serie_d(nome), WH, metodo=met, B=300); guarda(tab, analise='R4detrend', serie=nome, modelo=met, n=n, r2=r2)
    for f, rot in [('dados/painel_fases_desl-15.csv', 'sowing -15 d'), ('dados/painel_fases_desl+15.csv', 'sowing +15 d'), ('dados/painel_fases_pesoigual.csv', 'equal cell weights')]:
        tab, n, r2 = boot(serie_d(nome, f), WH, B=300); guarda(tab, analise='R4window', serie=nome, modelo=rot, n=n, r2=r2)
    log(nome, 'ok')
# janelas por meses fixos (versão submetida): painel mensal antigo, chuva e Tmax (sem EDD)
old = pd.read_csv('dados/painel_uf_ano.csv')
SIG = {11: 'RO', 15: 'PA', 17: 'TO', 21: 'MA', 22: 'PI', 29: 'BA', 31: 'MG', 35: 'SP', 41: 'PR', 42: 'SC', 43: 'RS', 50: 'MS', 51: 'MT', 52: 'GO', 53: 'DF', 14: 'RR'}
old['uf'] = old.cod_uf.map(SIG)
om = old[old.cultura == 'milho'].copy()
for fx, (i, j) in {'est': (0, 1), 'flo': (2, 3), 'fill': (4, 5)}.items():
    om[f'P_{fx}'] = om[[f'p{k}' for k in range(i, j + 1)]].sum(1); om[f'T_{fx}'] = om[[f't{k}' for k in range(i, j + 1)]].mean(1)
dfix = c2[c2.uf.isin(SEIS)].merge(om[['uf', 'ano'] + [f'{v}_{f}' for v in 'PT' for f in FASES]], on=['uf', 'ano'])
dfix['ly'] = np.log(dfix.rend_kgha); dfix['chave'] = dfix.uf
dfix = padroniza(dfix, [f'{v}_{f}' for v in 'PT' for f in FASES])
tab, n, r2 = boot(dfix, TT, B=300); guarda(tab, analise='R4window', serie='second-crop maize (CONAB, 6 states)', modelo='fixed calendar months, rain+Tmax', n=n, r2=r2)
tab, n, r2 = boot(series['second-crop maize (CONAB, 6 states)'], TT, B=300); guarda(tab, analise='R4window', serie='second-crop maize (CONAB, 6 states)', modelo='calendar+thermal time, rain+Tmax', n=n, r2=r2)

# ------------------------------------------------------------------ R5 heterogeneidade regional
log('\n== R5: heterogeneidade regional ==')
for nome in CHAVE:
    d = serie_d(nome); d['anom'] = anomalia(d)
    for uf, g in d.groupby('uf'):
        if len(g) < 20: continue
        tab, n, r2 = boot(g, WH, B=300); guarda(tab, analise='R5state', serie=nome, modelo=uf, n=n, r2=r2)
    for uf in sorted(d.uf.unique()):
        tab, n, r2 = boot(d[d.uf != uf], WH, B=200); guarda(tab, analise='R5loso', serie=nome, modelo='without ' + uf, n=n, r2=r2)
    # modelo misto com inclinações aleatórias por estado para as duas variáveis-chave
    dd = d.dropna(subset=['anom'] + WH).copy(); dd['anom'] *= 100
    chave = ['P_flo_z', 'E_fill_z'] if 'maize' in nome else (['P_fill_z', 'E_fill_z'] if 'South' in nome else ['P_flo_z', 'E_fill_z'])
    try:
        mm = smf.mixedlm('anom ~ ' + ' + '.join(WH), dd, groups=dd['uf'], re_formula='~' + ' + '.join(chave)).fit(reml=True, method='lbfgs')
        re_sd = {k: float(np.sqrt(mm.cov_re.loc[k, k])) for k in chave}
        for v in WH:
            R.append(dict(analise='R5mixed', serie=nome, modelo='random slopes ' + ','.join(chave), var=v, slope=mm.params[v], lo=mm.conf_int().loc[v, 0], hi=mm.conf_int().loc[v, 1], p=mm.pvalues[v], n=len(dd), r2=np.nan,
                          re_sd=re_sd.get(v, np.nan)))
        log(nome, 'misto: DP das inclinações aleatórias', {k: round(v, 2) for k, v in re_sd.items()})
    except Exception as e:
        log(nome, 'misto falhou', e)

# ------------------------------------------------------------------ R6 ENSO como associação
log('\n== R6: ONI (NDJ) → variáveis de fase e produtividade ==')
for nome, d in series.items():
    cols_f = [f'{v}_{f}_z' for v in ['P', 'G', 'E'] for f in FASES] + (['chuva_dias_colheita_z'] if 'second-crop' in nome else [])
    for c in cols_f:
        dd = d.dropna(subset=[c, 'oni_ndj'])
        tab, n, r2 = boot(dd, ['oni_ndj'], yfun=lambda x, c=c: x[c], B=500)
        R.append(dict(analise='R6clima', serie=nome, modelo=c, var='oni_ndj', slope=tab.slope[0] / 100, lo=tab.lo[0] / 100, hi=tab.hi[0] / 100, p=tab.p[0], n=n, r2=r2))
    tab, n, r2 = boot(d.dropna(subset=['oni_ndj']), ['oni_ndj'], B=500); guarda(tab, analise='R6yield', serie=nome, modelo='yield ~ ONI', n=n, r2=r2)
    log(nome, 'ok')

# ------------------------------------------------------------------ R7 habilidade fora da amostra
log('\n== R7: habilidade (deixando um ano de fora) ==')
for nome, d in series.items():
    d = d.dropna(subset=WH).copy(); e0, e1 = [], []
    for ano in sorted(d.ano.unique()):
        tr, te = d[d.ano != ano].copy(), d[d.ano == ano].copy()
        ytr = anomalia(tr); m = ytr.notna()
        # tendência do ano deixado de fora extrapolada do treino
        fte = pd.Series(index=te.index, dtype=float)
        for k, g in tr.groupby('chave'):
            z = np.polyfit(g.ano - 2000, g.ly, 2); mk = te.chave == k; fte[te.index[mk]] = np.polyval(z, te.ano[mk] - 2000)
        r = RidgeCV(alphas=np.logspace(-2, 3, 20)).fit(tr.loc[m, WH], ytr[m])
        e0 += list(te.ly - fte); e1 += list(te.ly - fte - r.predict(te[WH]))
    e0, e1 = np.array(e0), np.array(e1); ok = ~np.isnan(e0) & ~np.isnan(e1)
    sk = 1 - (e1[ok] ** 2).sum() / (e0[ok] ** 2).sum()
    R.append(dict(analise='R7', serie=nome, modelo='ridge rain+EDD, LOYO', var='skill', slope=sk, lo=np.nan, hi=np.nan, p=np.nan, n=int(ok.sum()), r2=np.nan))
    log(nome, 'skill =', round(sk, 3))

pd.DataFrame(R).to_csv('resultados/analise_sistema.csv', index=False)
log('FIM')
