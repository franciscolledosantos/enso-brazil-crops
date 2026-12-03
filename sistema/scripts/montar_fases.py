"""Monta o painel estado × ano com variáveis climáticas por fase fenológica, a partir do clima DIÁRIO do NASA POWER.

Fenologia: data de semeadura central por estado (calendário Conab, Quadros 6, 7 e 9 do 10º levantamento 2025/26)
e duração das fases por soma térmica (milho) ou dias após a semeadura (soja, sensível ao fotoperíodo).
Variáveis por fase: chuva total (mm), umidade do solo na zona radicular média, Tmax média e graus-dia extremos
(EDD = soma de max(Tmax − 30 °C, 0)), calculados por célula e ponderados pela produção municipal 2016–2025.
Indicadores do mecanismo de atraso da safrinha: dias com chuva ≥ 10 mm na janela da colheita da soja e data do fim
da estação chuvosa.

Uso: python3 montar_fases.py [deslocamento_dias]   (desloca todas as datas de semeadura; sensibilidade ±15 d)
"""
import os, sys, json, glob, numpy as np, pandas as pd
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
DESL = int(sys.argv[1]) if len(sys.argv) > 1 else 0
PESO = os.environ.get('PESO', 'producao')   # 'producao' (padrão) ou 'igual' (células do estado com peso igual)
SAIDA = f'dados/painel_fases{"" if DESL == 0 else f"_desl{DESL:+d}"}{"" if PESO == "producao" else "_pesoigual"}.csv'

# ------------------------------------------------------------ clima diário por célula
cache = 'dados/clima_diario_celulas.npz'
if not os.path.exists(cache):
    cel, arrs = [], {k: [] for k in ['P', 'TX', 'TN', 'G']}
    for f in sorted(glob.glob('dados/power_diario/c_*.json')):
        d = json.load(open(f)); lo, la = d['geometry']['coordinates'][:2]; p = d['properties']['parameter']
        datas = sorted(p['PRECTOTCORR'])
        for k, v in [('P', 'PRECTOTCORR'), ('TX', 'T2M_MAX'), ('TN', 'T2M_MIN'), ('G', 'GWETROOT')]:
            a = np.array([p[v][t] for t in datas], float); a[a <= -990] = np.nan; arrs[k].append(a)
        cel.append((round(la, 1), round(lo, 1)))
    np.savez_compressed(cache, datas=np.array(datas), cel=np.array(cel), **{k: np.array(v) for k, v in arrs.items()})
Z = np.load(cache); datas = pd.to_datetime(Z['datas']); cel = [tuple(c) for c in Z['cel']]
P, TX, TN, G = Z['P'], Z['TX'], Z['TN'], Z['G']
# preenche lacunas raras por interpolação temporal
for A in (P, TX, TN, G):
    for i in range(A.shape[0]):
        m = np.isnan(A[i])
        if m.any(): A[i, m] = np.interp(np.flatnonzero(m), np.flatnonzero(~m), A[i, ~m])
GDD = np.clip((np.minimum(TX, 30) + np.maximum(TN, 10)) / 2 - 10, 0, None)
EDD = np.clip(TX - 30, 0, None)
idx = {c: i for i, c in enumerate(cel)}
t0 = datas[0]
def di(ts): return int((pd.Timestamp(ts) - t0).days)

# ------------------------------------------------------------ pesos de produção por estado e cultura
w = pd.read_csv('dados/pesos_municipais.csv', dtype={'uf': str})
w['clat'] = np.floor(w.lat) + 0.5; w['clon'] = np.floor(w.lon) + 0.5
PESOS = {}
for cul, col in [('soja', 'Soja (em grão)'), ('milho', 'Milho (em grão)')]:
    q = w.groupby(['uf', 'clat', 'clon'])[col].sum().reset_index()
    q = q[q.apply(lambda r: (r.clat, r.clon) in idx, axis=1) & (q[col] > 0)]
    for uf, g in q.groupby('uf'):
        ww = (g[col] / g[col].sum()).values if PESO == 'producao' else np.full(len(g), 1 / len(g))
        PESOS[(int(uf), cul)] = (np.array([idx[(a, b)] for a, b in zip(g.clat, g.clon)]), ww)

# ------------------------------------------------------------ calendário (dia/mês da semeadura central) e fases
UF = {11: 'RO', 13: 'AM', 14: 'RR', 15: 'PA', 17: 'TO', 21: 'MA', 22: 'PI', 29: 'BA', 31: 'MG', 35: 'SP', 41: 'PR', 42: 'SC', 43: 'RS',
      50: 'MS', 51: 'MT', 52: 'GO', 53: 'DF', 12: 'AC', 16: 'AP', 23: 'CE', 24: 'RN', 25: 'PB', 26: 'PE', 27: 'AL', 28: 'SE', 32: 'ES', 33: 'RJ'}
SOJA_SEM = {'MT': (10, 5), 'RO': (10, 15), 'MS': (10, 15), 'GO': (10, 20), 'PR': (10, 20), 'DF': (10, 25), 'MG': (10, 25), 'SP': (10, 25),
            'TO': (11, 5), 'SC': (11, 5), 'RS': (11, 10), 'BA': (11, 15), 'MA': (11, 15), 'PI': (11, 20), 'PA': (11, 25), 'RR': (5, 15)}
MILHO2_SEM = {'MT': (1, 25), 'MS': (2, 5), 'GO': (2, 5), 'MG': (2, 5), 'SP': (2, 1), 'PR': (2, 5), 'DF': (2, 5),
              'TO': (2, 1), 'MA': (2, 1), 'PI': (2, 1), 'RO': (2, 1), 'PA': (2, 1), 'BA': (2, 1)}
MILHO1_SEM = {'RS': (9, 20), 'SC': (10, 5)}
SUL_SOJA = {'PR', 'SC', 'RS'}

def janelas_soja(uf, ano):
    m, d = SOJA_SEM.get(uf, (11, 1))
    s = pd.Timestamp(ano if uf == 'RR' else ano - 1, m, d) + pd.Timedelta(days=DESL)
    longa = uf in SUL_SOJA
    fl, fi = ((50, 80), (80, 120)) if longa else ((40, 70), (70, 105))
    return {'est': (s, s + pd.Timedelta(days=30)), 'flo': (s + pd.Timedelta(days=fl[0]), s + pd.Timedelta(days=fl[1])),
            'fill': (s + pd.Timedelta(days=fi[0]), s + pd.Timedelta(days=fi[1]))}, s

def janelas_milho(uf, ano, gdd_estado, segunda):
    m, d = (MILHO2_SEM.get(uf, (2, 1)) if segunda else MILHO1_SEM[uf])
    s = pd.Timestamp(ano if segunda else ano - 1, m, d) + pd.Timedelta(days=DESL)
    i0 = di(s); cum = np.cumsum(gdd_estado[i0:i0 + 220])
    k_silk = int(np.searchsorted(cum, 850 if segunda else 900)); k_mat = int(np.searchsorted(cum, 1600 if segunda else 1700))
    silk = s + pd.Timedelta(days=k_silk); mat = s + pd.Timedelta(days=min(k_mat, k_silk + 75))
    j = {'est': (s - pd.Timedelta(days=20), s + pd.Timedelta(days=25)) if segunda else (s, s + pd.Timedelta(days=30)),
         'flo': (silk - pd.Timedelta(days=12), silk + pd.Timedelta(days=12)), 'fill': (silk + pd.Timedelta(days=12), mat)}
    return j, s, silk, mat

def agrega(cells, wts, a, b):
    i, k = di(a), di(b)
    return dict(P=float((P[cells, i:k].sum(1) * wts).sum()), G=float((G[cells, i:k].mean(1) * wts).sum()),
                T=float((TX[cells, i:k].mean(1) * wts).sum()), E=float((EDD[cells, i:k].sum(1) * wts).sum()), dias=k - i)

def fim_chuvas(cells, wts, ano):
    """Fim da estação chuvosa: primeiro dia, a partir de 1º de março, em que os 30 dias seguintes somam < 30 mm (média ponderada)."""
    pe = (P[cells] * wts[:, None]).sum(0)
    i0 = di(pd.Timestamp(ano, 3, 1)); r = np.convolve(pe[i0:i0 + 160], np.ones(30), 'valid')
    k = np.flatnonzero(r < 30); return int(k[0]) if len(k) else 130   # dias após 1º de março

rows = []
for (cod, cul), (cells, wts) in PESOS.items():
    uf = UF.get(cod)
    if uf is None: continue
    tm = (TX[cells] * wts[:, None]).sum(0); tn = (TN[cells] * wts[:, None]).sum(0)
    gdd_e = np.clip((np.minimum(tm, 30) + np.maximum(tn, 10)) / 2 - 10, 0, None)
    for ano in range(1982, 2026):
        if cul == 'soja':
            if uf not in SOJA_SEM: continue
            jan, s = janelas_soja(uf, ano); extra = {}
            grupo = 'soybean South' if uf in SUL_SOJA else 'soybean Centre-North'
        else:
            segunda = uf not in MILHO1_SEM
            if segunda and uf not in MILHO2_SEM: continue
            jan, s, silk, mat = janelas_milho(uf, ano, gdd_e, segunda)
            grupo = 'maize second crop' if segunda else 'maize first crop (South)'
            extra = dict(silk_doy=silk.dayofyear, dias_sem_silk=(silk - s).days, dias_sem_mat=(mat - s).days)
            if segunda:
                i, k = di(s - pd.Timedelta(days=25)), di(s + pd.Timedelta(days=15))
                extra['chuva_dias_colheita'] = float(((P[cells, i:k] >= 10).sum(1) * wts).sum())
                extra['fim_chuvas'] = fim_chuvas(cells, wts, ano)
        if jan['fill'][1] > datas[-1]: continue
        r = dict(cod_uf=cod, uf=uf, ano=ano, cultura=cul, grupo=grupo, sem=s.strftime('%m-%d'), **extra)
        for f, (a, b) in jan.items():
            for v, x in agrega(cells, wts, a, b).items(): r[f'{v}_{f}'] = x
        rows.append(r)
out = pd.DataFrame(rows); out.to_csv(SAIDA, index=False)
print(SAIDA, out.shape); print(out.groupby('grupo')[['dias_sem_silk', 'dias_sem_mat', 'dias_fill']].describe().round(0).iloc[:, [1, 2, 9, 10, 17, 18]] if 'dias_sem_silk' in out else '')
