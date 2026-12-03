"""Baixa clima diário NASA POWER (1981–2025) para as 237 células de 1° com 97% da produção de soja e milho."""
import os, sys, time, subprocess, pandas as pd
from concurrent.futures import ThreadPoolExecutor
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
c = pd.read_csv('dados/celulas_clima.csv')
P = 'PRECTOTCORR,T2M_MAX,T2M_MIN,GWETROOT'
def baixa(r):
    f = f'dados/power_diario/c_{r.clat:+.1f}_{r.clon:+.1f}.json'
    if os.path.exists(f) and os.path.getsize(f) > 200000: return f, 'ok'
    u = (f'https://power.larc.nasa.gov/api/temporal/daily/point?parameters={P}&community=AG'
         f'&longitude={r.clon}&latitude={r.clat}&start=19810101&end=20251231&format=JSON')
    for k in range(4):
        subprocess.run(['curl', '-s', '-m', '300', '-o', f, u])
        if os.path.exists(f) and os.path.getsize(f) > 200000: return f, 'ok'
        time.sleep(10 * (k + 1))
    return f, 'falhou'
with ThreadPoolExecutor(4) as ex:
    for f, s in ex.map(baixa, [r for _, r in c.iterrows()]):
        print(s, f, flush=True)
print('FIM')
