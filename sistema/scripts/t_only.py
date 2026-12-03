import os, sys
os.environ.setdefault('B', '1000')
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'analise_sistema.py')).read().split('# ------------------------------------------------------------------ R1')[0].replace("resultados/analise_sistema.log", "resultados/_aux.log"))
d = prepara('conab2')
for nome, cols in [('Tmax only', [f'T_{f}_z' for f in FASES]), ('EDD only', [f'E_{f}_z' for f in FASES])]:
    tab, n, r2 = boot(d, cols); print(nome, n, round(r2, 2)); print(tab.round(1).to_string(index=False))
