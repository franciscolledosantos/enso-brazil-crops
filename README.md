# enso-brazil-crops

Code, derived data and result tables for the manuscript *Climatic sensitivity of the soybean–maize double-cropping system in Brazil across successive crop phases* (Lledo dos Santos, Amaral, Porto, Poleto and Silva; submitted to *Field Crops Research*, 2026). Version v2.0.0 adds the system analysis in `sistema/`; the earlier analyses (v1.x) are kept below for reference.

## v2.0.0 — system analysis (`sistema/`)

State yields of soybean (IBGE) and of first- and second-crop maize (CONAB) for 1990–2025 are related to daily rainfall, root-zone soil wetness and temperature (NASA POWER, 237 one-degree cells, production-weighted) in establishment, flowering and grain-filling windows placed with state sowing dates (CONAB stage calendars) and, for maize, thermal time. Rainfall and extreme degree days (>30 °C) enter the same regressions; intervals come from a moving-block bootstrap of harvest years with the state trends refitted in every replicate.

| Script | What it does |
|---|---|
| `baixar_power_diario.py` | Downloads daily NASA POWER data for the climate cells (`dados/power_diario/`, not redistributed) and builds `dados/clima_diario_celulas.npz` |
| `montar_fases.py` | Sowing dates, thermal time, crop windows, rain days at the soybean harvest and end of the rainy season → `dados/painel_fases*.csv` |
| `analise_sistema.py` | Joint water + heat models, sowing-delay tests, matched second-crop × total maize comparison, sensitivity (detrending, sowing ±15 d, equal weights, fixed months, states), ENSO associations, out-of-sample skill |
| `analise_triagem.py`, `analise_extra.py`, `t_only.py` | Checks added after internal review (subperiods, censoring of the end date, soybean–maize joint losses, temperature-only models) |
| `estacao_chuvosa.py`, `fim_chuvas_sensibilidade.py` | Onset and end of the rainy season by anomalous accumulation (Liebmann et al., 2007) and sensitivity of the end-of-rains slope to its definition (Table S8) |
| `hiper_e_figuras.py`, `tabelas.py` | Ridge-penalty sensitivity, Figs. 1–4 and the tables of the manuscript |

Run the scripts from `sistema/` (paths are relative to it). `dados/` holds small public inputs and derived panels (CONAB extraction, municipal production weights, ONI, crop-phase panels); the daily climate files are not redistributed and are rebuilt by `baixar_power_diario.py`.

## Earlier analyses (v1.x)

## Layout

| Folder | Content |
|---|---|
| `scripts/` | Data download and panel construction, ONI effects, LOYO models, revision analyses, figures and the manuscript builders |
| `dados/` | Small public inputs: climate cells, ONI series, municipal production weights. Large inputs (PAM, NASA POWER cells, USDA PSD) go here but are not redistributed |
| `resultados/` | State × year panel (`painel_uf_ano.csv`), ONI effects by state, anomalies, LOYO predictions and metrics, revision tables (`A_`–`G_`) |
| `figuras/` | Figs. 1–5 of the manuscript |

## Pipeline

1. `scripts/baixar_power.py` — downloads NASA POWER monthly climate for the cells in `dados/celulas_clima.csv` into `dados/power/`.
2. `scripts/montar_painel.py` — monthly climate by cell, growing-season climate weighted by municipal production, IBGE yields and ONI → `resultados/painel_uf_ano.csv`.
3. `scripts/montar_mensal.py` — adds monthly climate columns to the panel.
4. `scripts/enso_impacto_v2.py` — ONI effect by state (Table 1), anomalies and pre-season skill → `enso_por_uf_v2.csv`, `anomalias_uf.csv`, `skill_preseason_oni.csv` (`enso_impacto.py` is the first version).
5. `scripts/modelos_v2.py` — leave-one-year-out models (trend, ridge, mixed, LightGBM, random forest, GP; ≈1 h) → `predicoes_LOYO_v2.csv`, `metricas_LOYO_v2.csv`.
6. `scripts/analises_revisao_17-10.py` — revision analyses: all El Niño years, in-season rainfall by state, ONI ablation, permutation importance, bootstrap skill intervals, pooled regional regression, Table 1 in % (≈30 min) → `resultados/A_*`–`G_*`.
7. `scripts/figuras_sa.py` — Figs. 1–5 (needs `dados/psd_subset.csv` and `dados/raw/municipios.geojson`).
8. `scripts/build_*.py` — manuscript builders (sources not included).

Run the scripts from any working directory: every path is resolved relative to the script's own location (`os.path.dirname(__file__)`).

## Data

Yields, area and production by state and municipality: IBGE, Produção Agrícola Municipal, SIDRA tables 1612 and 5457 (https://sidra.ibge.gov.br; free reuse with attribution). Monthly climate: NASA POWER API (https://power.larc.nasa.gov; public domain). Oceanic Niño Index: NOAA Climate Prediction Center (https://www.cpc.ncep.noaa.gov/data/indices/; public domain). World supply and trade: USDA PSD (https://apps.fas.usda.gov/psdonline; public domain). Municipal boundaries: IBGE geojson. The large inputs (`pam_*.csv`, `clima_celulas_mensal.csv`, `psd_subset.csv`, `power/*.json`, `raw/`) are rebuilt or downloaded by the scripts.

Raw input files are **not** redistributed in this repository; they are large and/or belong to third parties. Download them from the sources above and place them as described, or start from the derived tables in `resultados/`.

## Citation

See `CITATION.cff`. Licence: MIT.

## Archive

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23461529.svg)](https://doi.org/10.5281/zenodo.23461529)

The DOI above always resolves to the latest version. Version v1.0.0: https://doi.org/10.5281/zenodo.23461530

## Phenological-window analysis (v1.1.0, November 2026)

`scripts/fase_fenologica.py` (phenological windows, ENSO pathway, skill by predictor set, CONAB first/second-crop maize) and
`scripts/fase_fenologica_b.py` (family-wise phase responses) read `dados_derivados/painel_uf_ano.csv` and `dados/conab/conab_*_uf_ano.csv`
(CONAB historical series, downloaded 9 November 2026 from gov.br/conab and parsed to tidy state × harvest-year tables). Results are in
`resultados/fcr/`; figures are made by `scripts/figuras_fcr.py`. The scripts change to the article folder root before running.
