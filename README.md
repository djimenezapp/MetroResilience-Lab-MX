# MetroResilience-Lab-MX

Code and data to separate **scheduled** from **unscheduled** ridership anomalies in the Mexico City Metro, using only open daily counts by station (195 line–station series, January 2022 to September 2026).

![Daily share of stations in critical anomaly under two calendars](figures/Figure_2.png)

The same detector (Prophet + robust weekday score) is run twice: with statutory holidays only (calendar A), and with Easter and cultural dates added (calendar B).

## Main results

| Question | Result |
| --- | --- |
| What are the anomalies made of? | Calendar dates are 9.2% of days and hold 47.5% of critical anomalies. Teaching the detector those dates removes 68% of them. |
| Can they be anticipated 1–2 months ahead? | A lookup table of dates reaches an average precision of 0.392; XGBoost, 0.347 (no significant difference). |
| And on ordinary days? | Average precision is at most 0.044, against a prevalence below 0.02. |
| Do alerts work prospectively? | Alerted station-days were critical 6.6 times as often as the rest, and 3.6 times once the detector was refreshed. |

![Average precision of five predictors](figures/Figure_3.png)

## Contents

| Folder | What it holds |
| --- | --- |
| `code/` | Analysis scripts |
| `data/` | Cleaned inputs |
| `results/` | Tables and full numeric output |
| `figures/` | Figures 1–5 (300 dpi) |
| `visor/` | Interactive viewer (in Spanish) |

**Data files**

- `ridership_2022-01_2026-09.csv.gz`: daily entries by line and station, summed over payment types. Gómez Farías, spelled two ways in the source, is merged.
- `frozen_forecast_2026-08_09.csv.gz` and `alerts_2026-08_2027-01.csv`: forecast and alert list produced with data up to 31 July 2026.
- `investigated_anomalies.csv`: 371 anomalies investigated by hand, with the assigned cause (in Spanish) and whether a source link was recorded.
- `station_coordinates.csv`: approximate coordinates from a third-party source, not checked against the official layer.

## How to run

```bash
pip install -r requirements.txt
python run_all.py
```

The first run fits about 4,700 Prophet models and trains the classifiers at each origin. Expect about an hour on two cores. Later runs reuse `cache/`.

| Script | Produces |
| --- | --- |
| `fits.py` | Prophet fits: 12 cut-off dates × 2 calendars |
| `run_eval.py` | Rolling-origin predictions of five models |
| `composition.py` | Anomalies by type of day (Table 1) |
| `metrics.py` | Predictive scores and horizons (Table 2) |
| `prospective.py` | Alerts vs. the rest, August–September 2026 (Table 3) |
| `sensitivity.py` | Detector settings, causes, Moran's I, calibrated intervals |
| `figs.py` | Figures 1–5 |
| `eda.py` | `visor/eda.json`: data quality, distributions, month and weekday patterns, concentration and correlation between lines. Run after `fits.py` |
| `events.py` | `visor/eventos.json`: ridership against rain, earthquakes, floods, maintenance, accidents and protests. Uses `data/events/`. Run after `outliers.py` |
| `outliers.py` | `visor/atipicos.json`: hierarchical clustering, DBSCAN, k nearest neighbours, LOF, Isolation Forest, Mahalanobis, robust z and IQR on 1,697 days and 163 stations. Run after `fits.py` and `spatial_techniques.py` |
| `thesis_findings.py` | `visor/causas.json`: investigated causes, effect of each cause, Zócalo–Allende substitution and alert dates. Uses the result tables in `data/tt2026-b125/`. Run after `fits.py` |
| `spatial_techniques.py` | `visor/espacial.json`: Moran and LISA with FDR, Gi*, kriging, IDW and KNN, Voronoi, k-means and Fuzzy C-Means, SKATER, Kulldorff scan and GWR over 163 stations |
| `ts_models.py`, `ts_decomposition.py`, `ts_evaluation.py` | `visor/series.json`: MSTL, ADF and KPSS, ACF and PACF, PELT level shifts, and eight 90-day forecasting models for the network and 12 lines over 19 monthly origins. Run in that order, after `fits.py`; about 10 minutes on two cores |

## Interactive viewer

`visor/` is a static page with a map of the 195 series, the daily timeline, each station's history, the model comparison and nine map views based on spatial techniques, a time-series section with decomposition, autocorrelation, level shifts and forecasts, and an interactive exploratory analysis. Everything is visible on a single page, ordered by CRISP-DM phase, with one map or chart per technique. A panel at the start of each phase shows how the mathematical model grows, with one real station-day carried through every step. All 195 series are drawn together, grouped by line (`code/series_overview.py`). The eight forecasting algorithms are also applied to each station series (`code/ts_stations.py`, `code/ts_stations_eval.py`); errors are in `results/station_forecast_error.csv` and the October to December 2026 forecast, issued from data through 30 September 2026, is kept in `data/frozen_station_forecast_2026-10_12.csv.gz` for later validation. `code/explanatory_model.py` fits the City-Network-Station model, which splits each station-day into level, weekly rhythm, season, calendar, school holidays, neighbour closures, common shocks and a local residual; held-out weeks, the placebo test and the attribution of anomalies are in `results/explanatory_model.txt`. `code/diagnostics.py` runs the diagnostic tests (linearity, additivity, VIF, dependence, homoscedasticity, correlation, normality, stationarity, noise, stability; `results/diagnostics.txt`). They led to separate weekday and weekend effects for fixed-date holidays and to excluding 47 test records logged on Line 12 before it reopened. They also led to adding school holidays (SEP, UNAM, IPN; `data/events/school_calendar.csv`, with sources and the few inferred dates marked), a residual with one-week memory, a station-specific margin with Student-t tails, and to dropping rain and earthquakes, whose effects were not distinguishable from zero. The mathematical formulation (in Spanish) is in `docs/modelo_ciudad_red_estacion.pdf`. It closes with the discussion, limitations, conclusions and recommendations. To open it locally:

```bash
python -m http.server 8000 --directory visor
```

Then go to `http://localhost:8000`. The JSON files in `visor/` hold precomputed results.

## Limits

A critical anomaly is a statistical deviation, not a confirmed incident. The list of cultural dates was compiled after reviewing earlier anomalies, and the prospective window covers two months only.

## Sources and credits

Ridership: Secretaría de Movilidad, [Afluencia diaria del Metro CDMX](https://datos.cdmx.gob.mx/dataset/afluencia-diaria-del-metro-cdmx), Portal de Datos Abiertos de la Ciudad de México.

The original detector, alert list and manual investigation come from Trabajo Terminal 2026-B125, ESCOM-IPN. See `THIRD_PARTY_NOTICES.txt`.

## Prospective monitoring

`code/prospective_monitoring.py` re-estimates the explanatory model every month from October 2025 with earlier days only, scores each day one day ahead, and measures the share of the entries lost at closed stations that reappears at adjacent ones. `code/monitoring_benchmark.py` compares it with gradient boosting. Outputs: `results/prospective_monitoring.txt` and `results/monitoring_benchmark.txt`. Gradient boosting is more accurate (WAPE 5.4% against 6.3%); the explanatory model separates the causes.

`code/robustness_planning.py` repeats the closure results without Zócalo, traces the lost entries by distance and compares closure windows (`results/robustness_planning.txt`).

## Spatial models of the station effects

`code/spatial_model_terms.py` applies Moran and local Moran, a scan statistic, kriging, geographically weighted regression, k-means and SKATER to the station effects estimated by the explanatory model (`results/spatial_model_terms.txt`). It needs the caches written by `explanatory_model.py` and the `mgwr` package.

`code/clustering.py` compares six partitioning algorithms, DBSCAN and HDBSCAN on the station effects, and groups the atypical days into families with Ward's method (`results/clustering.txt`). Run it after `spatial_model_terms.py`.

`code/work_zones.py` divides the commuting stations by their weekend and holiday effects, finds the 25 work-destination stations and their five zones, and tests them with signals not used to form them (`results/work_zones.txt`). Run it after `spatial_model_terms.py`.

`code/data_understanding.py` summarizes the exploration and preparation of the data (`results/data_understanding.txt`).
