# MLOps Pipeline for Weather Forecasting (MLflow)

[![CI](https://github.com/LuchezarRadenkov/weather-mlops-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/LuchezarRadenkov/weather-mlops-pipeline/actions/workflows/ci.yml)
[![Retrain](https://github.com/LuchezarRadenkov/weather-mlops-pipeline/actions/workflows/retrain.yml/badge.svg)](https://github.com/LuchezarRadenkov/weather-mlops-pipeline/actions/workflows/retrain.yml)

The [bg-weather-forecast](https://github.com/LuchezarRadenkov/bg-weather-forecast) notebook trains a model once, by hand. This repo turns the same task into a **system that maintains itself**: it ingests new data, validates it, detects drift, retrains, compares the challenger with the champion, promotes only a better model and keeps the full lineage.

**Stack:** Python · scikit-learn · MLflow (tracking + model registry) · FastAPI · GitHub Actions (cron) · pytest

```
            ┌──────────── GitHub Actions cron (Mon & Thu) ────────────┐
            ▼                                                          │
Open-Meteo ─► ingest ─► validate ─► drift check ──(all good)──► stop
                          │ fail        │ drift / decay / stale model
                          ▼             ▼
                     job fails     features ─► train ─► evaluate
                                                         │
                   MLflow Tracking ◄── params, metrics, plots, data hash
                   MLflow Registry ◄── register (@challenger)
                                          │ better and passes the gate?
                                          ▼
                                     promote (@champion) ─► FastAPI /reload
```

Two registered models: `weather-rain` (rain ≥ 1 mm tomorrow, ROC-AUC) and `weather-tmax` (max temperature tomorrow, MAE °C).

## Key ideas

- **Experiment tracking:** params, metrics, plots, SHA-256 of the training data, hash of `params.yaml`, dataset schema, model signature; nested runs per task
- **Registry aliases** `@champion` / `@challenger` / `@previous-champion` (not deprecated stages); serving code never contains a version number; one-command rollback
- **Promotion rule:** challenger must (1) beat climatology and persistence baselines, (2) pass a quality gate, (3) beat the champion by `min_improvement` on the **same** last-90-day test window
- **Data validation:** schema, duplicates, missing cities, null share, physical bounds, `tmin > tmax`, date gaps
- **Drift detection:** PSI with seasonal month matching and adaptive bins, HTML report
- **Recency weighting** (half-life 730 days) so recent climate counts more
- **Serving:** FastAPI that loads `models:/…@champion`, shares feature code with training (no train/serve skew), hot `/reload`

## Run it

```bash
pip install -r requirements-dev.txt
python -m weather_mlops run                       # full pipeline (decides itself whether to retrain)
mlflow ui --backend-store-uri sqlite:///mlflow.db # http://127.0.0.1:5000
python -m weather_mlops serve                     # http://127.0.0.1:8000/docs
pytest                                            # 19 tests on synthetic data
```

Offline demo of drift → retrain → promotion:
```bash
python -m weather_mlops run --source synthetic               # v1 becomes champion
python -m weather_mlops run --source synthetic               # no drift, no retrain
python -m weather_mlops run --source synthetic --warming 4   # +4 °C from July → drift → v2
python -m weather_mlops status
```
In my run the drift check flagged 24% of features; the new rain model was promoted (ROC-AUC 0.7126 vs 0.7077) while the new tmax model was **not** (improvement 0.014 °C < required 0.02). Retraining does not guarantee a better model; that is why the gate exists.

## Scheduled retraining

`.github/workflows/retrain.yml` runs Mon & Thu. MLflow state is kept in the Actions cache, or in a remote tracking server if the `MLFLOW_TRACKING_URI` secret is set (e.g. DagsHub).

A detailed walkthrough of every concept (in Bulgarian) is in [docs/README.bg.md](docs/README.bg.md).
