# weather-mlops-pipeline

Follow-up to [bg-weather-forecast](https://github.com/LuchezarRadenkov/bg-weather-forecast). Same models (rain tomorrow, max temp tomorrow) but as a pipeline that retrains itself:

ingest from Open-Meteo → validate → drift check → retrain → compare with current model → promote if better

Uses MLflow for tracking and the model registry (champion / challenger aliases). A GitHub Actions cron runs it twice a week. FastAPI serves the current champion.

## Run

```bash
pip install -r requirements-dev.txt
python -m weather_mlops run                 # add --source synthetic to run offline
python -m weather_mlops status
python -m weather_mlops serve
mlflow ui --backend-store-uri sqlite:///mlflow.db
pytest
```

Settings are in `params.yaml`.
