"""Оркестрация: ingest → validate → [drift check] → features → train → evaluate → register → promote.

Нарочно е обикновен Python (без Airflow/Prefect), за да се чете отгоре надолу.
Всяка стъпка е отделна функция → лесно се мести в DAG на Prefect/Airflow по-късно.
"""
from __future__ import annotations

import json
from pathlib import Path

import mlflow

from . import drift, ingest, registry, train, validate
from .config import file_hash, params_hash, setup_mlflow
from .features import time_split, training_frame


def run(params: dict, force: bool = False, source: str | None = None, skip_ingest: bool = False,
        tasks: list[str] | None = None) -> dict:
    uri = setup_mlflow(params)
    print(f"MLflow tracking: {uri}")
    data_path = Path(params["data"]["path"])
    tasks = tasks or list(params["tasks"])

    # 1. Ingest
    if skip_ingest and data_path.exists():
        raw, used_source = ingest.load_raw(data_path), ingest.cached_source(data_path)
    else:
        raw, used_source = ingest.ingest(params, source=source)

    with mlflow.start_run(run_name="pipeline") as parent:
        mlflow.set_tags({"stage": "pipeline", "data_source": used_source})
        # 2. Validate — при грешка спира тук и run-ът остава FAILED в MLflow
        rep = validate.validate(raw, list(params["data"]["cities"]))
        mlflow.log_dict(rep.to_dict(), "validation_report.json")
        validate.validate_or_raise(raw, list(params["data"]["cities"]))
        data_info = {"data_source": used_source, "data_hash": file_hash(data_path),
                     "params_hash": params_hash(params), "data_end": rep.stats["date_max"]}
        mlflow.log_params(data_info)
        mlflow.log_artifact(params["_path"])

        # 3. Трябва ли да обучаваме?
        if force:
            decision = {"retrain": True, "reasons": ["--force"]}
        else:
            decision = drift.check(params, raw)
        mlflow.set_tag("retrain", str(decision["retrain"]))
        print("Решение:", "ПРЕОБУЧЕНИЕ" if decision["retrain"] else "без преобучение",
              "—", "; ".join(decision["reasons"]) or "няма drift, моделът е свеж")
        if not decision["retrain"]:
            return {"retrained": False, "decision": decision, "parent_run": parent.info.run_id}

        # 4–6. Features → train → evaluate → register → promote
        data, num = training_frame(raw, params["features"]["rain_mm"])
        tr, te, cutoff = time_split(data, params["split"]["test_days"])
        print(f"Train до {cutoff.date()} ({len(tr)} реда), test {len(te)} реда, {len(num)} признака")
        results = {}
        for t in tasks:
            res = train.train_task(t, params, tr, te, num, cutoff, data_info)
            results[t] = registry.promote(t, params, res, te, num)
        mlflow.log_dict(results, "promotion_summary.json")
    summary = {"retrained": True, "decision": decision, "results": results, "parent_run": parent.info.run_id}
    Path("reports").mkdir(exist_ok=True)
    Path("reports/last_run.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return summary
