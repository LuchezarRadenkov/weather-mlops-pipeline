"""Стъпка 5: Register + Promote. Model Registry с aliases вместо ръчно копиране на файлове.

  challenger  — току-що обучената версия (кандидат)
  champion    — версията, която serving-ът ползва (models:/weather-rain@champion)
  previous-champion — предишният champion, за бърз rollback

Правило за промоция: challenger минава quality gate И е по-добър от champion-а с поне
min_improvement върху ЕДИН И СЪЩ test период. Сравнението е честно, защото champion-ът е
обучен с по-ранен cutoff и не е виждал този период.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import mlflow
import pandas as pd
from mlflow.exceptions import MlflowException

from .features import CAT_FEATURES
from .train import compute_metrics, is_better, predict

CHAMPION, CHALLENGER, PREVIOUS = "champion", "challenger", "previous-champion"


def get_alias(name: str, alias: str):
    try:
        return mlflow.MlflowClient().get_model_version_by_alias(name, alias)
    except MlflowException:
        return None


def load_alias(name: str, alias: str = CHAMPION):
    return mlflow.sklearn.load_model(f"models:/{name}@{alias}")


def evaluate_champion(task: dict, test: pd.DataFrame, num_features: list[str]) -> tuple[float | None, str]:
    champ = get_alias(task["registered_model"], CHAMPION)
    if champ is None:
        return None, "няма champion"
    if champ.tags.get("train_end") and pd.Timestamp(champ.tags["train_end"]) > test.date.min():
        print(f"  ⚠️  champion v{champ.version} е обучен до {champ.tags['train_end']} — вижда част от test периода")
    try:
        model = load_alias(task["registered_model"], CHAMPION)
        pred = predict(model, task, test[num_features + CAT_FEATURES])
    except Exception as e:  # напр. променен набор от признаци → старият модел не може да се оцени
        return None, f"champion v{champ.version} не може да се оцени ({type(e).__name__})"
    return compute_metrics(task, test[task["target"]], pred)[task["primary_metric"]], f"champion v{champ.version}"


def promote(task_name: str, params: dict, result: dict, test: pd.DataFrame, num_features: list[str],
            force: bool = False) -> dict:
    task = params["tasks"][task_name]
    name, metric = task["registered_model"], task["primary_metric"]
    champ_value, champ_desc = evaluate_champion(task, test, num_features)
    new = result["primary"]

    if not result["gate_ok"] and not force:
        promoted, reason = False, f"challenger не минава quality gate ({metric}={new:.4f}, праг {task['quality_gate']}, или не бие baseline)"
    elif champ_value is None:
        promoted, reason = True, f"{champ_desc} → challenger става champion"
    elif force or is_better(task, new, champ_value, task["min_improvement"]):
        promoted, reason = True, f"challenger {metric}={new:.4f} vs {champ_desc} {metric}={champ_value:.4f}" + (" (force)" if force else "")
    else:
        promoted, reason = False, (f"challenger {metric}={new:.4f} не е по-добър от {champ_desc} "
                                   f"{metric}={champ_value:.4f} с поне {task['min_improvement']}")

    client = mlflow.MlflowClient()
    if promoted:
        old = get_alias(name, CHAMPION)
        if old is not None and old.version != result["version"]:
            client.set_registered_model_alias(name, PREVIOUS, old.version)
        client.set_registered_model_alias(name, CHAMPION, result["version"])
    decision = {"task": task_name, "model": name, "challenger_version": result["version"],
                "challenger": new, "champion_before": champ_value, "metric": metric,
                "promoted": promoted, "reason": reason}
    with mlflow.start_run(run_id=result["run_id"], nested=True):
        mlflow.set_tag("promoted", str(promoted))
        if champ_value is not None:
            mlflow.log_metric(f"champion_{metric}_same_test", champ_value)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "promotion_decision.json"
            p.write_text(json.dumps(decision, indent=2, ensure_ascii=False), encoding="utf-8")
            mlflow.log_artifact(str(p))
    print(f"  [{task_name}] {'✅ PROMOTED' if promoted else '⏸  не е промотиран'}: {reason}")
    return decision


def rollback(params: dict, task_name: str) -> str:
    task = params["tasks"][task_name]
    name = task["registered_model"]
    prev, cur = get_alias(name, PREVIOUS), get_alias(name, CHAMPION)
    if prev is None:
        raise RuntimeError(f"{name}: няма '{PREVIOUS}' за rollback")
    client = mlflow.MlflowClient()
    client.set_registered_model_alias(name, CHAMPION, prev.version)
    if cur is not None:
        client.set_registered_model_alias(name, PREVIOUS, cur.version)
    msg = f"{name}: champion v{cur.version if cur else '-'} → v{prev.version}"
    print("Rollback:", msg)
    return msg


def status(params: dict) -> dict:
    out = {}
    for task_name, task in params["tasks"].items():
        out[task_name] = {}
        for alias in (CHAMPION, CHALLENGER, PREVIOUS):
            mv = get_alias(task["registered_model"], alias)
            out[task_name][alias] = None if mv is None else {
                "version": mv.version, "train_end": mv.tags.get("train_end"),
                task["primary_metric"]: mv.tags.get(task["primary_metric"]), "data_source": mv.tags.get("data_source")}
    return out
