"""Стъпки 3–4: Train + Evaluate. Всичко отива в MLflow: параметри, метрики, артефакти, модел.

Структура на един pipeline run в MLflow:
    parent run „pipeline“            (данни, валидация, хеш на params.yaml)
      ├─ child run „train-rain“      (модел за „вали ли утре“)
      └─ child run „train-tmax“      (модел за утрешната макс. температура)
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # без GUI — работи и в CI
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, brier_score_loss, f1_score,
                             mean_absolute_error, mean_squared_error, r2_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .features import CAT_FEATURES

REFERENCE_ARTIFACT = "reference/reference_features.csv.gz"
REFERENCE_SAMPLE = 8_000  # извадка стига за PSI и държи артефакта ~1 MB


def build_model(task: dict, num_features: list[str], seed: int) -> Pipeline:
    prep = ColumnTransformer([
        ("num", "passthrough", num_features),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_FEATURES),
    ])
    est_cls = HistGradientBoostingClassifier if task["type"] == "classification" else HistGradientBoostingRegressor
    return Pipeline([("prep", prep), ("model", est_cls(random_state=seed, **task["params"]))])


def predict(model, task: dict, X: pd.DataFrame) -> np.ndarray:
    if task["type"] == "classification":
        return model.predict_proba(X)[:, 1]
    return model.predict(X)


def compute_metrics(task: dict, y: pd.Series, pred: np.ndarray) -> dict[str, float]:
    if task["type"] == "classification":
        label = (pred >= 0.5).astype(int)
        return {"roc_auc": roc_auc_score(y, pred) if y.nunique() > 1 else float("nan"),
                "f1": f1_score(y, label, zero_division=0), "accuracy": accuracy_score(y, label),
                "brier": brier_score_loss(y, pred)}
    return {"mae": mean_absolute_error(y, pred), "rmse": float(np.sqrt(mean_squared_error(y, pred))),
            "r2": r2_score(y, pred)}


def baseline_predictions(task: dict, train: pd.DataFrame, test: pd.DataFrame) -> dict[str, np.ndarray]:
    """Без baseline едно число нищо не значи: ROC-AUC 0.80 добре ли е? Спрямо какво?"""
    week_tr = train.date.dt.isocalendar().week.astype(int)
    week_te = test.date.dt.isocalendar().week.astype(int)
    clim = train.groupby([train.city, week_tr])[task["target"]].mean()
    clim_pred = clim.reindex(pd.MultiIndex.from_arrays([test.city, week_te])).fillna(train[task["target"]].mean())
    persistence = test["rained_today"] if task["type"] == "classification" else test["tmax"]
    return {"climatology": clim_pred.to_numpy(), "persistence": persistence.to_numpy(dtype=float)}


def is_better(task: dict, new: float, old: float, margin: float = 0.0) -> bool:
    return new >= old + margin if task["greater_is_better"] else new <= old - margin


def passes_gate(task: dict, value: float) -> bool:
    return value >= task["quality_gate"] if task["greater_is_better"] else value <= task["quality_gate"]


def _plot(task: dict, y: pd.Series, pred: np.ndarray, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    if task["type"] == "classification":
        ConfusionMatrixDisplay.from_predictions(y, pred >= 0.5, display_labels=["dry", "rain"], ax=ax,
                                                colorbar=False, cmap="Blues")
        ax.set_title("Confusion matrix (test, thr=0.5)")
    else:
        ax.scatter(y, pred, s=3, alpha=0.3)
        lims = [min(y.min(), pred.min()), max(y.max(), pred.max())]
        ax.plot(lims, lims, "k--", lw=1)
        ax.set_xlabel("actual tmax tomorrow, °C"); ax.set_ylabel("predicted"); ax.set_title("Predicted vs actual")
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def train_task(task_name: str, params: dict, train: pd.DataFrame, test: pd.DataFrame,
               num_features: list[str], cutoff: pd.Timestamp, data_info: dict) -> dict:
    task = params["tasks"][task_name]
    X_cols = num_features + CAT_FEATURES
    seed = params.get("seed", 42)
    with mlflow.start_run(run_name=f"train-{task_name}", nested=True) as run:
        mlflow.set_tags({"stage": "train", "task": task_name, "model_type": task["type"]})
        mlflow.log_params({f"model.{k}": v for k, v in task["params"].items()})
        mlflow.log_params({"task": task_name, "target": task["target"], "train_end": str(cutoff.date()),
                           "train_rows": len(train), "test_rows": len(test), "n_features": len(X_cols),
                           **data_info})
        # Dataset tracking: MLflow пази digest (хеш) на данните → знаем точно с какво е обучен моделът
        mlflow.log_input(mlflow.data.from_pandas(train[["date", "city", *num_features, task["target"]]],
                                                 name=f"train-{data_info['data_source']}",
                                                 targets=task["target"]), context="training")

        half_life = params.get("train", {}).get("recency_half_life_days")
        mlflow.log_param("recency_half_life_days", half_life)
        fit_kw = {}
        if half_life:
            age = (train.date.max() - train.date).dt.days.to_numpy()
            fit_kw["model__sample_weight"] = 0.5 ** (age / half_life)
        model = build_model(task, num_features, seed).fit(train[X_cols], train[task["target"]], **fit_kw)
        pred = predict(model, task, test[X_cols])
        metrics = compute_metrics(task, test[task["target"]], pred)
        mlflow.log_metrics({f"test_{k}": v for k, v in metrics.items()})
        for name, bp in baseline_predictions(task, train, test).items():
            bm = compute_metrics(task, test[task["target"]], bp)
            mlflow.log_metric(f"baseline_{name}_{task['primary_metric']}", bm[task["primary_metric"]])
            metrics[f"baseline_{name}"] = bm[task["primary_metric"]]

        primary = metrics[task["primary_metric"]]
        beats_baseline = all(is_better(task, primary, metrics[f"baseline_{b}"]) for b in ("climatology", "persistence"))
        gate_ok = passes_gate(task, primary) and beats_baseline
        mlflow.log_metric("quality_gate_passed", int(gate_ok))

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            _plot(task, test[task["target"]], pred, tmp / f"{task_name}_test_plot.png")
            mlflow.log_artifact(str(tmp / f"{task_name}_test_plot.png"), "plots")
            (tmp / "metrics.json").write_text(json.dumps(metrics, indent=2))
            mlflow.log_artifact(str(tmp / "metrics.json"))
            # референтни данни за drift проверката по-късно
            ref = train[["date", "city", *num_features]]
            ref = ref.sample(min(REFERENCE_SAMPLE, len(ref)), random_state=seed).sort_values("date")
            ref.round(3).to_csv(tmp / "reference_features.csv.gz", index=False)
            mlflow.log_artifact(str(tmp / "reference_features.csv.gz"), "reference")

        info = mlflow.sklearn.log_model(
            model, name="model", registered_model_name=task["registered_model"],
            signature=infer_signature(test[X_cols].head(200), pred[:200]),
            input_example=test[X_cols].head(3), serialization_format="cloudpickle",
        )
        version = str(info.registered_model_version)
        client = mlflow.MlflowClient()
        client.set_registered_model_alias(task["registered_model"], "challenger", version)
        for k, v in {"train_end": str(cutoff.date()), "primary_metric": task["primary_metric"],
                     task["primary_metric"]: f"{primary:.4f}", "data_source": data_info["data_source"],
                     "git_sha": os.environ.get("GITHUB_SHA", "local")}.items():
            client.set_model_version_tag(task["registered_model"], version, k, v)
        print(f"  [{task_name}] v{version}: {task['primary_metric']}={primary:.4f} "
              f"(climatology {metrics['baseline_climatology']:.4f}, persistence {metrics['baseline_persistence']:.4f}), "
              f"gate={'OK' if gate_ok else 'FAIL'}")
        return {"task": task_name, "version": version, "run_id": run.info.run_id, "metrics": metrics,
                "primary": primary, "gate_ok": gate_ok, "model": model}
