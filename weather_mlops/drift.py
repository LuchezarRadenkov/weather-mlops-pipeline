"""Стъпка 0 (в автоматичния режим): Трябва ли изобщо да преобучаваме?

Три сигнала → преобучение, ако някой е „червен“:
  1. Data drift    — разпределението на входните признаци се е изместило (PSI).
  2. Performance   — champion-ът се представя по-зле върху най-новите дни, за които вече знаем отговора.
  3. Age           — champion-ът е по-стар от max_model_age_days (преобучение по график).

ВАЖНО за времето: зимните дни винаги „дрейфват“ спрямо цялата година. Затова сравняваме
текущия прозорец с референтни данни от СЪЩИТЕ месеци (сезонно съпоставяне).
"""
from __future__ import annotations

import html
import json
import tempfile
import time
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

from .features import CAT_FEATURES, feature_columns, make_features
from .registry import CHAMPION, get_alias, load_alias
from .train import REFERENCE_ARTIFACT, compute_metrics, predict

CALENDAR = {"doy_sin", "doy_cos"}  # календарни признаци — дрейфват по дефиниция, не ги броим


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index. <0.1 стабилно, 0.1–0.2 умерено, >0.2 значимо изместване."""
    reference, current = reference[~np.isnan(reference)], current[~np.isnan(current)]
    if len(reference) < bins or len(current) < bins:
        return float("nan")
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # почти константен признак (напр. валеж през сухо лято)
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref_pct = np.histogram(reference, edges)[0] / len(reference)
    cur_pct = np.histogram(current, edges)[0] / len(current)
    ref_pct, cur_pct = np.clip(ref_pct, 1e-4, None), np.clip(cur_pct, 1e-4, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def data_drift(reference: pd.DataFrame, current: pd.DataFrame, cfg: dict) -> dict:
    months = sorted(current.date.dt.month.unique())
    ref = reference[reference.date.dt.month.isin(months)]
    cols = [c for c in current.columns if c in ref.columns and c not in CALENDAR | {"date", *CAT_FEATURES}]
    # PSI е изместен нагоре при малки извадки (празни/полупразни кошчета) → по-малко кошчета при малко данни
    bins = int(np.clip(len(current) // 25, 3, 10))
    scores = {c: psi(ref[c].to_numpy(float), current[c].to_numpy(float), bins) for c in cols}
    scores = {c: s for c, s in scores.items() if not np.isnan(s)}
    drifted = sorted([c for c, s in scores.items() if s > cfg["psi_threshold"]], key=lambda c: -scores[c])
    share = len(drifted) / max(len(scores), 1)
    return {"months_compared": [int(m) for m in months], "reference_rows": int(len(ref)),
            "current_rows": int(len(current)), "psi_bins": bins, "psi": scores, "drifted_features": drifted,
            "drifted_share": share, "alert": share > cfg["max_drifted_share"]}


def performance_check(task: dict, current_labeled: pd.DataFrame, num_features: list[str], cfg: dict) -> dict:
    mv = get_alias(task["registered_model"], CHAMPION)
    metric = task["primary_metric"]
    if mv is None:
        return {"alert": False, "note": "няма champion"}
    if len(current_labeled) < cfg["min_labeled_rows"]:
        return {"alert": False, "note": f"само {len(current_labeled)} реда с етикет"}
    model = load_alias(task["registered_model"], CHAMPION)
    cur = compute_metrics(task, current_labeled[task["target"]],
                          predict(model, task, current_labeled[num_features + CAT_FEATURES]))[metric]
    ref = float(mv.tags.get(metric, "nan"))
    rel_drop = (ref - cur) / abs(ref) if task["greater_is_better"] else (cur - ref) / abs(ref)
    return {"metric": metric, "at_registration": ref, "recent": cur, "relative_drop": rel_drop,
            "alert": bool(rel_drop > cfg["max_metric_drop"])}


def check(params: dict, raw: pd.DataFrame, log_to_mlflow: bool = True) -> dict:
    cfg = params["drift"]
    first_task = next(iter(params["tasks"].values()))
    champ = get_alias(first_task["registered_model"], CHAMPION)
    if champ is None:
        return {"retrain": True, "reasons": ["няма champion модел — първо обучение"]}

    feats = make_features(raw, params["features"]["rain_mm"])
    num = feature_columns(feats)
    recent = feats[feats.date > feats.date.max() - pd.Timedelta(days=cfg["window_days"])].dropna(subset=num)
    with tempfile.TemporaryDirectory() as tmp:
        ref_path = mlflow.artifacts.download_artifacts(run_id=champ.run_id, artifact_path=REFERENCE_ARTIFACT, dst_path=tmp)
        reference = pd.read_csv(ref_path, parse_dates=["date"])

    report = {"window": [str(recent.date.min().date()), str(recent.date.max().date())],
              "data_drift": data_drift(reference, recent, cfg), "performance": {}, "reasons": []}
    for task_name, task in params["tasks"].items():
        labeled = recent.dropna(subset=[task["target"]])
        try:
            report["performance"][task_name] = performance_check(task, labeled, num, cfg)
        except Exception as e:  # напр. champion с друг набор признаци
            report["performance"][task_name] = {"alert": True, "note": f"грешка при оценка: {e}"}

    age_days = (time.time() * 1000 - champ.creation_timestamp) / 86_400_000
    report["champion_age_days"] = round(age_days, 1)
    if report["data_drift"]["alert"]:
        report["reasons"].append(f"data drift: {report['data_drift']['drifted_share']:.0%} от признаците "
                                 f"({', '.join(report['data_drift']['drifted_features'][:5])})")
    for t, p in report["performance"].items():
        if p.get("alert"):
            report["reasons"].append(f"performance [{t}]: " + (
                f"{p['metric']} {p['at_registration']:.3f} → {p['recent']:.3f}" if "recent" in p else p.get("note", "")))
    if age_days > cfg["max_model_age_days"]:
        report["reasons"].append(f"champion е на {age_days:.0f} дни (> {cfg['max_model_age_days']})")
    report["retrain"] = bool(report["reasons"])

    out_dir = Path("reports")
    out_dir.mkdir(exist_ok=True)
    (out_dir / "drift_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    (out_dir / "drift_report.html").write_text(render_html(report), encoding="utf-8")
    if log_to_mlflow:
        with mlflow.start_run(run_name="drift-check", nested=mlflow.active_run() is not None):
            mlflow.set_tags({"stage": "drift", "retrain": str(report["retrain"])})
            mlflow.log_metrics({"drifted_share": report["data_drift"]["drifted_share"],
                                "champion_age_days": age_days,
                                **{f"psi_{k}": v for k, v in report["data_drift"]["psi"].items()}})
            mlflow.log_artifacts(str(out_dir), "drift")
    return report


def render_html(report: dict) -> str:
    rows = "".join(
        f"<tr style='background:{'#fdd' if v > 0.2 else '#fff'}'><td>{html.escape(k)}</td><td>{v:.3f}</td></tr>"
        for k, v in sorted(report["data_drift"]["psi"].items(), key=lambda kv: -kv[1]))
    reasons = "".join(f"<li>{html.escape(r)}</li>" for r in report["reasons"]) or "<li>няма</li>"
    perf = html.escape(json.dumps(report["performance"], ensure_ascii=False, indent=2, default=float))
    return f"""<!doctype html><meta charset="utf-8"><title>Drift report</title>
<body style="font-family:sans-serif;max-width:800px;margin:2em auto">
<h1>Drift report</h1><p>Прозорец: {report['window'][0]} → {report['window'][1]},
сравнен с месеци {report['data_drift']['months_compared']} от референтните данни.</p>
<h2>Решение: {'🔁 ПРЕОБУЧЕНИЕ' if report['retrain'] else '✅ без преобучение'}</h2><ul>{reasons}</ul>
<h2>Performance</h2><pre>{perf}</pre>
<h2>PSI по признак</h2><table border=1 cellpadding=4><tr><th>признак</th><th>PSI</th></tr>{rows}</table></body>"""
