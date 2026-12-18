"""CLI: python -m weather_mlops <команда>. Работи еднакво на Windows, Linux и в GitHub Actions (без make)."""
from __future__ import annotations

import argparse
import json
import sys

from .config import load_params, setup_mlflow


def _drift_demo_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--warming", type=float, help="демо: синтетично затопляне с N °C (само при --source synthetic)")
    p.add_argument("--drift-from", default="2026-07-01", help="демо: от коя дата започва затоплянето")


def main(argv: list[str] | None = None) -> int:
    # Windows конзола/пренасочен изход може да е cp1251/cp1252 → кирилицата и емоджитата биха гръмнали
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(prog="python -m weather_mlops", description=__doc__)
    ap.add_argument("--params", default=None, help="път до params.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run", help="целият pipeline; сам решава дали да преобучи (drift/age)")
    p.add_argument("--force", action="store_true", help="преобучи без значение от drift проверката")
    p.add_argument("--source", choices=["auto", "open-meteo", "synthetic"])
    p.add_argument("--skip-ingest", action="store_true", help="ползвай вече изтеглените данни")
    p.add_argument("--task", action="append", help="само тази задача (rain/tmax); може няколко пъти")
    _drift_demo_args(p)

    p = sub.add_parser("ingest", help="само тегли данните")
    p.add_argument("--source", choices=["auto", "open-meteo", "synthetic"])
    _drift_demo_args(p)

    sub.add_parser("validate", help="валидира data/raw/*.csv")
    sub.add_parser("drift", help="само drift проверка срещу текущия champion (exit 10 = трябва преобучение)")
    sub.add_parser("status", help="кои версии са champion/challenger")
    p = sub.add_parser("rollback", help="върни предишния champion")
    p.add_argument("--task", required=True)
    p = sub.add_parser("serve", help="FastAPI с champion моделите")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)

    a = ap.parse_args(argv)
    params = load_params(a.params)
    if getattr(a, "warming", None):
        params["data"]["synthetic"] = {"warming": a.warming, "drift_from": a.drift_from}

    if a.cmd == "run":
        from .pipeline import run
        res = run(params, force=a.force, source=a.source, skip_ingest=a.skip_ingest, tasks=a.task)
        print(json.dumps({k: v for k, v in res.items() if k != "decision"}, indent=2, ensure_ascii=False, default=str))
    elif a.cmd == "ingest":
        from .ingest import ingest
        ingest(params, source=a.source)
    elif a.cmd == "validate":
        from .ingest import load_raw
        from .validate import validate_or_raise
        validate_or_raise(load_raw(params["data"]["path"]), list(params["data"]["cities"]))
    elif a.cmd == "drift":
        from .drift import check
        from .ingest import load_raw
        setup_mlflow(params)
        rep = check(params, load_raw(params["data"]["path"]))
        print("Преобучение:", rep["retrain"], "—", "; ".join(rep["reasons"]) or "няма причини")
        print("Отчет: reports/drift_report.html")
        return 10 if rep["retrain"] else 0
    elif a.cmd == "status":
        from .registry import status
        setup_mlflow(params)
        print(json.dumps(status(params), indent=2, ensure_ascii=False))
    elif a.cmd == "rollback":
        from .registry import rollback
        setup_mlflow(params)
        try:
            rollback(params, a.task)
        except RuntimeError as e:
            print("❌", e)
            return 1
    elif a.cmd == "serve":
        import uvicorn
        from .serve import create_app
        uvicorn.run(create_app(params), host=a.host, port=a.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
