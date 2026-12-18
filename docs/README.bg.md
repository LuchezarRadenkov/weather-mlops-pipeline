# MLOps pipeline за прогноза на времето в България (MLflow)

Това е продължение на ноутбука `weather_bg/bg_weather_forecast.ipynb`. Там моделът се обучава **веднъж**, на ръка.
Тук същата задача е превърната в **система**, която живее сама:

- тегли нови данни;
- проверява ги;
- решава дали моделът е остарял;
- преобучава;
- сравнява новия модел със стария;
- пуска по-добрия в продукция;
- пази история на всичко.

```
                ┌──────────── GitHub Actions cron (пон. и четв.) ────────────┐
                ▼                                                             │
 Open-Meteo ─► 1. ingest ─► 2. validate ─► 3. drift check ──(всичко е ОК)──► край
                              │ грешка          │ drift / спад / стар модел
                              ▼                 ▼
                         job-ът пада    4. features ─► 5. train ─► 6. evaluate
                         (имейл)                                     │
                                                                     ▼
                       MLflow Tracking ◄── params, metrics, plots, dataset hash
                       MLflow Registry ◄── 7. register (@challenger)
                                              │ по-добър и минава gate?
                                              ▼
                                         8. promote (@champion) ─► FastAPI /reload
```

Има два модела. Всеки е отделен регистриран модел в MLflow:

| задача | регистриран модел | цел | главна метрика |
|---|---|---|---|
| `rain` | `weather-rain` | вали ли утре (≥ 1 mm) | ROC-AUC (по-високо = по-добре) |
| `tmax` | `weather-tmax` | максимална температура утре | MAE в °C (по-ниско = по-добре) |

---

## Бърз старт (Windows, PowerShell)

Нужен е Python 3.11–3.13. Проверено е с 3.13 на Linux. На Windows не е пускано (виж „Какво не е тествано“).

```powershell
cd mlops_pipeline
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1          # ако PowerShell откаже: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install -r requirements-dev.txt

# 1) целият pipeline: тегли данни от Open-Meteo, обучава, регистрира, промотира
python -m weather_mlops run

# 2) разгледай експериментите в браузъра → http://127.0.0.1:5000
mlflow ui --backend-store-uri sqlite:///mlflow.db

# 3) в нов терминал: пусни API-то → http://127.0.0.1:8000/docs
python -m weather_mlops serve
```

Без интернет (или за бърз опит) добави `--source synthetic` към `run`. Тогава се генерират реалистични синтетични данни.
Първото теглене от Open-Meteo отнема около минута. Нужни са 8 заявки, по една за град.

### Всички команди

| команда | какво прави |
|---|---|
| `python -m weather_mlops run` | целият pipeline. Сам решава дали да обучава |
| `python -m weather_mlops run --force` | обучава задължително (промоцията пак минава през проверките) |
| `python -m weather_mlops run --skip-ingest` | ползва вече изтеглените данни |
| `python -m weather_mlops run --task rain` | само единия модел |
| `python -m weather_mlops drift` | само drift проверка. Пише `reports/drift_report.html`. Exit code 10 = трябва преобучение |
| `python -m weather_mlops status` | коя версия е champion / challenger / previous-champion |
| `python -m weather_mlops rollback --task rain` | връща предишния champion |
| `python -m weather_mlops serve` | FastAPI на порт 8000 |
| `python -m pytest` | 19 теста, около 1 минута |

Настройките са в `params.yaml`: градове, период, прагове, хиперпараметри.
Стойностите оттам се логват в MLflow при всеки run, заедно с хеш на целия файл.

### Демо: drift → преобучение → промоция

```powershell
Remove-Item -Recurse -Force mlflow.db, mlruns, data, reports -ErrorAction SilentlyContinue
python -m weather_mlops run --source synthetic               # v1 става champion
python -m weather_mlops run --source synthetic               # „без преобучение — няма drift“
python -m weather_mlops run --source synthetic --warming 4   # +4 °C от юли → drift → v2
python -m weather_mlops status
start reports\drift_report.html
```

При мен на третата стъпка drift проверката намери 24% дрейфнали признаци: `tmean_roll7`, `tmax`, `tmean` и други. Затова pipeline-ът преобучи:

- `rain` v2 стана champion: ROC-AUC 0.7126 срещу 0.7077 на стария модел, върху същия test период;
- `tmax` v2 **не** беше промотиран. Подобрението беше 0.014 °C, а изискването е поне 0.02.

И двата изхода са нормални. Преобучението не гарантира по-добър модел. Точно за това има проверка преди промоция.

---

## Концепциите, обяснени

### 1. Experiment tracking: „кой модел с какво е обучен?“

Без tracking след месец няма да помниш кой run с кои параметри и кои данни е дал ROC-AUC 0.81.
MLflow записва това при всеки train run (`weather_mlops/train.py`):

- **params**:
  - хиперпараметрите;
  - `train_end`;
  - броят редове;
  - `data_source`;
  - `data_hash` (SHA-256 на CSV-то);
  - `params_hash` (хеш на params.yaml);
  - `recency_half_life_days`.
- **metrics**:
  - `test_roc_auc`, `test_f1`, `test_brier` / `test_mae`, `test_rmse`, `test_r2`;
  - baseline метриките;
  - `quality_gate_passed`.
- **artifacts**:
  - графика (confusion matrix или predicted vs actual);
  - `metrics.json`;
  - `promotion_decision.json` (защо е или не е промотиран);
  - референтна извадка от признаците за drift проверката.
- **dataset** (`mlflow.log_input`): digest и схема на обучаващите данни.
- **model**: sklearn pipeline със **signature**. Signature е схемата на входа и изхода. MLflow проверява входа при predict.

Run-овете са вложени. Има parent run `pipeline` с данните и валидацията. Под него са child run-ове `train-rain` и `train-tmax`.
В MLflow UI ги отваряш с „+“ до parent run-а.

**Защо хеш на данните, а не DVC?** DVC версионира самите файлове. Тук данните могат винаги да се изтеглят отново от Open-Meteo за същия период.
Затова хешът стига, за да докажеш, че два run-а са с еднакви данни. DVC е добра следваща стъпка, ако данните станат твои и не могат да се изтеглят пак.

### 2. Model Registry и aliases: champion / challenger

Registry-то е каталог с версии на модела: v1, v2, v3…
Всяка версия сочи към run-а, който я е създал. Така от модела в продукция стигаш до точните данни и параметри (*lineage*).

**Aliases** са подвижни етикети върху версиите:

- `@challenger` е най-новата обучена версия, кандидатът;
- `@champion` е версията, която API-то сервира: `models:/weather-rain@champion`;
- `@previous-champion` е предишният champion, за rollback с една команда.

Serving кодът никога не съдържа номер на версия. Сменяш alias-а и API-то взима новия модел след `POST /reload`.
В по-старите MLflow имаше „stages“ (Staging/Production). Те са deprecated от MLflow 2.9 и са заменени от aliases.

### 3. Правило за промоция: кога новият модел е „по-добър“?

`weather_mlops/registry.py` промотира challenger-а само ако **и трите** условия са изпълнени:

1. **Бие baseline-ите.** Те са климатология (средното за този град и тази седмица) и persistence (утре = днес).
   ROC-AUC 0.72 звучи добре, но е безсмислен, ако климатологията дава 0.72.
2. **Минава quality gate**: ROC-AUC ≥ 0.70 и MAE ≤ 3.0 °C (от `params.yaml`).
3. **Бие champion-а с поне `min_improvement`** върху **един и същ** test период (последните 90 дни).
   Без минимално подобрение моделът би се сменял при всеки run заради шум от 0.0001.

**Честно сравнение.** Champion-ът е обучен с по-ранен cutoff, защото датите само вървят напред. Значи никога не е виждал текущия test период.
Ако все пак го е виждал, кодът пише предупреждение.

### 4. Data validation: спри боклука преди модела

`weather_mlops/validate.py` проверява:

- колоните;
- дубликатите по (град, дата);
- липсващите градове;
- дела на липсващите стойности;
- физическите граници (например налягане 940–1065 hPa, влажност 0–100%);
- `tmin > tmax`;
- дупките в датите.

При **грешка** pipeline-ът спира, run-ът остава FAILED в MLflow, а в GitHub Actions job-ът пада и получаваш имейл.
Най-опасните бъгове в ML не хвърлят exception. Моделът просто тихо дава лоши прогнози.
В реален проект същото се прави с pandera или Great Expectations. Тук е на ръка, за да се вижда идеята.

### 5. Drift: кога моделът остарява?

`weather_mlops/drift.py` следи три сигнала:

- **Data drift.** Изместило ли се е разпределението на входа?
  Мери се с **PSI** (Population Stability Index) по признак: под 0.1 е стабилно, от 0.1 до 0.2 е умерено, над 0.2 е значимо.
  Ако повече от 20% от признаците са над 0.2, следва преобучение.
- **Performance drift.** Последните 30 дни вече имат истински отговор, защото знаем дали е валяло.
  Сравняваме метриката на champion-а с тази при регистрацията. Относителен спад над 15% води до преобучение.
- **Възраст.** Champion, по-стар от 30 дни, се преобучава по график.

Два капана, които кодът избягва:

- **Сезонност.** Декември винаги „дрейфва“ спрямо цялата година. Затова текущият прозорец се сравнява само със **същите месеци** от референтните данни.
  Тестът `test_data_drift_detects_warming_but_not_season` проверява точно това.
- **Малки извадки.** PSI е изместен нагоре, когато има малко данни. При 60 реда и 10 кошчета дава фалшиви тревоги, което видях в тестовете.
  Затова броят кошчета намалява при малко данни.

Отчетът е в `reports/drift_report.html` и е логнат и в MLflow (run `drift-check`).
Evidently AI прави подобни отчети. Тук е на ръка, за да разбереш формулата.

### 6. Recency weighting

При затопляне от юли моделът беше обучен на 11 години стари данни и 2 месеца нови. Преобучението почти не помагаше.
Затова всеки ред има тегло `0.5^(възраст / 730 дни)`: данните отпреди 2 години тежат наполовина.
При синтетичното затопляне MAE за tmax падна от 1.86 на 1.78 °C. Настройва се с `train.recency_half_life_days` (`null` = изключено).

### 7. Training/serving skew

Моделът иска признаци: лагове и плъзгащи средни. Клиентът има само сурови дневни данни.
Ако API-то смята признаците с **друг** код, прогнозите тихо се развалят.
Затова и обучението, и `serve.py` викат **една и съща** функция `features.make_features()`. Тестът `test_serving_features_equal_training_features` го гарантира.

Затова не е ползван директно `mlflow models serve`. Той очаква готови признаци.

### 8. Автоматично преобучение (GitHub Actions)

`.github/workflows/retrain.yml` се пуска в понеделник и четвъртък в 05:00 UTC. Може и ръчно, от таба Actions с бутон „Run workflow“.
Пуска `python -m weather_mlops run --source open-meteo`. Pipeline-ът сам решава дали да обучава и дали да промотира.

**Къде живее MLflow в CI?** GitHub runner-ите се трият след всеки job. Има два варианта:

- **По подразбиране:** `mlflow.db` и `mlruns/` се пазят в GitHub Actions cache между run-овете.
  Cache, неползван 7 дни, се трие. Затова графикът е два пъти седмично.
  Добре е за портфолио. За истинска продукция е крехко.
- **Препоръчително:** отдалечен MLflow сървър.
  DagsHub дава безплатен MLflow сървър към repo. Има и Databricks Free Edition.
  Добавяш secrets `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME` и `MLFLOW_TRACKING_PASSWORD` в Settings → Secrets → Actions.
  Кодът ги взима автоматично (env има предимство пред `params.yaml`).
  Не съм проверявал текущите им условия.

`ci.yml` пуска тестовете при всеки push.

### 9. Serving

```powershell
python -m weather_mlops serve
```

| endpoint | какво прави |
|---|---|
| `GET /health` | 503, ако няма champion. Иначе показва версиите |
| `POST /predict` | `{"city": "Sofia", "history": [...]}`: поне 8 последователни дни сурови данни, последният е „днес“. Връща вероятност за дъжд и tmax за утре, с номера на версията |
| `GET /forecast/{city}` | тегли последните 10 дни от Open-Meteo и прогнозира утре |
| `POST /reload` | зарежда новия champion без рестарт |

Пример за `/predict` има в Swagger UI на `/docs`. Полетата са: `date`, `tmax`, `tmin`, `tmean`, `precip`, `wind_max`, `wind_dir`, `radiation`, `rh_mean`, `pressure`, `cloud`.

Как се връзва с другия ти проект `model_api/`: там моделът е файл, вграден в Docker image. Тук API-то пита registry-то кой е champion.
Следваща стъпка е да ги съчетаеш: Docker image + `MLFLOW_TRACKING_URI` към отдалечен сървър.

---

## Структура

```
mlops_pipeline/
├── params.yaml               # всички настройки
├── weather_mlops/
│   ├── __main__.py           # CLI: python -m weather_mlops ...
│   ├── config.py             # params.yaml, MLflow URI, хешове
│   ├── ingest.py             # Open-Meteo + синтетичен генератор (с опция за затопляне)
│   ├── validate.py           # проверки на данните
│   ├── features.py           # признаци (общи за train и serve), хронологичен split
│   ├── train.py              # обучение, метрики, baselines, логване, регистрация
│   ├── registry.py           # champion/challenger, промоция, rollback, status
│   ├── drift.py              # PSI, performance, възраст → решение + HTML отчет
│   ├── pipeline.py           # оркестрация на стъпките
│   └── serve.py              # FastAPI
├── tests/                    # 19 теста: данни, drift, целият жизнен цикъл, API
└── .github/workflows/        # ci.yml (тестове), retrain.yml (cron)
```

Ползва се обикновен Python вместо Airflow или Prefect, за да се чете отгоре надолу.
Всяка стъпка е отделна функция, така че после лесно става task в Prefect.

## Допускания (кажи ако искаш друго)

- **Основа:** метеорологичният ти проект. Същите 8 града и същата дефиниция „вали“ = ≥ 1 mm. Имената на градовете са на латиница, за да няма проблеми с кодировки в пътища и JSON.
- **Модели:** само HistGradientBoosting (rain и tmax). LSTM/Transformer от ноутбука не са включени, защото pipeline-ът трябва да е бърз и да върви на CPU в CI.
- **Данни:** от 2015 г. Последните 90 дни са test и **не влизат** в обучението. Компромисът е, че моделът „изостава“ с 90 дни. Вариант за v2: след решението за промоция да се дообучи върху всичко.
- **Праг за дъжд:** 0.5 (в ноутбука беше тюниран). Връщаме и вероятността.
- **Праговете** (quality gate 0.70, PSI 0.2, спад 15%) са разумни начални стойности, не са калибрирани върху реалните данни.

## Какво е тествано и какво не

Тествано тук на Linux с Python 3.13, MLflow 3.18.1 и scikit-learn 1.10.0:

- 19/19 теста минават;
- целият жизнен цикъл с CLI-то на синтетични данни: първо обучение, run без drift, drift демо, промоция, rollback;
- `serve` с истински uvicorn: `/health` и `/predict`;
- `mlflow ui` (отговаря с 200 и показва регистрираните модели).

**Не е тествано:**

- **Истински данни от Open-Meteo.** Сайтът е блокиран в моята среда. Възможно е някоя дневна променлива (`pressure_msl_mean`, `relative_humidity_2m_mean`, `cloud_cover_mean`) да липсва за част от периода и валидацията да спре. Тогава ми прати грешката.
- **`GET /forecast/{city}`** по същата причина. Връща 502 с ясно съобщение, когато Open-Meteo не отговаря.
- **Windows.**
- **GitHub Actions** (няма свързан repo).
- **Отдалечен MLflow сървър.**
- **Числата по-горе** (ROC-AUC около 0.71, MAE около 1.6 °C) са от **синтетични** данни. Истинските ще са други.

## Какво да кажеш на интервю

- „Моделът се преобучава автоматично, но в продукция влиза само ако бие текущия модел върху един и същ test период, бие baseline-ите и минава quality gate. Всяко решение е записано в MLflow с причината.“
- „Drift детекцията е сезонно съпоставена. Иначе всеки декември би вдигал фалшива тревога. Намерих и bias на PSI при малки извадки.“
- „Признаците се смятат с един и същ код при обучение и serving, и има тест за това.“
- „Rollback е една команда: преместване на alias в MLflow registry-то.“

## Идеи за v2

- Отдалечен MLflow (DagsHub) + Docker image на API-то, който чете от registry-то.
- Дообучение върху всички данни след промоция.
- Prefect flow вместо `pipeline.py`.
- Hyperparameter search с Optuna, всеки trial като nested run.
- Shadow deployment: challenger-ът прогнозира паралелно, без да се показва, и се сравнява на живо.
