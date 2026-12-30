# ML-процесс от мониторинга drift до A/B-теста

Датасет: sklearn breast_cancer (бинарная классификация). Стек: Airflow, PyCaret, MLflow, Flask.

## Архитектура
drift.py (PSI) -> Airflow ShortCircuit -> train_automl.py (PyCaret) -> register.py (MLflow Registry, Staging)
-> Flask-роутер app.py (A = Production, B = Staging) -> analyze_ab.py -> promote.py

## Структура
- `dags/drift_retrain_dag.py` - DAG (`@daily`): check_drift -> automl_train -> register_model
- `src/drift.py` - PSI по признакам, exit code 10 при drift > порога
- `src/train_automl.py` - setup / compare_models / finalize_model / save_model, log_experiment=True
- `src/register.py` - регистрация в MLflow Registry, стадия Staging при AUC >= порога
- `app.py` - Flask A/B-роутер: sticky-распределение по хэшу user_id, динамическая доля B через POST /config, лог в CSV
- `src/simulate_traffic.py`, `src/analyze_ab.py`, `src/promote.py` - трафик, анализ, перевод в Production
- `.env.example` - параметры (порог PSI, доля трафика, пути)
- `AB_pipeline_report.pdf` - подробный отчёт

## Запуск
1. `pip install -r requirements-lock.txt` (Python 3.11, mlflow 2.16.x, pycaret 3.3.2, sqlalchemy 2.0.x)
2. `mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts --port 5000`
3. `cp .env.example .env` и заполнить значения
4. `PYTHONPATH=. python src/make_data.py`
5. `PYTHONPATH=. python src/train_automl.py --bootstrap && PYTHONPATH=. python src/register.py` (v1 в Production)
6. Airflow (отдельное окружение, 2.10.5): `airflow dags test drift_retrain <дата>`
7. `PYTHONPATH=. python app.py`, затем `python src/simulate_traffic.py` и `python src/analyze_ab.py`

## Результаты A/B (50/50, 114 запросов с отложенной выборки)
| Метрика | A (v1, Production) | B (v3, Staging) |
|---|---|---|
| Accuracy | 0.982 | 0.949 |
| Recall | 0.970 | 0.949 |
| F1 | 0.985 | 0.961 |
| ROC-AUC | 1.000 | 0.987 |
| Средняя стоимость ошибки | 1.82 | 3.56 |

p-value: chi-square 0.66, t-test accuracy 0.34, t-test стоимость 0.56. Значимых различий нет.

**Вывод:** новая модель преимущества не показала, остаётся в Staging, Production не меняется. Для обнаружения разницы в 3-4 п.п. нужна выборка в сотни запросов на группу.

## Заметка про утечку данных
В первом прогоне B показала идеальные метрики (1.0): модель обучалась на тех же строках, которые потом пошли в A/B. После разделения `current.csv` на train и live (`current_train.csv` / `current_live.csv`) результат стал реалистичным.

## Заметка про версии
PyCaret 3.3.2 несовместим с MLflow 3.x, поэтому зафиксирован mlflow 2.16.2. Стадии Staging/Production в MLflow deprecated (с 2.9), но в 2.16 работают.
