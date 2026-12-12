import os, subprocess
from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.python import ShortCircuitOperator

PROJ = os.environ["PROJECT_DIR"]
PY = os.environ["ML_PYTHON"]          # python из окружения ml-pipeline (PyCaret + MLflow)
ENV = f"cd {PROJ} && PYTHONPATH={PROJ}"

def drift_detected():
    # drift.py: exit 10 = drift > threshold, exit 0 = drift нет, иное = ошибка
    r = subprocess.run([PY, "src/drift.py"], cwd=PROJ, capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": PROJ})
    print(r.stdout, r.stderr)
    if r.returncode == 10:
        return True                    # идём дальше: переобучение
    if r.returncode == 0:
        return False                   # ShortCircuit пропустит все downstream-задачи
    raise RuntimeError(f"drift.py failed: {r.stderr}")

with DAG("drift_retrain", start_date=datetime(2026, 1, 1), schedule="@daily",
         catchup=False, default_args={"retries": 1, "retry_delay": timedelta(minutes=2)},
         tags=["ml", "drift"]) as dag:
    check = ShortCircuitOperator(task_id="check_drift", python_callable=drift_detected)
    train = BashOperator(task_id="automl_train",
                         bash_command=f"{ENV} {PY} src/train_automl.py",
                         execution_timeout=timedelta(minutes=30))
    register = BashOperator(task_id="register_model",
                            bash_command=f"{ENV} {PY} src/register.py")
    check >> train >> register
