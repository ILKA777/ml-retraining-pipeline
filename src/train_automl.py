import sys, json
import mlflow, pandas as pd
from pycaret.classification import setup, compare_models, finalize_model, save_model, pull
from config import *

bootstrap = "--bootstrap" in sys.argv
mlflow.set_tracking_uri(MLFLOW_URI)   # ДО setup(), иначе PyCaret залогирует в локальный mlruns
mlflow.set_experiment(EXPERIMENT)

# bootstrap: первая модель на reference; иначе переобучаем на обучающей части свежих данных
data = pd.read_csv(REF if bootstrap else CUR_TRAIN)

setup(data, target=TARGET, session_id=42, fold=5,
      log_experiment=True, experiment_name=EXPERIMENT,
      log_plots=False, log_profile=False, log_data=False,
      html=False, verbose=False, n_jobs=1)

best = compare_models(sort="AUC", include=["lr", "rf", "et", "gbc", "lightgbm"])
row = pull().iloc[0]                 # первая строка таблицы CV = лучшая модель
final = finalize_model(best)         # дообучение на всех данных
save_model(final, "models/best_model")
mlflow.end_run()                     # PyCaret оставляет свой run открытым

json.dump({"algo": type(best).__name__, "bootstrap": bootstrap, "n_rows": len(data),
           "cv_auc": float(row["AUC"]), "cv_accuracy": float(row["Accuracy"]),
           "cv_recall": float(row["Recall"]), "cv_precision": float(row["Prec."]),
           "cv_f1": float(row["F1"])}, open("models/metrics.json", "w"))
print("trained:", type(best).__name__, "AUC", float(row["AUC"]))
