import json, mlflow
from mlflow.tracking import MlflowClient
from pycaret.classification import load_model
from config import *

m = json.load(open("models/metrics.json"))
mlflow.set_tracking_uri(MLFLOW_URI)
mlflow.set_experiment(EXPERIMENT)
model = load_model("models/best_model")

with mlflow.start_run(run_name="registered_best"):
    mlflow.log_params({k: m[k] for k in ("algo", "bootstrap", "n_rows")})
    mlflow.log_metrics({k: v for k, v in m.items() if k.startswith("cv_")})
    mlflow.log_artifact("models/best_model.pkl")
    mlflow.log_artifact("models/metrics.json")
    mlflow.sklearn.log_model(model, "model", registered_model_name=MODEL_NAME)

client = MlflowClient()
ver = max(client.search_model_versions(f"name='{MODEL_NAME}'"), key=lambda v: int(v.version))
client.set_model_version_tag(MODEL_NAME, ver.version, "cv_auc", str(m["cv_auc"]))

if m["bootstrap"]:
    client.transition_model_version_stage(MODEL_NAME, ver.version, "Production")
    print(f"v{ver.version} -> Production (bootstrap)")
elif m["cv_auc"] >= MIN_AUC:      # гейт по метрикам -> Staging
    client.transition_model_version_stage(MODEL_NAME, ver.version, "Staging",
                                          archive_existing_versions=True)
    print(f"v{ver.version} -> Staging (AUC={m['cv_auc']:.3f})")
else:
    print(f"v{ver.version} AUC {m['cv_auc']:.3f} < {MIN_AUC}: стадия не назначена")
