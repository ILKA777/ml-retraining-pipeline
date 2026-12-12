import sys, mlflow
from mlflow.tracking import MlflowClient
from config import *

if open("logs/promote.flag").read().strip() != "1":
    sys.exit("A/B не пройден, модель остаётся в Staging")
mlflow.set_tracking_uri(MLFLOW_URI)
c = MlflowClient()
v = c.get_latest_versions(MODEL_NAME, stages=["Staging"])[0]
c.transition_model_version_stage(MODEL_NAME, v.version, "Production",
                                 archive_existing_versions=True)
print("promoted v", v.version)
