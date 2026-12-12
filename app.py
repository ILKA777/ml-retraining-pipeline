import csv, os, uuid, hashlib, threading
from datetime import datetime, timezone
import mlflow, pandas as pd
from mlflow.tracking import MlflowClient
from flask import Flask, request, jsonify
from config import *

mlflow.set_tracking_uri(MLFLOW_URI)
app = Flask(__name__)
lock = threading.Lock()
state = {"b_share": B_SHARE}
MODELS = {}
HEADER = ["ts", "request_id", "user_id", "arm", "model_version",
          "features", "proba", "prediction", "true_label"]

def load():
    MODELS.clear()
    c = MlflowClient()
    for arm, stage in (("A", "Production"), ("B", "Staging")):
        v = c.get_latest_versions(MODEL_NAME, stages=[stage])
        if v:
            MODELS[arm] = {"model": mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{stage}"),
                           "version": v[0].version, "stage": stage}

def init_log():
    os.makedirs(os.path.dirname(AB_LOG), exist_ok=True)
    if not os.path.exists(AB_LOG):
        with open(AB_LOG, "w", newline="") as f:
            csv.writer(f).writerow(HEADER)

def log_row(row):
    with lock, open(AB_LOG, "a", newline="") as f:
        csv.writer(f).writerow(row)

def pick_arm(user_id):
    if "B" not in MODELS:
        return "A"
    bucket = int(hashlib.md5(str(user_id).encode()).hexdigest(), 16) % 100
    return "B" if bucket < state["b_share"] * 100 else "A"   # sticky: один user -> одна группа

@app.post("/predict")
def predict():
    p = request.get_json()
    uid, feats = p["user_id"], p["features"]
    arm = pick_arm(uid)
    m = MODELS[arm]
    proba = float(m["model"].predict_proba(pd.DataFrame([feats]))[0, 1])
    pred = int(proba >= 0.5)
    rid = str(uuid.uuid4())
    log_row([datetime.now(timezone.utc).isoformat(), rid, uid, arm, m["version"],
             feats, proba, pred, ""])
    return jsonify(request_id=rid, arm=arm, model_version=m["version"],
                   prediction=pred, proba=proba)

@app.post("/feedback")
def feedback():
    p = request.get_json()
    with lock:
        df = pd.read_csv(AB_LOG, dtype={"true_label": "object"})
        df.loc[df.request_id == p["request_id"], "true_label"] = str(p["true_label"])
        df.to_csv(AB_LOG, index=False)
    return jsonify(ok=True)

@app.post("/config")
def config():
    s = float(request.get_json()["b_share"])
    if not 0 <= s <= 1:
        return jsonify(error="b_share must be in [0,1]"), 400
    state["b_share"] = s
    return jsonify(b_share=s)

@app.post("/reload")
def reload_models():
    load()
    return jsonify({k: v["version"] for k, v in MODELS.items()})

@app.get("/health")
def health():
    return jsonify(models={k: v["version"] for k, v in MODELS.items()}, **state)

init_log()
load()
if __name__ == "__main__":
    app.run(port=8000)
