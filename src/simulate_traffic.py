import requests, pandas as pd
from config import *

df = pd.read_csv(CUR_LIVE).sample(frac=1, random_state=0).reset_index(drop=True)
for i, row in df.iterrows():
    feats = row.drop(TARGET).to_dict()
    r = requests.post("http://localhost:8000/predict",
                      json={"user_id": i, "features": feats}).json()
    requests.post("http://localhost:8000/feedback",
                  json={"request_id": r["request_id"], "true_label": int(row[TARGET])})
print("sent", len(df))
