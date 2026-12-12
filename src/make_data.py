import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

df = load_breast_cancer(as_frame=True).frame
ref, cur = train_test_split(df, test_size=0.4, random_state=1, stratify=df.target)
cur = cur.copy()
feats = [c for c in cur.columns if c != "target"][:8]
rng = np.random.default_rng(0)
for c in feats:  # искусственный drift: сдвиг масштаба + шум
    cur[c] = cur[c] * 1.35 + rng.normal(0, cur[c].std() * 0.1, len(cur))
ref.to_csv("data/reference.csv", index=False)
cur.to_csv("data/current.csv", index=False)
print("ref", ref.shape, "cur", cur.shape)
