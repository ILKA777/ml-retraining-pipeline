import sys, json
import numpy as np, pandas as pd
from config import *

def psi(ref, cur, bins=10):
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / len(cur)
    r, c = np.clip(r, 1e-6, None), np.clip(c, 1e-6, None)
    return float(np.sum((c - r) * np.log(c / r)))

if __name__ == "__main__":
    ref, cur = pd.read_csv(REF), pd.read_csv(CUR)
    feats = [c for c in ref.columns if c != TARGET]
    scores = {f: psi(ref[f].values, cur[f].values) for f in feats}
    mx = max(scores.values())
    print(json.dumps({"max_psi": mx, "threshold": PSI_THRESHOLD,
                      "top": sorted(scores.items(), key=lambda x: -x[1])[:5]}))
    sys.exit(10 if mx > PSI_THRESHOLD else 0)
