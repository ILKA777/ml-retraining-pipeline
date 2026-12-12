import pandas as pd, numpy as np
from scipy import stats
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix)
from config import *

COST_FN, COST_FP = 100, 10   # условная цена ошибок (бизнес-метрика)
df = pd.read_csv(AB_LOG, dtype={"true_label": "object"})
df = df[df.true_label.notna() & (df.true_label != "")]
df["true_label"] = df.true_label.astype(float).astype(int)
df["ok"] = (df.prediction == df.true_label).astype(int)
df["cost"] = np.where((df.prediction == 0) & (df.true_label == 1), COST_FN,
             np.where((df.prediction == 1) & (df.true_label == 0), COST_FP, 0))

rows = []
for arm, g in df.groupby("arm"):
    y, p, pr = g.true_label, g.prediction, g.proba
    rows.append(dict(arm=arm, version=g.model_version.iloc[0], n=len(g),
        accuracy=accuracy_score(y, p), precision=precision_score(y, p, zero_division=0),
        recall=recall_score(y, p), f1=f1_score(y, p), roc_auc=roc_auc_score(y, pr),
        avg_cost=g.cost.mean(), confusion=confusion_matrix(y, p).tolist()))
rep = pd.DataFrame(rows)
print(rep.to_string())

a, b = df[df.arm == "A"], df[df.arm == "B"]
chi_p = stats.chi2_contingency(pd.crosstab(df.arm, df.ok))[1]
t_acc_p = stats.ttest_ind(a.ok, b.ok, equal_var=False)[1]
t_cost_p = stats.ttest_ind(a.cost, b.cost, equal_var=False)[1]
ra, rb = rep.set_index("arm").loc["A"], rep.set_index("arm").loc["B"]
better = (rb.accuracy > ra.accuracy) and (rb.recall >= ra.recall - 0.01) and (rb.avg_cost <= ra.avg_cost)
significant = min(chi_p, t_acc_p, t_cost_p) < 0.05
verdict = bool(better and significant)
print(f"chi2 p={chi_p:.4f} | t-test accuracy p={t_acc_p:.4f} | t-test cost p={t_cost_p:.4f}")
print(f"better={better} significant={significant} PROMOTE={verdict}")
rep.to_csv("logs/ab_report.csv", index=False)
open("logs/promote.flag", "w").write("1" if verdict else "0")
