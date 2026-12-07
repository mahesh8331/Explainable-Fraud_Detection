import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from graph_data import build_graph

g = build_graph(["train", "val"])
tx = g["transaction"]
X = np.hstack([tx.x.numpy(), tx.cat.numpy().astype("float32")])   # numbers + category IDs
y = tx.y.numpy()
tr, va = tx.train_mask.numpy(), tx.val_mask.numpy()
print("features:", X.shape[1], "| train rows:", tr.sum(), "| val rows:", va.sum())

pos_weight = (y[tr] == 0).sum() / (y[tr] == 1).sum()
model = lgb.LGBMClassifier(
    n_estimators=5000, learning_rate=0.05, num_leaves=127, subsample=0.8, subsample_freq=1,
    colsample_bytree=0.5, scale_pos_weight=pos_weight, n_jobs=-1, random_state=42, verbose=-1,
    metric="average_precision")
model.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], eval_metric="average_precision",
          callbacks=[lgb.early_stopping(100), lgb.log_evaluation(200)])
scores = model.predict_proba(X[va])[:, 1]


def recall_at_precision(y_true, scores, min_precision):
    precision, recall, _ = precision_recall_curve(y_true, scores)
    ok = precision[:-1] >= min_precision
    return recall[:-1][ok].max() if ok.any() else 0.0


result = pd.DataFrame([{
    "model": "LightGBM + fraud history",
    "PR-AUC": average_precision_score(y[va], scores),
    "ROC-AUC": roc_auc_score(y[va], scores),
    "recall@prec50": recall_at_precision(y[va], scores, 0.50),
    "recall@prec80": recall_at_precision(y[va], scores, 0.80),
}]).round(4)
result.to_csv("results/lightgbm_history_results.csv", index=False)
print("\n", result.to_string(index=False))
