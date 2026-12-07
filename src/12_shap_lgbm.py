import json
import re

import numpy as np
import pandas as pd
import lightgbm as lgb
import shap

from graph_data import build_graph

N_CASES, TOP_K = 40, 10

g = build_graph(["train", "val"])
tx = g["transaction"]
names = list(g.feature_names) + list(g.cat_names)
X = np.hstack([tx.x.numpy(), tx.cat.numpy().astype("float32")])
y = tx.y.numpy()
tr, va = tx.train_mask.numpy(), tx.val_mask.numpy()
tx_id = tx.tx_id.numpy()
print("features:", X.shape[1])

# ---- Train LightGBM (328 trees = the best point found earlier) ----
pos_weight = (y[tr] == 0).sum() / (y[tr] == 1).sum()
model = lgb.LGBMClassifier(
    n_estimators=328, learning_rate=0.05, num_leaves=127, subsample=0.8, subsample_freq=1,
    colsample_bytree=0.5, scale_pos_weight=pos_weight, n_jobs=-1, random_state=42, verbose=-1)
model.fit(X[tr], y[tr])
raw = model.predict(X, raw_score=True)            # one score per payment (log-odds)

# ---- Pick the cases: top 1% of validation scores, real frauds only ----
val_idx = np.where(va)[0]
cut = np.quantile(raw[val_idx], 0.99)
flagged = val_idx[raw[val_idx] >= cut]
hits = flagged[y[flagged] == 1]
print(f"flagged (top 1%): {len(flagged)} | real frauds among them: {len(hits)} "
      f"| precision {len(hits) / len(flagged):.1%}")
rng = np.random.default_rng(42)
pick = rng.choice(hits, size=min(N_CASES, len(hits)), replace=False)
pick = pick[np.argsort(-raw[pick])]

# ---- SHAP ----
explainer = shap.TreeExplainer(model)
sv = explainer.shap_values(X[pick])
if isinstance(sv, list):
    sv = sv[1]
base = float(np.ravel(explainer.expected_value)[-1])
gap = np.abs(sv.sum(axis=1) + base - raw[pick]).max()
print("SHAP adds up to the score (largest gap):", round(float(gap), 4))


def group_of(name):
    b = name.replace("_missing", "")
    if b.endswith(("_prev_count", "_prev_fraud", "_fraud_rate")): return "Fraud history of card / cardholder"
    if re.fullmatch(r"V\d+", b): return "V columns (anonymous)"
    if re.fullmatch(r"C\d+", b): return "C columns (counts)"
    if re.fullmatch(r"D\d+", b): return "D columns (time gaps)"
    if b.startswith("id_"): return "Identity columns"
    if b == "TransactionAmt": return "Amount"
    if b.endswith("_count"): return "How often the card/address was seen"
    if b.startswith(("card", "addr", "dist")): return "Card and address columns"
    return "Other"


groups = {}
for j, n in enumerate(names):
    groups.setdefault(group_of(n), []).append(j)

med = np.median(X[tr], axis=0)                    # a "typical" value for every column
col = {n: j for j, n in enumerate(names)}
results, fid_rows = [], []
for i, p in enumerate(pick):
    x, s, orig = X[p], sv[i], float(raw[p])

    # leave-one-out: set one feature at a time to its typical value
    M = np.tile(x, (len(names), 1))
    M[np.arange(len(names)), np.arange(len(names))] = med
    loo = orig - model.predict(M, raw_score=True)

    # faithfulness: keep only / remove the top features
    rank = {"shap": np.argsort(-np.abs(s))[:TOP_K],
            "leave_one_out": np.argsort(-np.abs(loo))[:TOP_K],
            "random": rng.permutation(len(names))[:TOP_K]}
    fid = {"original": orig}
    for m, idx in rank.items():
        keep = med.copy(); keep[idx] = x[idx]
        drop = x.copy(); drop[idx] = med[idx]
        fid[f"keep_{m}"] = float(model.predict(keep.reshape(1, -1), raw_score=True)[0])
        fid[f"remove_{m}"] = float(model.predict(drop.reshape(1, -1), raw_score=True)[0])
    fid_rows.append(fid)

    def history(prefix):
        return {"earlier_payments": int(round(np.expm1(x[col[prefix + "_prev_count"]]))),
                "earlier_known_frauds": int(round(np.expm1(x[col[prefix + "_prev_fraud"]])))}

    results.append({
        "TransactionID": int(tx_id[p]),
        "score": round(orig, 3),
        "probability": round(float(1 / (1 + np.exp(-orig))), 4),
        "cardholder_history": history("holder"),
        "card_history": history("card"),
        "feature_group_effect": {k: round(float(s[idx].sum()), 3) for k, idx in sorted(
            groups.items(), key=lambda kv: -abs(s[kv[1]].sum()))},
        "top_features_shap": [{"feature": names[j], "value": round(float(x[j]), 3),
                               "shap": round(float(s[j]), 4)} for j in rank["shap"]],
        "top_features_leave_one_out": [{"feature": names[j], "value": round(float(x[j]), 3),
                                        "effect": round(float(loo[j]), 4)} for j in rank["leave_one_out"]],
    })

with open("results/explanations_lgbm.json", "w") as f:
    json.dump(results, f, indent=2)

fid = pd.DataFrame(fid_rows)
table = pd.DataFrame([{
    "method": m,
    f"score kept with only top {TOP_K} features (%)": round(100 * fid[f"keep_{m}"].sum() / fid["original"].sum(), 1),
    f"score drop when top {TOP_K} removed (%)": round(100 * (1 - fid[f"remove_{m}"].sum() / fid["original"].sum()), 1),
} for m in ["shap", "leave_one_out", "random"]])
table.to_csv("results/explanation_fidelity_lgbm.csv", index=False)
print("\n", table.to_string(index=False))
share = np.mean([r["feature_group_effect"].get("Fraud history of card / cardholder", 0) / r["score"] for r in results])
print("\nfraud-history features account for about", round(100 * float(share), 1), "% of the score on average")
