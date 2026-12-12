"""Data science analytics, fairness indices, anomaly detection, and ML modeling."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from gpay_split.splitter import FairExpenseSplitter


def jains_fairness_index(values: np.ndarray | list[float]) -> float:
    """Compute Jain's Fairness Index in [1/n, 1.0] (1.0 = perfectly fair)."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return 1.0
    denom = arr.size * float(np.sum(arr**2))
    if denom == 0:
        return 1.0
    return round(float((np.sum(arr) ** 2) / denom), 4)


def gini_coefficient(values: np.ndarray | list[float]) -> float:
    """Compute Gini inequality coefficient in [0, 1] (0 = perfect equality)."""
    arr = np.abs(np.asarray(values, dtype=float))
    if arr.size == 0 or float(np.sum(arr)) == 0.0:
        return 0.0
    arr = np.sort(arr)
    n = arr.size
    index = np.arange(1, n + 1)
    gini = (2.0 * np.sum(index * arr)) / (n * np.sum(arr)) - (n + 1) / n
    return round(float(gini), 4)


def compute_rounding_fairness_benchmark(splitter: FairExpenseSplitter) -> dict[str, Any]:
    """Compare Hamilton fairness-tie-broken rounding vs naive alphabetical rounding."""
    users = sorted(splitter.cumulative_rounding_bias_paise.keys())
    fair_bias_paise = np.array(
        [splitter.cumulative_rounding_bias_paise[u] / 1000.0 for u in users], dtype=float
    )
    naive_bias_paise = np.array(
        [splitter.naive_rounding_bias_paise[u] / 1000.0 for u in users], dtype=float
    )

    return {
        "users": users,
        "fair_bias_paise": {u: round(float(v), 3) for u, v in zip(users, fair_bias_paise)},
        "naive_bias_paise": {u: round(float(v), 3) for u, v in zip(users, naive_bias_paise)},
        "fair_max_abs_bias_paise": round(float(np.max(np.abs(fair_bias_paise))), 3) if users else 0.0,
        "naive_max_abs_bias_paise": round(float(np.max(np.abs(naive_bias_paise))), 3) if users else 0.0,
        "fair_std_paise": round(float(np.std(fair_bias_paise)), 3) if users else 0.0,
        "naive_std_paise": round(float(np.std(naive_bias_paise)), 3) if users else 0.0,
        "fair_gini": gini_coefficient(fair_bias_paise),
        "naive_gini": gini_coefficient(naive_bias_paise),
    }


def compute_group_analytics(
    cleaned_df: pd.DataFrame,
    ledger_df: pd.DataFrame,
    settlement_summary: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    """Aggregate spending, split-mode usage, refund volume, and debt reduction per group."""
    expenses = cleaned_df[cleaned_df["tx_type"] == "expense"]
    refunds = cleaned_df[cleaned_df["tx_type"] == "refund"]

    rows: list[dict[str, Any]] = []
    for grp, exp_grp in expenses.groupby("group_id"):
        ref_grp = refunds[refunds["group_id"] == grp]
        gross_spend = float(exp_grp["amount_inr"].sum())
        refund_total = float(ref_grp["amount_inr"].sum())
        net_spend = round(gross_spend - refund_total, 2)

        missed_amt = float(exp_grp.loc[exp_grp["settlement_status"] == "missed", "amount_inr"].sum())
        top_category = str(exp_grp.groupby("category")["amount_inr"].sum().idxmax())
        simp = settlement_summary.get(str(grp), {})

        rows.append(
            {
                "group_id": grp,
                "expense_count": int(len(exp_grp)),
                "refund_count": int(len(ref_grp)),
                "gross_spend_inr": round(gross_spend, 2),
                "refund_total_inr": round(refund_total, 2),
                "net_spend_inr": net_spend,
                "avg_expense_inr": round(float(exp_grp["amount_inr"].mean()), 2),
                "median_expense_inr": round(float(exp_grp["amount_inr"].median()), 2),
                "top_category": top_category,
                "missed_tx_volume_inr": round(missed_amt, 2),
                "raw_transfers": int(simp.get("raw_transfer_count", 0)),
                "simplified_transfers": int(simp.get("simplified_transfer_count", 0)),
                "transfer_reduction_pct": float(simp.get("transfer_reduction_pct", 0.0)),
            }
        )

    return pd.DataFrame(rows).sort_values("net_spend_inr", ascending=False).reset_index(drop=True)


def compute_user_analytics(
    ledger_df: pd.DataFrame,
    reliability_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute per-user total paid, total consumed, net balance, and fairness metrics."""
    user_agg = (
        ledger_df.groupby("user", as_index=False)
        .agg(
            transactions_participated=("tx_id", "nunique"),
            total_paid_inr=("paid_inr", "sum"),
            total_consumed_inr=("owed_inr", "sum"),
            net_balance_inr=("net_delta_inr", "sum"),
            unsettled_exposure_inr=("outstanding_delta_inr", "sum"),
            avg_share_inr=("owed_inr", "mean"),
        )
    )
    for col in ["total_paid_inr", "total_consumed_inr", "net_balance_inr", "unsettled_exposure_inr", "avg_share_inr"]:
        user_agg[col] = user_agg[col].round(2)

    user_agg["paid_to_consumed_ratio"] = np.where(
        user_agg["total_consumed_inr"] > 0,
        (user_agg["total_paid_inr"] / user_agg["total_consumed_inr"]).round(3),
        1.0,
    )

    merged = user_agg.merge(reliability_df, on="user", how="left")
    return merged.sort_values("net_balance_inr", ascending=False).reset_index(drop=True)


def detect_spending_anomalies(
    cleaned_df: pd.DataFrame,
    contamination: float = 0.03,
) -> pd.DataFrame:
    """Flag unusual spending events using Isolation Forest + group Z-score features."""
    exp = cleaned_df[cleaned_df["tx_type"] == "expense"].copy()
    exp["participant_count"] = exp["participants"].apply(
        lambda s: len([p for p in str(s).split("|") if p.strip()])
    )
    exp["log_amount"] = np.log1p(exp["amount_inr"].astype(float))

    features = exp[["amount_inr", "log_amount", "group_zscore", "participant_count"]].to_numpy()
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(features)

    iso = IsolationForest(contamination=contamination, random_state=42)
    preds = iso.fit_predict(x_scaled)
    scores = iso.decision_function(x_scaled)

    exp["iso_anomaly_flag"] = preds == -1
    exp["anomaly_score"] = np.round(-scores, 4)  # Higher = more anomalous
    exp["combined_anomaly"] = exp["iso_anomaly_flag"] | exp["is_iqr_outlier"]

    anomalies = (
        exp[exp["combined_anomaly"]]
        .sort_values("anomaly_score", ascending=False)
        [
            [
                "tx_id",
                "timestamp",
                "group_id",
                "category",
                "description",
                "payer",
                "amount_inr",
                "group_zscore",
                "anomaly_score",
                "is_iqr_outlier",
                "iso_anomaly_flag",
            ]
        ]
        .reset_index(drop=True)
    )
    return anomalies


def cluster_user_personas(user_df: pd.DataFrame, n_clusters: int = 3) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Cluster users into behavioral personas using K-Means and PCA projection."""
    feature_cols = [
        "paid_to_consumed_ratio",
        "avg_share_inr",
        "on_time_rate",
        "missed_rate",
        "avg_delay_days",
    ]
    df = user_df.copy()
    x = df[feature_cols].fillna(0.0).to_numpy()
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x)

    k = min(n_clusters, len(df))
    kmeans = KMeans(n_clusters=k, n_init=20, random_state=42)
    df["cluster_id"] = kmeans.fit_predict(x_scaled)

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(x_scaled)
    df["pca_1"] = np.round(coords[:, 0], 3)
    df["pca_2"] = np.round(coords[:, 1], 3)

    # Assign human-readable persona names deterministically from cluster centroids
    cluster_stats = df.groupby("cluster_id")[["paid_to_consumed_ratio", "reliability_score"]].mean()
    persona_map: dict[int, str] = {}
    remaining_ids = set(cluster_stats.index)

    # Lowest reliability -> High-Risk Late Settler
    risk_cid = int(cluster_stats["reliability_score"].idxmin())
    persona_map[risk_cid] = "Late / High-Risk Settler"
    remaining_ids.discard(risk_cid)

    # Highest paid_to_consumed_ratio among remaining -> Anchor Payer
    if remaining_ids:
        rem_df = cluster_stats.loc[list(remaining_ids)]
        anchor_cid = int(rem_df["paid_to_consumed_ratio"].idxmax())
        persona_map[anchor_cid] = "Anchor Payer"
        remaining_ids.discard(anchor_cid)

    for cid in remaining_ids:
        persona_map[int(cid)] = "Balanced Settler"

    df["persona"] = df["cluster_id"].map(persona_map)
    meta = {
        "pca_explained_variance_ratio": [round(float(v), 4) for v in pca.explained_variance_ratio_],
        "cluster_summary": df.groupby("persona")[
            ["paid_to_consumed_ratio", "reliability_score", "avg_delay_days", "net_balance_inr"]
        ]
        .mean()
        .round(2)
        .to_dict(orient="index"),
    }
    return df, meta


def train_missed_payment_risk_model(
    cleaned_df: pd.DataFrame,
    ledger_df: pd.DataFrame,
    reliability_df: pd.DataFrame,
) -> dict[str, Any]:
    """Train a cross-validated Logistic Regression model to predict missed/partial payment risk."""
    # Evaluate on closed expense transactions (exclude pending)
    exp = cleaned_df[
        (cleaned_df["tx_type"] == "expense")
        & (cleaned_df["settlement_status"].isin(["settled", "partial", "missed"]))
    ].copy()

    if len(exp) < 20 or exp["settlement_status"].nunique() < 2:
        return {"roc_auc_cv": None, "accuracy_cv": None, "feature_importance": {}}

    # Compute worst debtor missed rate from ledger per tx (leave-one-out / historical proxy via user reliability)
    rel_missed_map = dict(zip(reliability_df["user"], reliability_df["missed_rate"]))

    tx_debtor_risk = (
        ledger_df[(ledger_df["tx_type"] == "expense") & (ledger_df["net_delta_inr"] < 0)]
        .assign(user_missed=lambda d: d["user"].map(rel_missed_map).fillna(0.0))
        .groupby("tx_id")["user_missed"]
        .max()
    )

    exp["max_debtor_missed_rate"] = exp["tx_id"].map(tx_debtor_risk).fillna(0.0)
    exp["log_amount"] = np.log1p(exp["amount_inr"].astype(float))
    exp["participant_count"] = exp["participants"].apply(
        lambda s: len([p for p in str(s).split("|") if p.strip()])
    )
    exp["is_custom_split"] = (exp["split_mode"] != "equal").astype(int)
    exp["is_late_or_missed"] = exp["settlement_status"].isin(["missed", "partial"]).astype(int)

    feature_cols = [
        "log_amount",
        "participant_count",
        "is_custom_split",
        "max_debtor_missed_rate",
    ]
    x = exp[feature_cols].to_numpy()
    y = exp["is_late_or_missed"].to_numpy()

    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(class_weight="balanced", random_state=42)),
        ]
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    auc_scores = cross_val_score(pipe, x, y, cv=cv, scoring="roc_auc")
    acc_scores = cross_val_score(pipe, x, y, cv=cv, scoring="accuracy")

    pipe.fit(x, y)
    coefs = pipe.named_steps["clf"].coef_[0]
    feat_imp = {col: round(float(coef), 4) for col, coef in zip(feature_cols, coefs)}

    return {
        "n_samples": int(len(exp)),
        "positive_rate": round(float(y.mean()), 4),
        "roc_auc_cv_mean": round(float(auc_scores.mean()), 4),
        "roc_auc_cv_std": round(float(auc_scores.std()), 4),
        "accuracy_cv_mean": round(float(acc_scores.mean()), 4),
        "feature_coefficients": feat_imp,
    }
