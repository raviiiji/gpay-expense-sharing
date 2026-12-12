"""Integration tests for fairness metrics, anomaly detection, clustering, and risk model."""

from __future__ import annotations

from gpay_split.analytics import (
    cluster_user_personas,
    compute_rounding_fairness_benchmark,
    compute_user_analytics,
    detect_spending_anomalies,
    gini_coefficient,
    jains_fairness_index,
)
from gpay_split.data_generator import generate_raw_dataset
from gpay_split.preprocessing import preprocess_transactions
from gpay_split.splitter import FairExpenseSplitter, compute_user_reliability_scores


def test_fairness_indices_bounds() -> None:
    assert jains_fairness_index([100.0, 100.0, 100.0]) == 1.0
    assert 0.0 <= gini_coefficient([10.0, 10.0, 10.0]) < 0.01
    assert gini_coefficient([0.0, 0.0, 100.0]) > 0.5


def test_end_to_end_analytics_pipeline(tmp_path) -> None:
    raw_df = generate_raw_dataset(output_path=tmp_path / "raw.csv", n_base_expenses=100, seed=42)
    cleaned_df, _ = preprocess_transactions(raw_df, output_path=tmp_path / "clean.csv")

    splitter = FairExpenseSplitter()
    _, ledger_df = splitter.process_ledger(cleaned_df)
    rel_df = compute_user_reliability_scores(ledger_df)
    user_df = compute_user_analytics(ledger_df, rel_df)
    clustered_df, meta = cluster_user_personas(user_df, n_clusters=3)
    anomalies_df = detect_spending_anomalies(cleaned_df)
    bench = compute_rounding_fairness_benchmark(splitter)

    assert len(clustered_df) == 10
    assert "persona" in clustered_df.columns
    assert len(meta["pca_explained_variance_ratio"]) == 2
    assert len(anomalies_df) >= 3
    assert bench["fair_std_paise"] < bench["naive_std_paise"]
