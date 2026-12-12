"""End-to-end runner for the Google Pay-inspired Expense Sharing & Data Science System."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

# Allow running directly as `python main.py` without editable install
SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from gpay_split.analytics import (
    cluster_user_personas,
    compute_group_analytics,
    compute_rounding_fairness_benchmark,
    compute_user_analytics,
    detect_spending_anomalies,
    jains_fairness_index,
    train_missed_payment_risk_model,
)
from gpay_split.data_generator import generate_raw_dataset
from gpay_split.preprocessing import preprocess_transactions
from gpay_split.report_generator import build_pdf_report
from gpay_split.settlement import (
    compute_group_settlement_comparison,
    compute_unsettled_overdue_obligations,
    simplify_net_balances,
)
from gpay_split.splitter import FairExpenseSplitter, compute_user_reliability_scores
from gpay_split.visualizer import generate_all_charts


def run_sample_io_walkthrough() -> dict[str, Any]:
    """Execute focused sample inputs & outputs covering every splitting mode and edge case."""
    demo_splitter = FairExpenseSplitter()
    samples: dict[str, Any] = {}

    # 1. Equal split with penny/paisa remainder (₹1,000.00 / 3 repeated 3 times)
    equal_runs = []
    for i in range(1, 4):
        res = demo_splitter.split_transaction(
            tx_id=f"SAMPLE-EQ-{i}",
            group_id="Demo_Lunch",
            total_amount_inr=1000.00,
            paid_by={"Aarav": 1000.00},
            participants=["Aarav", "Bhavna", "Chirag"],
            split_mode="equal",
        )
        equal_runs.append(
            {
                "tx_id": res.tx_id,
                "owed_inr": res.owed_share_inr,
                "net_delta_inr": res.net_delta_inr,
                "rounding_adj_paise": res.rounding_adjustment_paise,
            }
        )
    samples["1_equal_split_rotating_rounding_fairness"] = {
        "input": "3 consecutive ₹1,000.00 lunches paid by Aarav among [Aarav, Bhavna, Chirag]",
        "output": equal_runs,
        "cumulative_rounding_bias_millipaise": dict(demo_splitter.cumulative_rounding_bias_paise),
    }

    # 2. Weighted split (Monthly Rent ₹46,000 weighted by room size)
    rent_res = demo_splitter.split_transaction(
        tx_id="SAMPLE-RENT-01",
        group_id="Roommates_Apt4B",
        total_amount_inr=46000.00,
        paid_by={"Aarav": 46000.00},
        participants=["Aarav", "Bhavna", "Chirag", "Diya"],
        split_mode="weighted",
        split_params={"Aarav": 1.3, "Bhavna": 1.3, "Chirag": 1.0, "Diya": 1.0},
    )
    samples["2_weighted_split"] = {
        "input": "₹46,000.00 rent paid by Aarav with room weights {Aarav:1.3, Bhavna:1.3, Chirag:1.0, Diya:1.0}",
        "owed_inr": rent_res.owed_share_inr,
        "net_delta_inr": rent_res.net_delta_inr,
    }

    # 3. Uneven multi-payer contribution + percentage split
    multi_res = demo_splitter.split_transaction(
        tx_id="SAMPLE-MULTI-01",
        group_id="Goa_Trip_2026",
        total_amount_inr=12000.00,
        paid_by={"Aarav": 8500.00, "Bhavna": 3500.00},
        participants=["Aarav", "Bhavna", "Farah", "Gaurav"],
        split_mode="percentage",
        split_params={"Aarav": 25.0, "Bhavna": 25.0, "Farah": 30.0, "Gaurav": 20.0},
    )
    samples["3_multi_payer_and_percentage_split"] = {
        "input": "₹12,000.00 villa paid unevenly (Aarav ₹8,500, Bhavna ₹3,500), split [25%, 25%, 30%, 20%]",
        "paid_by_inr": multi_res.paid_by_inr,
        "owed_inr": multi_res.owed_share_inr,
        "net_delta_inr": multi_res.net_delta_inr,
    }

    # 4. Partial refund reversal preserving weighted/percentage ratios
    refund_res = demo_splitter.split_transaction(
        tx_id="SAMPLE-REFUND-01",
        group_id="Goa_Trip_2026",
        total_amount_inr=4000.00,
        paid_by={"Aarav": 4000.00},
        participants=["Aarav", "Bhavna", "Farah", "Gaurav"],
        split_mode="percentage",
        split_params={"Aarav": 25.0, "Bhavna": 25.0, "Farah": 30.0, "Gaurav": 20.0},
        tx_type="refund",
    )
    combined_net = {
        u: round(multi_res.net_delta_inr[u] + refund_res.net_delta_inr[u], 2)
        for u in multi_res.net_delta_inr
    }
    samples["4_proportional_partial_refund"] = {
        "input": "₹4,000.00 merchant partial refund credited to Aarav for SAMPLE-MULTI-01 (25/25/30/20)",
        "refund_net_delta_inr": refund_res.net_delta_inr,
        "combined_net_after_refund_inr": combined_net,
    }

    # 5. Debt simplification across circular group balances
    circular_balances_paise = {
        "Aarav": 450000,   # +₹4,500
        "Bhavna": 150000,  # +₹1,500
        "Chirag": -200000, # -₹2,000
        "Diya": -150000,   # -₹1,500 (exact match with Bhavna!)
        "Eshan": -250000,  # -₹2,500
    }
    simplified = simplify_net_balances(circular_balances_paise, group_id="Demo_Group")
    samples["5_debt_simplification"] = {
        "input_net_balances_inr": {u: v / 100.0 for u, v in circular_balances_paise.items()},
        "simplified_transfers": [t.to_dict() for t in simplified],
    }

    return samples


def run_full_pipeline(base_dir: str | Path = ".") -> dict[str, Any]:
    """Execute full data generation, preprocessing, splitting, optimization, ML & charting."""
    root = Path(base_dir)
    data_dir = root / "data"
    out_dir = root / "outputs"
    charts_dir = out_dir / "charts"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[1/6] Generating synthetic Google Pay raw expense dataset...")
    raw_df = generate_raw_dataset(output_path=data_dir / "raw_transactions.csv", seed=42)

    print("[2/6] Running preprocessing & validation pipeline...")
    cleaned_df, prep_report = preprocess_transactions(
        raw_df, output_path=data_dir / "cleaned_transactions.csv"
    )

    print("[3/6] Running fair expense splitting engine (Hamilton + refunds + missed payments)...")
    splitter = FairExpenseSplitter()
    split_results, ledger_df = splitter.process_ledger(cleaned_df)
    reliability_df = compute_user_reliability_scores(ledger_df)

    print("[4/6] Running graph-based debt simplification...")
    settlement_summary, simplified_transfers = compute_group_settlement_comparison(
        split_results, reliability_df=reliability_df
    )
    overdue_df = compute_unsettled_overdue_obligations(cleaned_df, split_results)

    print("[5/6] Computing data science analytics, fairness indices & ML insights...")
    group_df = compute_group_analytics(cleaned_df, ledger_df, settlement_summary)
    user_df = compute_user_analytics(ledger_df, reliability_df)
    user_df, cluster_meta = cluster_user_personas(user_df, n_clusters=3)
    anomalies_df = detect_spending_anomalies(cleaned_df)
    risk_model_metrics = train_missed_payment_risk_model(cleaned_df, ledger_df, reliability_df)
    rounding_benchmark = compute_rounding_fairness_benchmark(splitter)

    # Jain's Fairness Index on paid/consumed parity ratios
    parity_jains_index = jains_fairness_index(user_df["paid_to_consumed_ratio"].to_numpy())

    # Persist outputs
    group_df.to_csv(out_dir / "group_analytics.csv", index=False)
    user_df.to_csv(out_dir / "user_analytics.csv", index=False)
    anomalies_df.to_csv(out_dir / "detected_anomalies.csv", index=False)
    overdue_df.to_csv(out_dir / "overdue_obligations.csv", index=False)
    import pandas as pd
    pd.DataFrame([t.to_dict() for t in simplified_transfers]).to_csv(
        out_dir / "settlement_summary.csv", index=False
    )

    sample_io = run_sample_io_walkthrough()
    with open(out_dir / "sample_io_walkthrough.json", "w", encoding="utf-8") as f:
        json.dump(sample_io, f, indent=2)

    print("[6/6] Rendering 6 high-resolution analytical charts...")
    chart_paths = generate_all_charts(
        cleaned_df=cleaned_df,
        ledger_df=ledger_df,
        user_df=user_df,
        group_df=group_df,
        anomalies_df=anomalies_df,
        settlement_summary=settlement_summary,
        rounding_benchmark=rounding_benchmark,
        charts_dir=charts_dir,
    )

    summary_payload = {
        "preprocessing": prep_report.to_dict(),
        "parity_jains_index": parity_jains_index,
        "rounding_benchmark": rounding_benchmark,
        "cluster_meta": cluster_meta,
        "risk_model_metrics": risk_model_metrics,
        "total_raw_transfers": int(group_df["raw_transfers"].sum()),
        "total_simplified_transfers": int(group_df["simplified_transfers"].sum()),
        "total_anomalies_flagged": int(len(anomalies_df)),
        "total_overdue_exposure_inr": round(float(overdue_df["unpaid_inr"].sum()), 2) if not overdue_df.empty else 0.0,
        "chart_paths": [str(p) for p in chart_paths],
    }
    with open(out_dir / "pipeline_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    pdf_path = build_pdf_report(outputs_dir=out_dir, report_path=root / "reports" / "Google_Pay_Expense_Sharing_Report.pdf")

    print("\n=== PIPELINE COMPLETE ===")
    print(f"Raw -> Cleaned Rows : {prep_report.raw_row_count} -> {prep_report.cleaned_row_count}")
    print(f"Duplicates Removed  : {prep_report.duplicates_removed}")
    print(f"Transfers Reduced   : {summary_payload['total_raw_transfers']} -> {summary_payload['total_simplified_transfers']}")
    print(f"Rounding Gini (Fair vs Naive): {rounding_benchmark['fair_gini']} vs {rounding_benchmark['naive_gini']}")
    print(f"Risk Classifier CV ROC-AUC   : {risk_model_metrics.get('roc_auc_cv_mean')}")
    print(f"Charts saved to     : {charts_dir}")
    print(f"PDF Report saved to : {pdf_path}")

    return {
        "raw_df": raw_df,
        "cleaned_df": cleaned_df,
        "ledger_df": ledger_df,
        "group_df": group_df,
        "user_df": user_df,
        "anomalies_df": anomalies_df,
        "overdue_df": overdue_df,
        "settlement_summary": settlement_summary,
        "simplified_transfers": simplified_transfers,
        "sample_io": sample_io,
        "metrics": summary_payload,
    }


if __name__ == "__main__":
    run_full_pipeline()
