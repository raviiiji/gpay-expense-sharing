"""Export consolidated JSON data, charts, and PDF report into public/ for Vercel hosting."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd


def build_web_assets(base_dir: str | Path = ".") -> Path:
    """Populate public/ with consolidated dashboard JSON, charts, and PDF report."""
    root = Path(base_dir)
    out_dir = root / "outputs"
    pub_dir = root / "public"
    pub_data = pub_dir / "data"
    pub_charts = pub_dir / "charts"
    pub_data.mkdir(parents=True, exist_ok=True)
    pub_charts.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "pipeline_metrics.json", encoding="utf-8") as f:
        metrics = json.load(f)
    with open(out_dir / "sample_io_walkthrough.json", encoding="utf-8") as f:
        sample_io = json.load(f)

    group_df = pd.read_csv(out_dir / "group_analytics.csv")
    user_df = pd.read_csv(out_dir / "user_analytics.csv")
    anomalies_df = pd.read_csv(out_dir / "detected_anomalies.csv")
    settlement_df = pd.read_csv(out_dir / "settlement_summary.csv")
    overdue_df = pd.read_csv(out_dir / "overdue_obligations.csv")

    dashboard_payload = {
        "metrics": metrics,
        "groups": group_df.to_dict(orient="records"),
        "users": user_df.to_dict(orient="records"),
        "anomalies": anomalies_df.to_dict(orient="records"),
        "settlements": settlement_df.to_dict(orient="records"),
        "overdue_sample": overdue_df.head(20).to_dict(orient="records"),
        "sample_io": sample_io,
    }

    with open(pub_data / "dashboard_data.json", "w", encoding="utf-8") as f:
        json.dump(dashboard_payload, f, indent=2)

    for chart_file in (out_dir / "charts").glob("*.png"):
        shutil.copy2(chart_file, pub_charts / chart_file.name)

    pdf_src = root / "reports" / "Google_Pay_Expense_Sharing_Report.pdf"
    if pdf_src.exists():
        shutil.copy2(pdf_src, pub_dir / pdf_src.name)

    return pub_dir


if __name__ == "__main__":
    dest = build_web_assets()
    print(f"Web assets exported to: {dest}")
