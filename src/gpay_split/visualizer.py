"""Matplotlib, Seaborn, and NetworkX visualizations for Google Pay expense analytics."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns

# Clean Google-inspired palette
GOOGLE_BLUE = "#1A73E8"
GOOGLE_GREEN = "#34A853"
GOOGLE_YELLOW = "#FBBC04"
GOOGLE_RED = "#EA4335"
GOOGLE_PURPLE = "#9334E6"
GOOGLE_TEAL = "#12B5CB"
SLATE_DARK = "#202124"
SLATE_MID = "#5F6368"


def _apply_clean_style() -> None:
    """Configure consistent publication-grade matplotlib/seaborn styling."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.edgecolor": "#DADCE0",
            "axes.linewidth": 0.8,
            "grid.color": "#E8EAED",
            "grid.linestyle": "--",
            "grid.alpha": 0.7,
            "axes.titleweight": "bold",
            "axes.labelcolor": SLATE_DARK,
            "text.color": SLATE_DARK,
        }
    )


def _inr_formatter(x: float, _pos: int) -> str:
    """Format axis ticks nicely in INR (₹k for thousands)."""
    if abs(x) >= 1000:
        return f"₹{x/1000:.0f}k"
    return f"₹{x:.0f}"


def generate_all_charts(
    cleaned_df: pd.DataFrame,
    ledger_df: pd.DataFrame,
    user_df: pd.DataFrame,
    group_df: pd.DataFrame,
    anomalies_df: pd.DataFrame,
    settlement_summary: dict[str, dict[str, Any]],
    rounding_benchmark: dict[str, Any],
    charts_dir: str | Path = "outputs/charts",
) -> list[Path]:
    """Generate all 6 analytics and fairness charts and return their file paths."""
    _apply_clean_style()
    out_dir = Path(charts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []

    paths.append(_plot_spending_by_category_and_group(cleaned_df, group_df, out_dir))
    paths.append(_plot_user_cashflow_and_balances(user_df, out_dir))
    paths.append(_plot_monthly_trends_and_anomalies(cleaned_df, anomalies_df, out_dir))
    paths.append(_plot_debt_simplification_network(settlement_summary, out_dir))
    paths.append(_plot_fairness_and_reliability(user_df, rounding_benchmark, out_dir))
    paths.append(_plot_user_clustering_pca(user_df, out_dir))

    plt.close("all")
    return paths


def _plot_spending_by_category_and_group(
    cleaned_df: pd.DataFrame,
    group_df: pd.DataFrame,
    out_dir: Path,
) -> Path:
    """Chart 1: Group net spending and category composition."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))
    exp = cleaned_df[cleaned_df["tx_type"] == "expense"]

    # Left: Stacked bar of spending by group & category
    pivot = (
        exp.pivot_table(
            index="group_id", columns="category", values="amount_inr", aggfunc="sum", fill_value=0.0
        )
        .loc[group_df["group_id"]]
    )
    palette = [GOOGLE_BLUE, GOOGLE_GREEN, GOOGLE_YELLOW, GOOGLE_RED, GOOGLE_PURPLE, GOOGLE_TEAL]
    pivot.plot(kind="bar", stacked=True, ax=axes[0], color=palette[: len(pivot.columns)], width=0.62)
    axes[0].set_title("Gross Expense Volume by Group & Category", pad=12, fontsize=12)
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Total Spend (INR)")
    axes[0].yaxis.set_major_formatter(mticker.FuncFormatter(_inr_formatter))
    axes[0].tick_params(axis="x", rotation=20)
    axes[0].legend(title="Category", frameon=True, fontsize=8.5, loc="upper right")

    # Right: Split mode distribution + category totals horizontal bar
    cat_totals = exp.groupby("category")["amount_inr"].sum().sort_values(ascending=True)
    bars = axes[1].barh(cat_totals.index, cat_totals.values, color=GOOGLE_BLUE, alpha=0.88, height=0.58)
    axes[1].set_title("Total Expense Share by Category", pad=12, fontsize=12)
    axes[1].set_xlabel("Total Spend (INR)")
    axes[1].xaxis.set_major_formatter(mticker.FuncFormatter(_inr_formatter))
    total_all = float(cat_totals.sum())
    for bar, val in zip(bars, cat_totals.values):
        pct = (val / total_all * 100.0) if total_all > 0 else 0.0
        axes[1].text(
            val + total_all * 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"₹{val:,.0f} ({pct:.1f}%)",
            va="center",
            fontsize=8.5,
            color=SLATE_DARK,
        )
    axes[1].set_xlim(0, float(cat_totals.max()) * 1.28)

    fig.suptitle("Google Pay Expense Analytics: Group & Category Breakdown", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = out_dir / "01_spending_by_category_and_group.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def _plot_user_cashflow_and_balances(user_df: pd.DataFrame, out_dir: Path) -> Path:
    """Chart 2: Upfront paid vs consumed share and net creditor/debtor balance per user."""
    df = user_df.sort_values("net_balance_inr", ascending=False).copy()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))

    x = np.arange(len(df))
    w = 0.38
    axes[0].bar(x - w / 2, df["total_paid_inr"], width=w, label="Paid Upfront (₹)", color=GOOGLE_BLUE)
    axes[0].bar(x + w / 2, df["total_consumed_inr"], width=w, label="Consumed Share (₹)", color=GOOGLE_YELLOW)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(df["user"], rotation=30, ha="right")
    axes[0].set_title("Upfront Payments vs. Fair Consumed Share", pad=12, fontsize=12)
    axes[0].set_ylabel("Amount (INR)")
    axes[0].yaxis.set_major_formatter(mticker.FuncFormatter(_inr_formatter))
    axes[0].legend(frameon=True)

    colors = [GOOGLE_GREEN if v >= 0 else GOOGLE_RED for v in df["net_balance_inr"]]
    bars = axes[1].barh(df["user"], df["net_balance_inr"], color=colors, height=0.62)
    axes[1].axvline(0, color=SLATE_DARK, linewidth=1.0)
    axes[1].invert_yaxis()
    axes[1].set_title("Net Ledger Position (+ Creditor / - Debtor)", pad=12, fontsize=12)
    axes[1].set_xlabel("Net Balance (INR)")
    axes[1].xaxis.set_major_formatter(mticker.FuncFormatter(_inr_formatter))
    max_abs = max(1.0, float(df["net_balance_inr"].abs().max()))
    axes[1].set_xlim(-max_abs * 1.32, max_abs * 1.32)
    for bar, val in zip(bars, df["net_balance_inr"]):
        offset = max_abs * 0.03 if val >= 0 else -max_abs * 0.03
        ha = "left" if val >= 0 else "right"
        axes[1].text(
            val + offset,
            bar.get_y() + bar.get_height() / 2,
            f"₹{val:+,.0f}",
            va="center",
            ha=ha,
            fontsize=8.5,
            fontweight="bold",
        )

    fig.suptitle("User Cashflow Parity & Net Balances Across All Groups", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = out_dir / "02_user_cashflow_and_balances.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def _plot_monthly_trends_and_anomalies(
    cleaned_df: pd.DataFrame,
    anomalies_df: pd.DataFrame,
    out_dir: Path,
) -> Path:
    """Chart 3: Monthly spending trend by group and Isolation Forest anomaly detection scatter."""
    exp = cleaned_df[cleaned_df["tx_type"] == "expense"].copy()
    exp["month"] = pd.to_datetime(exp["timestamp"]).dt.to_period("M").astype(str)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    monthly = exp.groupby(["month", "group_id"])["amount_inr"].sum().unstack(fill_value=0.0)
    colors = [GOOGLE_BLUE, GOOGLE_GREEN, GOOGLE_YELLOW, GOOGLE_RED]
    for idx, col in enumerate(monthly.columns):
        axes[0].plot(
            monthly.index,
            monthly[col],
            marker="o",
            linewidth=2.2,
            label=col,
            color=colors[idx % len(colors)],
        )
    axes[0].set_title("Monthly Expense Trajectory by Group", pad=12, fontsize=12)
    axes[0].set_xlabel("Month (2026)")
    axes[0].set_ylabel("Monthly Spend (INR)")
    axes[0].yaxis.set_major_formatter(mticker.FuncFormatter(_inr_formatter))
    axes[0].legend(title="Group", fontsize=8.5, frameon=True)

    # Right: Scatter of transaction dates vs amounts highlighting Isolation Forest anomalies
    anom_ids = set(anomalies_df["tx_id"]) if not anomalies_df.empty else set()
    normal = exp[~exp["tx_id"].isin(anom_ids)]
    flagged = exp[exp["tx_id"].isin(anom_ids)]

    axes[1].scatter(
        pd.to_datetime(normal["timestamp"]),
        normal["amount_inr"],
        alpha=0.55,
        s=32,
        color=GOOGLE_BLUE,
        label="Normal Expense",
    )
    if not flagged.empty:
        axes[1].scatter(
            pd.to_datetime(flagged["timestamp"]),
            flagged["amount_inr"],
            s=110,
            color=GOOGLE_RED,
            edgecolor=SLATE_DARK,
            linewidth=1.0,
            zorder=5,
            label="Flagged Anomaly (IsoForest / IQR)",
        )
        top_flagged = anomalies_df.head(4)
        offsets = [(8, 4), (8, -14), (8, 6), (8, 6)]
        for idx_a, row in enumerate(top_flagged.itertuples(index=False)):
            dx, dy = offsets[idx_a % len(offsets)]
            axes[1].annotate(
                f"{row.tx_id}\n₹{row.amount_inr:,.0f}",
                xy=(pd.to_datetime(row.timestamp), row.amount_inr),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=7.5,
                fontweight="bold",
                color=GOOGLE_RED,
            )

    axes[1].set_title("Spending Anomaly Detection (Isolation Forest + IQR)", pad=12, fontsize=12)
    axes[1].set_xlabel("Date")
    axes[1].set_ylabel("Transaction Amount (INR)")
    axes[1].yaxis.set_major_formatter(mticker.FuncFormatter(_inr_formatter))
    axes[1].tick_params(axis="x", rotation=20)
    axes[1].legend(frameon=True, fontsize=8.5)

    fig.suptitle("Temporal Spending Patterns & Automated Outlier Detection", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = out_dir / "03_monthly_spending_trends.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def _plot_debt_simplification_network(
    settlement_summary: dict[str, dict[str, Any]],
    out_dir: Path,
) -> Path:
    """Chart 4: Side-by-side NetworkX graph of Raw vs Simplified transfers for largest group + reduction bar."""
    # Pick the group with highest raw transfer count to showcase dramatic simplification
    target_grp = max(
        settlement_summary.keys(),
        key=lambda g: settlement_summary[g]["raw_transfer_count"],
    )
    info = settlement_summary[target_grp]
    raw_g: nx.DiGraph = info["raw_graph"]
    simp_g: nx.DiGraph = info["simplified_graph"]

    fig = plt.figure(figsize=(15, 5.8))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.15, 1.0])
    ax_raw = fig.add_subplot(gs[0, 0])
    ax_simp = fig.add_subplot(gs[0, 1])
    ax_bar = fig.add_subplot(gs[0, 2])

    pos = nx.circular_layout(raw_g)

    def _draw_debt_graph(ax: plt.Axes, graph: nx.DiGraph, title: str, edge_color: str) -> None:
        nx.draw_networkx_nodes(
            graph, pos, ax=ax, node_color="#E8F0FE", edgecolors=GOOGLE_BLUE, linewidths=1.8, node_size=1450
        )
        nx.draw_networkx_labels(graph, pos, ax=ax, font_size=9, font_weight="bold", font_color=SLATE_DARK)
        nx.draw_networkx_edges(
            graph,
            pos,
            ax=ax,
            edge_color=edge_color,
            width=1.6,
            arrows=True,
            arrowsize=14,
            connectionstyle="arc3,rad=0.10",
            alpha=0.85,
            min_source_margin=18,
            min_target_margin=18,
        )
        edge_labels = {(u, v): f"₹{d['weight_inr']:,.0f}" for u, v, d in graph.edges(data=True)}
        nx.draw_networkx_edge_labels(
            graph, pos, edge_labels=edge_labels, ax=ax, font_size=7.5, label_pos=0.35, bbox=dict(alpha=0.7, fc="white", ec="none")
        )
        ax.set_title(title, fontsize=11, pad=10)
        ax.axis("off")

    _draw_debt_graph(
        ax_raw,
        raw_g,
        f"{target_grp}: Before Simplification\n({info['raw_transfer_count']} UPI Transfers, ₹{info['raw_volume_inr']:,.0f})",
        GOOGLE_RED,
    )
    _draw_debt_graph(
        ax_simp,
        simp_g,
        f"{target_grp}: After Min-Cash-Flow\n({info['simplified_transfer_count']} UPI Transfers, ₹{info['simplified_volume_inr']:,.0f})",
        GOOGLE_GREEN,
    )

    # Right bar chart comparing Raw vs Simplified transfers across all groups
    grps = sorted(settlement_summary.keys())
    raw_counts = [settlement_summary[g]["raw_transfer_count"] for g in grps]
    simp_counts = [settlement_summary[g]["simplified_transfer_count"] for g in grps]
    x = np.arange(len(grps))
    w = 0.36
    ax_bar.bar(x - w / 2, raw_counts, width=w, color=GOOGLE_RED, alpha=0.85, label="Raw Pairwise")
    ax_bar.bar(x + w / 2, simp_counts, width=w, color=GOOGLE_GREEN, alpha=0.90, label="Simplified (Min-Cash-Flow)")
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(grps, rotation=22, ha="right", fontsize=8.5)
    ax_bar.set_ylabel("Number of UPI Transfers Needed")
    ax_bar.set_title("Transfer Reduction Across Groups", fontsize=11, pad=10)
    ax_bar.legend(frameon=True, fontsize=8)
    for idx_g, (r_c, s_c) in enumerate(zip(raw_counts, simp_counts)):
        red = settlement_summary[grps[idx_g]]["transfer_reduction_pct"]
        ax_bar.text(idx_g, max(r_c, s_c) + 0.3, f"-{red:.0f}%", ha="center", fontsize=8.5, fontweight="bold", color=GOOGLE_GREEN)

    fig.suptitle("Graph-Based Debt Simplification: Eliminating Redundant Cycles", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = out_dir / "04_debt_simplification_network.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def _plot_fairness_and_reliability(
    user_df: pd.DataFrame,
    rounding_benchmark: dict[str, Any],
    out_dir: Path,
) -> Path:
    """Chart 5: Rounding fairness residual comparison & User Payment Reliability Scores."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))

    # Left: Hamilton Fair Tie-Breaker vs Naive Alphabetical Rounding residual
    users = rounding_benchmark["users"]
    fair_vals = [rounding_benchmark["fair_bias_paise"][u] for u in users]
    naive_vals = [rounding_benchmark["naive_bias_paise"][u] for u in users]
    x = np.arange(len(users))
    w = 0.38
    axes[0].bar(
        x - w / 2,
        naive_vals,
        width=w,
        color=GOOGLE_RED,
        alpha=0.82,
        label=f"Naive Alpha Tie-Break (σ={rounding_benchmark['naive_std_paise']:.2f}p, max={rounding_benchmark['naive_max_abs_bias_paise']:.1f}p)",
    )
    axes[0].bar(
        x + w / 2,
        fair_vals,
        width=w,
        color=GOOGLE_GREEN,
        alpha=0.90,
        label=f"Hamilton Fair Tie-Break (σ={rounding_benchmark['fair_std_paise']:.2f}p, max={rounding_benchmark['fair_max_abs_bias_paise']:.1f}p)",
    )
    axes[0].axhline(0, color=SLATE_DARK, linewidth=0.9)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(users, rotation=30, ha="right")
    axes[0].set_title("Cumulative Rounding Bias: Fair vs. Naive Tie-Breaking", fontsize=12, pad=12)
    axes[0].set_ylabel("Cumulative Rounding Residual (Paise)")
    axes[0].legend(frameon=True, fontsize=8.5)

    # Right: User Reliability Score & Overdue Exposure
    rel_df = user_df.sort_values("reliability_score", ascending=True)
    tier_colors = [
        GOOGLE_GREEN if s >= 85 else (GOOGLE_YELLOW if s >= 65 else GOOGLE_RED)
        for s in rel_df["reliability_score"]
    ]
    bars = axes[1].barh(rel_df["user"], rel_df["reliability_score"], color=tier_colors, height=0.62)
    axes[1].axvline(85, color=GOOGLE_GREEN, linestyle="--", linewidth=1.0, label="Trusted Threshold (85)")
    axes[1].axvline(65, color=GOOGLE_RED, linestyle="--", linewidth=1.0, label="Risk Threshold (65)")
    axes[1].set_xlim(0, 118)
    axes[1].set_title("User Payment Reliability Score (Missed-Payment Guard)", fontsize=12, pad=12)
    axes[1].set_xlabel("Reliability Score (0 - 100)")
    for bar, row in zip(bars, rel_df.itertuples(index=False)):
        axes[1].text(
            bar.get_width() + 1.5,
            bar.get_y() + bar.get_height() / 2,
            f"{row.reliability_score:.1f} (Missed: {row.missed_count})",
            va="center",
            fontsize=8.2,
        )
    axes[1].legend(loc="lower right", frameon=True, fontsize=8)

    fig.suptitle("Fairness Guarantees: Rounding Conservation & Missed-Payment Risk", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = out_dir / "05_fairness_and_reliability_dashboard.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def _plot_user_clustering_pca(user_df: pd.DataFrame, out_dir: Path) -> Path:
    """Chart 6: K-Means behavioral user personas in PCA space & paid/consumed parity."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    persona_colors = {
        "Anchor Payer": GOOGLE_BLUE,
        "Balanced Settler": GOOGLE_GREEN,
        "Late / High-Risk Settler": GOOGLE_RED,
    }

    for persona, grp in user_df.groupby("persona"):
        c = persona_colors.get(str(persona), SLATE_MID)
        axes[0].scatter(
            grp["pca_1"],
            grp["pca_2"],
            s=160,
            color=c,
            edgecolor=SLATE_DARK,
            linewidth=1.0,
            label=persona,
            alpha=0.9,
        )
        for row in grp.itertuples(index=False):
            axes[0].annotate(
                row.user,
                xy=(row.pca_1, row.pca_2),
                xytext=(6, 5),
                textcoords="offset points",
                fontsize=9,
                fontweight="bold",
            )

    axes[0].axhline(0, color="#DADCE0", linestyle="--", linewidth=0.9)
    axes[0].axvline(0, color="#DADCE0", linestyle="--", linewidth=0.9)
    axes[0].set_title("K-Means User Behavioral Personas (PCA Projection)", fontsize=12, pad=12)
    axes[0].set_xlabel("Principal Component 1")
    axes[0].set_ylabel("Principal Component 2")
    axes[0].legend(title="Persona Cluster", frameon=True)

    # Right: Paid-to-Consumed Ratio vs Reliability Score
    for persona, grp in user_df.groupby("persona"):
        c = persona_colors.get(str(persona), SLATE_MID)
        axes[1].scatter(
            grp["paid_to_consumed_ratio"],
            grp["reliability_score"],
            s=grp["transactions_participated"] * 2.2,
            color=c,
            edgecolor=SLATE_DARK,
            linewidth=1.0,
            label=persona,
            alpha=0.85,
        )
        for row in grp.itertuples(index=False):
            axes[1].annotate(
                row.user,
                xy=(row.paid_to_consumed_ratio, row.reliability_score),
                xytext=(5, 4),
                textcoords="offset points",
                fontsize=8.5,
            )

    axes[1].axvline(1.0, color=SLATE_MID, linestyle="--", linewidth=1.0, label="Paid = Consumed Parity (1.0)")
    axes[1].set_title("Contribution Parity vs. Reliability Score", fontsize=12, pad=12)
    axes[1].set_xlabel("Paid / Consumed Ratio (>1 = Net Creditor)")
    axes[1].set_ylabel("Reliability Score (0 - 100)")
    axes[1].legend(frameon=True, fontsize=8)

    fig.suptitle("User Segmentation & Behavioral Risk Profiling", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = out_dir / "06_user_clustering_pca.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out
