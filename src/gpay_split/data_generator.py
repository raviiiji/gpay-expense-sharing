"""Reproducible synthetic dataset generator for Google Pay-inspired expense sharing.

Generates realistic multi-group UPI / card expense logs with intentional data quality
anomalies (formatting noise, duplicate retries, missing fields, multi-currency entries,
refunds, uneven multi-payer contributions, and missed/overdue payments) so the
preprocessing and fairness pipelines can be demonstrated and evaluated end-to-end.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

GROUP_ROSTERS: dict[str, list[str]] = {
    "Roommates_Apt4B": ["Aarav", "Bhavna", "Chirag", "Diya", "Eshan"],
    "Goa_Trip_2026": ["Aarav", "Bhavna", "Farah", "Gaurav", "Hina", "Ishaan"],
    "Office_Lunch_Squad": ["Chirag", "Diya", "Eshan", "Farah", "Jaya"],
    "Weekend_Roadtrip": ["Gaurav", "Hina", "Ishaan", "Jaya", "Aarav"],
}

# Behavioral reliability profiles: (on_time_prob, mean_delay_days, anchor_payer_weight)
USER_PROFILES: dict[str, tuple[float, float, float]] = {
    "Aarav": (0.96, 1.2, 2.4),
    "Bhavna": (0.94, 1.8, 1.8),
    "Chirag": (0.85, 4.2, 1.2),
    "Diya": (0.92, 2.1, 1.4),
    "Eshan": (0.62, 11.5, 0.5),   # Frequent late/missed payer
    "Farah": (0.95, 1.5, 1.7),
    "Gaurav": (0.74, 7.5, 0.9),   # Occasional overdue settler
    "Hina": (0.91, 2.5, 1.3),
    "Ishaan": (0.58, 13.0, 0.4),  # High missed-payment risk
    "Jaya": (0.89, 3.0, 1.1),
}

CATEGORY_TEMPLATES: dict[str, list[tuple[str, float, float]]] = {
    "Food & Dining": [
        ("Swiggy team dinner", 450.0, 1800.0),
        ("Zomato lunch order", 280.0, 950.0),
        ("Cafe coffee and snacks", 210.0, 680.0),
        ("Beach shack seafood dinner", 1400.0, 4200.0),
        ("Biryani potluck lunch", 350.0, 1150.0),
    ],
    "Groceries": [
        ("Blinkit milk & vegetables", 320.0, 1200.0),
        ("BigBasket monthly pantry", 1500.0, 4800.0),
        ("Zepto snacks & beverages", 240.0, 890.0),
    ],
    "Rent & Utilities": [
        ("Monthly apartment rent", 35000.0, 45000.0),
        ("BESCOM electricity bill", 1600.0, 3800.0),
        ("ACT Fibernet Wi-Fi bill", 999.0, 1499.0),
        ("Maid & housekeeping", 2500.0, 3500.0),
    ],
    "Transport": [
        ("Uber airport cab", 480.0, 1650.0),
        ("HPCL highway fuel refill", 1800.0, 4200.0),
        ("FASTag toll charges", 260.0, 840.0),
        ("Auto & metro commute", 120.0, 450.0),
    ],
    "Accommodation": [
        ("Goa beachfront villa booking", 12000.0, 24000.0),
        ("Coorg homestay deposit", 6000.0, 12000.0),
    ],
    "Entertainment": [
        ("PVR IMAX movie tickets", 900.0, 2400.0),
        ("Scuba & water sports pass", 3500.0, 9500.0),
        ("Board game cafe entry", 600.0, 1500.0),
    ],
}

GROUP_CATEGORY_WEIGHTS: dict[str, dict[str, float]] = {
    "Roommates_Apt4B": {
        "Rent & Utilities": 0.40,
        "Groceries": 0.38,
        "Food & Dining": 0.16,
        "Transport": 0.06,
    },
    "Goa_Trip_2026": {
        "Accommodation": 0.22,
        "Food & Dining": 0.34,
        "Transport": 0.22,
        "Entertainment": 0.22,
    },
    "Office_Lunch_Squad": {
        "Food & Dining": 0.80,
        "Transport": 0.10,
        "Entertainment": 0.10,
    },
    "Weekend_Roadtrip": {
        "Transport": 0.38,
        "Food & Dining": 0.34,
        "Accommodation": 0.18,
        "Entertainment": 0.10,
    },
}


def _format_messy_amount(amount: float, currency: str, rng: np.random.Generator) -> str:
    """Format an amount with realistic raw-export string noise."""
    roll = rng.random()
    if currency == "USD":
        return f"${amount:,.2f}" if roll < 0.5 else f"USD {amount:.2f}"
    if currency == "EUR":
        return f"EUR {amount:.2f}"
    if roll < 0.25:
        return f"₹{amount:,.2f}"
    if roll < 0.40:
        return f"INR {amount:.2f}"
    return f"{amount:.2f}"


def _messy_text(value: str, rng: np.random.Generator) -> str:
    """Inject benign casing/whitespace noise for preprocessing tests."""
    roll = rng.random()
    if roll < 0.12:
        return f"  {value.lower()} "
    if roll < 0.20:
        return value.upper()
    return value


def generate_raw_dataset(
    output_path: str | Path = "data/raw_transactions.csv",
    n_base_expenses: int = 290,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a realistic raw Google Pay-style expense sharing CSV dataset.

    Args:
        output_path: Destination CSV path.
        n_base_expenses: Number of base expense rows before injecting refunds,
            duplicates, and anomaly test records.
        seed: Random seed for full reproducibility.

    Returns:
        DataFrame representing the raw uncleaned dataset saved to disk.
    """
    rng = np.random.default_rng(seed)
    start_dt = datetime(2026, 6, 1, 9, 0, 0)
    rows: list[dict[str, Any]] = []

    groups = list(GROUP_ROSTERS.keys())
    group_probs = [0.32, 0.24, 0.26, 0.18]

    for idx in range(1, n_base_expenses + 1):
        tx_id = f"GPAY-{idx:04d}"
        group_id = str(rng.choice(groups, p=group_probs))
        roster = GROUP_ROSTERS[group_id]

        # Choose category based on group context
        cat_weights = GROUP_CATEGORY_WEIGHTS[group_id]
        categories = list(cat_weights.keys())
        probs = np.array(list(cat_weights.values()), dtype=float)
        probs /= probs.sum()
        category = str(rng.choice(categories, p=probs))

        desc, low, high = CATEGORY_TEMPLATES[category][
            int(rng.integers(0, len(CATEGORY_TEMPLATES[category])))
        ]
        # Make amounts realistic (often non-divisible numbers like 400.00, 247.33, etc.)
        raw_amt = float(np.round(rng.uniform(low, high), 2))

        # Timestamp spread over 180 days (Goa trip clustered in Aug, Roadtrip in Oct)
        if group_id == "Goa_Trip_2026":
            day_offset = int(rng.integers(65, 82))
        elif group_id == "Weekend_Roadtrip":
            day_offset = int(rng.integers(125, 145))
        else:
            day_offset = int(rng.integers(0, 180))
        tx_dt = start_dt + timedelta(
            days=day_offset,
            hours=int(rng.integers(0, 14)),
            minutes=int(rng.integers(0, 60)),
        )

        # Pick participants (2 to len(roster))
        k_part = int(rng.integers(2, len(roster) + 1))
        if category == "Rent & Utilities" and group_id == "Roommates_Apt4B":
            participants = list(roster)
        else:
            participants = list(rng.choice(roster, size=k_part, replace=False))

        # Pick primary payer weighted by anchor_payer_weight
        p_weights = np.array([USER_PROFILES[u][2] for u in participants], dtype=float)
        p_weights /= p_weights.sum()
        primary_payer = str(rng.choice(participants, p=p_weights))

        # Decide split mode & multi-payer contributions
        split_roll = rng.random()
        split_params: dict[str, float] = {}
        if category == "Rent & Utilities" and "rent" in desc.lower():
            split_mode = "weighted"
            # Room weights: Aarav & Bhavna have master bedrooms (1.3x), others 1.0x
            raw_w = {u: (1.3 if u in {"Aarav", "Bhavna"} else 1.0) for u in participants}
            split_params = raw_w
        elif split_roll < 0.68:
            split_mode = "equal"
        elif split_roll < 0.80:
            split_mode = "weighted"
            split_params = {u: int(rng.integers(1, 5)) for u in participants}
        elif split_roll < 0.91:
            split_mode = "percentage"
            raw_p = rng.dirichlet(np.ones(len(participants))) * 100.0
            rounded_p = np.round(raw_p, 1)
            rounded_p[-1] = round(100.0 - float(rounded_p[:-1].sum()), 1)
            split_params = {u: float(p) for u, p in zip(participants, rounded_p)}
        else:
            split_mode = "exact"
            raw_e = rng.dirichlet(np.ones(len(participants))) * raw_amt
            exact_vals = np.round(raw_e, 2)
            exact_vals[-1] = round(raw_amt - float(exact_vals[:-1].sum()), 2)
            split_params = {u: float(v) for u, v in zip(participants, exact_vals)}

        # Multi-payer on ~14% of transactions
        if len(participants) >= 2 and rng.random() < 0.14:
            co_payers = list(rng.choice(participants, size=2, replace=False))
            ratio = float(np.round(rng.uniform(0.25, 0.75), 2))
            amt_a = round(raw_amt * ratio, 2)
            amt_b = round(raw_amt - amt_a, 2)
            paid_by = {co_payers[0]: amt_a, co_payers[1]: amt_b}
            payer_col = co_payers[0]
        else:
            paid_by = {primary_payer: raw_amt}
            payer_col = primary_payer

        # Multi-currency FX cases (~4%)
        currency = "INR"
        display_amt = raw_amt
        if group_id == "Goa_Trip_2026" and rng.random() < 0.14:
            if rng.random() < 0.65:
                currency = "USD"
                display_amt = round(raw_amt / 84.0, 2)
            else:
                currency = "EUR"
                display_amt = round(raw_amt / 91.0, 2)

        # Per-debtor settlement status based on each debtor's behavioral profile
        debtors = [u for u in participants if u not in paid_by]
        if not debtors:
            debtors = [u for u in participants if u != payer_col]

        risk_penalty = 0.06 if raw_amt > 6000 else 0.0
        debtor_settlement: dict[str, dict[str, Any]] = {}
        debtor_delays: list[int] = []

        for d_user in debtors:
            on_time_p, mean_delay, _ = USER_PROFILES[d_user]
            eff_p = max(0.25, on_time_p - risk_penalty)
            s_roll = rng.random()
            if tx_dt > datetime(2026, 11, 22):
                d_status, d_ratio, d_days = "pending", 0.0, None
            elif s_roll < eff_p:
                d_days = int(max(0, round(rng.exponential(mean_delay))))
                d_status, d_ratio = "settled", 1.0
                debtor_delays.append(d_days)
            elif s_roll < eff_p + 0.08:
                d_days = int(rng.integers(8, 22))
                d_status = "partial"
                d_ratio = float(np.round(rng.uniform(0.35, 0.75), 2))
                debtor_delays.append(d_days)
            else:
                d_status, d_ratio, d_days = "missed", 0.0, None
            debtor_settlement[d_user] = {
                "status": d_status,
                "ratio": d_ratio,
                "days": d_days,
            }

        if not debtor_settlement:
            settlement_status = "settled"
            settled_ratio = 1.0
            days_to_settle: Any = 0
        else:
            ratios = [v["ratio"] for v in debtor_settlement.values()]
            statuses = {v["status"] for v in debtor_settlement.values()}
            settled_ratio = round(float(np.mean(ratios)), 2)
            if statuses == {"settled"}:
                settlement_status = "settled"
            elif statuses == {"pending"}:
                settlement_status = "pending"
            elif all(s == "missed" for s in statuses) or settled_ratio == 0.0:
                settlement_status = "missed"
            else:
                settlement_status = "partial"
            days_to_settle = round(float(np.mean(debtor_delays)), 1) if debtor_delays else np.nan

        # Inject missing category (~5%) and missing participants (~2%)
        cat_out: Any = _messy_text(category, rng)
        if rng.random() < 0.05:
            cat_out = np.nan

        part_out: Any = "|".join(_messy_text(u, rng) for u in participants)
        if rng.random() < 0.02:
            part_out = np.nan

        rows.append(
            {
                "tx_id": tx_id,
                "parent_tx_id": "",
                "tx_type": "expense",
                "timestamp": tx_dt.strftime("%Y-%m-%d %H:%M:%S"),
                "group_id": group_id,
                "description": desc,
                "category": cat_out,
                "currency": currency,
                "amount": _format_messy_amount(display_amt, currency, rng),
                "payer": _messy_text(payer_col, rng),
                "paid_by_json": json.dumps(paid_by),
                "participants": part_out,
                "split_mode": split_mode,
                "split_params_json": json.dumps(split_params) if split_params else "",
                "settlement_status": settlement_status,
                "settled_ratio": settled_ratio,
                "debtor_settlement_json": json.dumps(debtor_settlement) if debtor_settlement else "",
                "due_date": (tx_dt + timedelta(days=7)).strftime("%Y-%m-%d"),
                "days_to_settle": days_to_settle,
            }
        )

    # Inject 5 realistic Refund / Reversal transactions linked to parent expenses
    refund_candidates = [r for r in rows if r["currency"] == "INR" and r["split_mode"] in {"equal", "weighted"}][:5]
    for r_idx, parent in enumerate(refund_candidates, start=1):
        p_amt_str = str(parent["amount"]).replace("₹", "").replace("INR", "").replace(",", "").strip()
        p_amt = float(p_amt_str)
        is_full = r_idx % 2 == 1
        refund_amt = p_amt if is_full else round(p_amt * 0.40, 2)
        p_dt = datetime.strptime(parent["timestamp"], "%Y-%m-%d %H:%M:%S") + timedelta(days=2, hours=3)
        rows.append(
            {
                "tx_id": f"GPAY-REF-{r_idx:03d}",
                "parent_tx_id": parent["tx_id"],
                "tx_type": "refund",
                "timestamp": p_dt.strftime("%Y-%m-%d %H:%M:%S"),
                "group_id": parent["group_id"],
                "description": f"{'Full' if is_full else 'Partial'} refund for {parent['description']}",
                "category": parent["category"] if pd.notna(parent["category"]) else "Food & Dining",
                "currency": "INR",
                "amount": f"-{refund_amt:.2f}",
                "payer": parent["payer"],
                "paid_by_json": json.dumps({str(parent["payer"]).strip().title(): refund_amt}),
                "participants": parent["participants"],
                "split_mode": parent["split_mode"],
                "split_params_json": parent["split_params_json"],
                "settlement_status": "settled",
                "settled_ratio": 1.0,
                "debtor_settlement_json": "",
                "due_date": p_dt.strftime("%Y-%m-%d"),
                "days_to_settle": 0,
            }
        )

    # Inject 4 anomalous high-value outlier expenses (for Isolation Forest & Z-score detection)
    anomalies = [
        ("GPAY-ANOM-01", "Office_Lunch_Squad", "Food & Dining", "Team celebration champagne & steakhouse", 46500.00, "Aarav", ["Chirag", "Diya", "Eshan"]),
        ("GPAY-ANOM-02", "Goa_Trip_2026", "Accommodation", "Last-minute private yacht & villa upgrade", 68900.00, "Bhavna", ["Aarav", "Bhavna", "Farah", "Gaurav", "Hina", "Ishaan"]),
        ("GPAY-ANOM-03", "Weekend_Roadtrip", "Transport", "Emergency SUV transmission repair", 34200.00, "Gaurav", ["Gaurav", "Hina", "Ishaan", "Jaya", "Aarav"]),
        ("GPAY-ANOM-04", "Roommates_Apt4B", "Groceries", "Accidental bulk catering order", 29800.00, "Chirag", ["Aarav", "Bhavna", "Chirag", "Diya", "Eshan"]),
    ]
    for idx_a, (tx_id, grp, cat, desc, amt, payer, parts) in enumerate(anomalies):
        anom_dt = start_dt + timedelta(days=30 + idx_a * 35, hours=20)
        rows.append(
            {
                "tx_id": tx_id,
                "parent_tx_id": "",
                "tx_type": "expense",
                "timestamp": anom_dt.strftime("%Y-%m-%d %H:%M:%S"),
                "group_id": grp,
                "description": desc,
                "category": cat,
                "currency": "INR",
                "amount": f"₹{amt:,.2f}",
                "payer": payer,
                "paid_by_json": json.dumps({payer: amt}),
                "participants": "|".join(parts),
                "split_mode": "equal",
                "split_params_json": "",
                "settlement_status": "missed" if idx_a % 2 == 1 else "partial",
                "settled_ratio": 0.0 if idx_a % 2 == 1 else 0.5,
                "debtor_settlement_json": json.dumps(
                    {
                        u: {
                            "status": "missed" if idx_a % 2 == 1 else "partial",
                            "ratio": 0.0 if idx_a % 2 == 1 else 0.5,
                            "days": None,
                        }
                        for u in parts
                        if u != payer
                    }
                ),
                "due_date": (anom_dt + timedelta(days=7)).strftime("%Y-%m-%d"),
                "days_to_settle": np.nan,
            }
        )

    # Inject 6 duplicate webhook retries & 2 invalid corrupt rows to test cleaning
    for d_idx in range(6):
        dup = dict(rows[d_idx * 10])
        dup["tx_id"] = f"{dup['tx_id']}-DUP"
        orig_dt = datetime.strptime(dup["timestamp"], "%Y-%m-%d %H:%M:%S")
        dup["timestamp"] = (orig_dt + timedelta(seconds=45)).strftime("%Y-%m-%d %H:%M:%S")
        rows.append(dup)

    rows.append(
        {
            "tx_id": "GPAY-CORRUPT-01",
            "parent_tx_id": "",
            "tx_type": "expense",
            "timestamp": "2026-07-15 12:00:00",
            "group_id": "Office_Lunch_Squad",
            "description": "Failed UPI ping",
            "category": "Food & Dining",
            "currency": "INR",
            "amount": "0.00",
            "payer": "Diya",
            "paid_by_json": json.dumps({"Diya": 0.0}),
            "participants": "Diya|Chirag",
            "split_mode": "equal",
            "split_params_json": "",
            "settlement_status": "settled",
            "settled_ratio": 1.0,
            "debtor_settlement_json": "",
            "due_date": "2026-07-22",
            "days_to_settle": 0,
        }
    )
    rows.append(
        {
            "tx_id": "GPAY-CORRUPT-02",
            "parent_tx_id": "",
            "tx_type": "expense",
            "timestamp": "2026-08-04 14:30:00",
            "group_id": "Roommates_Apt4B",
            "description": "Unparseable glitch row",
            "category": "Groceries",
            "currency": "INR",
            "amount": "N/A",
            "payer": "Aarav",
            "paid_by_json": "{}",
            "participants": "Aarav|Bhavna",
            "split_mode": "equal",
            "split_params_json": "",
            "settlement_status": "pending",
            "settled_ratio": 0.0,
            "debtor_settlement_json": "",
            "due_date": "2026-08-11",
            "days_to_settle": np.nan,
        }
    )

    df = pd.DataFrame(rows)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return df
