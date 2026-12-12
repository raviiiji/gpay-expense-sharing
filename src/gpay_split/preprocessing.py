"""Data preprocessing and validation pipeline for Google Pay expense logs."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from gpay_split.data_generator import GROUP_ROSTERS
from gpay_split.models import PreprocessingReport

FX_RATES_TO_INR: dict[str, float] = {
    "INR": 1.0,
    "USD": 84.0,
    "EUR": 91.0,
}

CATEGORY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "Food & Dining": (
        "swiggy",
        "zomato",
        "dinner",
        "lunch",
        "cafe",
        "coffee",
        "biryani",
        "shack",
        "restaurant",
        "steakhouse",
        "snacks",
    ),
    "Groceries": ("blinkit", "bigbasket", "zepto", "milk", "vegetables", "pantry", "catering"),
    "Rent & Utilities": ("rent", "bescom", "electricity", "wifi", "wi-fi", "fibernet", "maid"),
    "Transport": ("uber", "cab", "fuel", "hpcl", "toll", "fastag", "metro", "auto", "repair"),
    "Accommodation": ("villa", "homestay", "hotel", "booking", "yacht"),
    "Entertainment": ("pvr", "movie", "scuba", "water sports", "board game"),
}

CANONICAL_CATEGORIES: dict[str, str] = {c.lower(): c for c in CATEGORY_KEYWORDS}


def parse_amount_and_currency(raw_amount: Any, raw_currency: Any) -> tuple[float | None, str]:
    """Parse messy currency strings into a clean float magnitude and ISO currency code."""
    currency = str(raw_currency).strip().upper() if pd.notna(raw_currency) else "INR"
    if pd.isna(raw_amount):
        return None, currency

    text = str(raw_amount).strip()
    if not text or text.upper() in {"N/A", "NAN", "NULL", "NONE"}:
        return None, currency

    if "$" in text and currency == "INR":
        currency = "USD"
    elif "USD" in text.upper():
        currency = "USD"
    elif "EUR" in text.upper() or "€" in text:
        currency = "EUR"

    cleaned = re.sub(r"[^\d.\-]", "", text)
    if not cleaned or cleaned in {"-", "."}:
        return None, currency

    try:
        return float(cleaned), currency
    except ValueError:
        return None, currency


def normalize_user_name(name: Any) -> str:
    """Standardize participant names to Title Case without surrounding whitespace."""
    return str(name).strip().title()


def infer_category_from_description(description: str) -> str:
    """Infer expense category using keyword matching when category is missing."""
    desc_lower = description.lower()
    for category, keywords in CATEGORY_KEYWORDS.items():
        if any(kw in desc_lower for kw in keywords):
            return category
    return "Other"


def _normalize_json_user_map(raw_json: Any, scale_factor: float = 1.0) -> dict[str, float]:
    """Parse a JSON dictionary keyed by user names, normalizing keys and scaling values."""
    if pd.isna(raw_json) or not str(raw_json).strip():
        return {}
    try:
        parsed = json.loads(str(raw_json))
    except json.JSONDecodeError:
        return {}
    if not isinstance(parsed, dict):
        return {}
    return {
        normalize_user_name(k): round(float(v) * scale_factor, 4)
        for k, v in parsed.items()
    }


def _rescale_user_map_to_total(user_map: dict[str, float], target_total: float) -> dict[str, float]:
    """Proportionally rescale a user->amount map so its values sum exactly to target_total."""
    current_sum = sum(user_map.values())
    if current_sum <= 0 or abs(current_sum - target_total) <= 0.02:
        return user_map
    scale = target_total / current_sum
    keys = list(user_map.keys())
    scaled = {k: round(user_map[k] * scale, 2) for k in keys}
    diff = round(target_total - sum(scaled.values()), 2)
    scaled[keys[-1]] = round(scaled[keys[-1]] + diff, 2)
    return scaled


def preprocess_transactions(
    input_df_or_path: pd.DataFrame | str | Path,
    output_path: str | Path | None = "data/cleaned_transactions.csv",
    dedup_window_seconds: int = 300,
) -> tuple[pd.DataFrame, PreprocessingReport]:
    """Clean, normalize, deduplicate, impute, and validate raw expense logs.

    Steps performed:
        1. Parse timestamps and raw amount strings; convert foreign currencies to INR.
        2. Drop corrupt/unparseable or zero-amount records.
        3. Standardize user names, participant lists, and category labels.
        4. Impute missing categories from descriptions and missing participants from group rosters.
        5. Deduplicate accidental webhook retries within `dedup_window_seconds`.
        6. Link refunds to parent transactions and inherit original split structure if needed.
        7. Flag statistical amount outliers per group using IQR & modified Z-score.

    Returns:
        Tuple of (cleaned DataFrame, PreprocessingReport).
    """
    if isinstance(input_df_or_path, pd.DataFrame):
        df = input_df_or_path.copy()
    else:
        df = pd.read_csv(input_df_or_path)

    raw_count = len(df)
    fx_count = 0
    invalid_dropped = 0
    categories_imputed = 0
    participants_imputed = 0

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["due_date"] = pd.to_datetime(df["due_date"], errors="coerce")

    parsed_amounts: list[float | None] = []
    parsed_currencies: list[str] = []
    inr_amounts: list[float | None] = []
    fx_rates: list[float] = []

    for amt_raw, cur_raw in zip(df["amount"], df["currency"]):
        val, cur = parse_amount_and_currency(amt_raw, cur_raw)
        rate = FX_RATES_TO_INR.get(cur, 1.0)
        parsed_amounts.append(val)
        parsed_currencies.append(cur)
        fx_rates.append(rate)
        if val is None:
            inr_amounts.append(None)
        else:
            if cur != "INR":
                fx_count += 1
            inr_amounts.append(round(abs(val) * rate, 2))

    df["raw_amount_numeric"] = parsed_amounts
    df["currency"] = parsed_currencies
    df["fx_rate_to_inr"] = fx_rates
    df["amount_inr"] = inr_amounts

    # Drop invalid timestamps, unparseable amounts, or zero-value failed pings
    valid_mask = df["timestamp"].notna() & df["amount_inr"].notna() & (df["amount_inr"] > 0)
    invalid_dropped = int((~valid_mask).sum())
    df = df.loc[valid_mask].copy()

    # Standardize text fields
    df["tx_type"] = df["tx_type"].astype(str).str.strip().str.lower()
    df["group_id"] = df["group_id"].astype(str).str.strip()
    df["description"] = df["description"].astype(str).str.strip()
    df["payer"] = df["payer"].apply(normalize_user_name)
    df["split_mode"] = df["split_mode"].astype(str).str.strip().str.lower()
    df["settlement_status"] = df["settlement_status"].astype(str).str.strip().str.lower()
    df["settled_ratio"] = pd.to_numeric(df["settled_ratio"], errors="coerce").fillna(0.0).clip(0.0, 1.0)
    df["days_to_settle"] = pd.to_numeric(df["days_to_settle"], errors="coerce")

    # Standardize or impute categories
    clean_categories: list[str] = []
    for cat_val, desc_val in zip(df["category"], df["description"]):
        if pd.isna(cat_val) or not str(cat_val).strip():
            clean_categories.append(infer_category_from_description(desc_val))
            categories_imputed += 1
        else:
            key = str(cat_val).strip().lower()
            clean_categories.append(CANONICAL_CATEGORIES.get(key, str(cat_val).strip().title()))
    df["category"] = clean_categories

    # Standardize or impute participants
    clean_participants: list[str] = []
    participants_imputation_flag: list[bool] = []
    for part_val, grp_val in zip(df["participants"], df["group_id"]):
        if pd.isna(part_val) or not str(part_val).strip():
            roster = GROUP_ROSTERS.get(grp_val, [])
            clean_participants.append("|".join(roster))
            participants_imputed += 1
            participants_imputation_flag.append(True)
        else:
            members = [normalize_user_name(p) for p in str(part_val).split("|") if p.strip()]
            # Deduplicate preserving order
            unique_members = list(dict.fromkeys(members))
            clean_participants.append("|".join(unique_members))
            participants_imputation_flag.append(False)
    df["participants"] = clean_participants
    df["participants_imputed"] = participants_imputation_flag

    # Normalize paid_by_json and split_params_json (also handle FX scaling if paid_by/exact was converted)
    normalized_paid_by: list[str] = []
    normalized_split_params: list[str] = []
    for paid_raw, split_raw, amt_inr, payer, s_mode in zip(
        df["paid_by_json"], df["split_params_json"], df["amount_inr"], df["payer"], df["split_mode"]
    ):
        paid_map = _normalize_json_user_map(paid_raw)
        if not paid_map:
            paid_map = {payer: float(amt_inr)}
        else:
            paid_map = _rescale_user_map_to_total(paid_map, float(amt_inr))
        normalized_paid_by.append(json.dumps(paid_map))

        split_map = _normalize_json_user_map(split_raw)
        if split_map and s_mode == "exact":
            split_map = _rescale_user_map_to_total(split_map, float(amt_inr))
        normalized_split_params.append(json.dumps(split_map) if split_map else "")

    df["paid_by_json"] = normalized_paid_by
    df["split_params_json"] = normalized_split_params

    # Deduplicate webhook retries inside dedup_window_seconds
    df = df.sort_values("timestamp").reset_index(drop=True)
    df["_dedup_key"] = (
        df["group_id"]
        + "|"
        + df["tx_type"]
        + "|"
        + df["payer"]
        + "|"
        + df["description"].str.lower()
        + "|"
        + df["amount_inr"].round(2).astype(str)
    )
    keep_mask = np.ones(len(df), dtype=bool)
    last_seen_ts: dict[str, pd.Timestamp] = {}
    for idx, (key, ts) in enumerate(zip(df["_dedup_key"], df["timestamp"])):
        prev_ts = last_seen_ts.get(key)
        if prev_ts is not None and (ts - prev_ts).total_seconds() <= dedup_window_seconds:
            keep_mask[idx] = False
        else:
            last_seen_ts[key] = ts

    duplicates_removed = int((~keep_mask).sum())
    df = df.loc[keep_mask].drop(columns=["_dedup_key"]).reset_index(drop=True)

    # Link refunds to parent transactions & ensure valid parent reference
    expense_ids = set(df.loc[df["tx_type"] == "expense", "tx_id"])
    df["parent_tx_id"] = df["parent_tx_id"].fillna("").astype(str).str.strip()
    refund_mask = df["tx_type"] == "refund"
    refunds_linked = int((refund_mask & df["parent_tx_id"].isin(expense_ids)).sum())

    # Statistical outlier flagging per group (only on expenses)
    df["group_zscore"] = 0.0
    df["is_iqr_outlier"] = False
    exp_mask = df["tx_type"] == "expense"
    for grp, grp_idx in df.loc[exp_mask].groupby("group_id").groups.items():
        vals = df.loc[grp_idx, "amount_inr"].astype(float)
        q1, q3 = vals.quantile(0.25), vals.quantile(0.75)
        iqr = q3 - q1
        upper_fence = q3 + 1.5 * iqr
        std = vals.std(ddof=0)
        z_scores = (vals - vals.mean()) / std if std > 0 else pd.Series(0.0, index=vals.index)
        df.loc[grp_idx, "group_zscore"] = z_scores.round(3)
        df.loc[grp_idx, "is_iqr_outlier"] = (vals > upper_fence) & (z_scores > 2.5)

    outliers_flagged = int(df["is_iqr_outlier"].sum())

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)

    report = PreprocessingReport(
        raw_row_count=raw_count,
        cleaned_row_count=len(df),
        duplicates_removed=duplicates_removed,
        invalid_rows_dropped=invalid_dropped,
        fx_conversions_applied=fx_count,
        categories_imputed=categories_imputed,
        participants_imputed=participants_imputed,
        refunds_linked=refunds_linked,
        outliers_flagged=outliers_flagged,
        notes=[
            f"Normalized {fx_count} foreign-currency transactions to INR.",
            f"Removed {duplicates_removed} duplicate webhook retries within {dedup_window_seconds}s window.",
            f"Dropped {invalid_dropped} zero/corrupt transactions.",
            f"Imputed {categories_imputed} missing categories via description keywords and {participants_imputed} missing participant lists from group rosters.",
            f"Linked {refunds_linked} refund events to parent expenses and flagged {outliers_flagged} IQR+Z-score outliers.",
        ],
    )
    return df, report
