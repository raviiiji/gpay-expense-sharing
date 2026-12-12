"""Tests for raw data preprocessing, FX normalization, deduplication, and imputation."""

from __future__ import annotations

import pandas as pd

from gpay_split.data_generator import generate_raw_dataset
from gpay_split.preprocessing import (
    infer_category_from_description,
    parse_amount_and_currency,
    preprocess_transactions,
)


def test_parse_amount_and_currency() -> None:
    assert parse_amount_and_currency("₹1,450.50", "INR") == (1450.50, "INR")
    assert parse_amount_and_currency("$45.00", "INR") == (45.0, "USD")
    assert parse_amount_and_currency("EUR 30.00", "EUR") == (30.0, "EUR")
    assert parse_amount_and_currency("N/A", "INR")[0] is None


def test_category_inference() -> None:
    assert infer_category_from_description("Swiggy team dinner") == "Food & Dining"
    assert infer_category_from_description("Uber airport cab") == "Transport"
    assert infer_category_from_description("BESCOM electricity bill") == "Rent & Utilities"


def test_preprocess_pipeline_cleans_duplicates_and_corrupt_rows(tmp_path) -> None:
    raw_path = tmp_path / "raw.csv"
    clean_path = tmp_path / "clean.csv"
    raw_df = generate_raw_dataset(output_path=raw_path, n_base_expenses=60, seed=7)

    cleaned_df, report = preprocess_transactions(raw_df, output_path=clean_path)

    assert clean_path.exists()
    assert report.duplicates_removed >= 1
    assert report.invalid_rows_dropped >= 2
    assert cleaned_df["amount_inr"].notna().all()
    assert (cleaned_df["amount_inr"] > 0).all()
    assert cleaned_df["category"].isna().sum() == 0
    assert cleaned_df["participants"].isna().sum() == 0
