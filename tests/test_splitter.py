"""Tests for fair expense splitting, rounding conservation, refunds, and reliability scoring."""

from __future__ import annotations

import pytest

from gpay_split.splitter import FairExpenseSplitter


def test_equal_split_zero_sum_and_rotating_rounding() -> None:
    splitter = FairExpenseSplitter()
    users = ["Aarav", "Bhavna", "Chirag"]

    results = [
        splitter.split_transaction(
            tx_id=f"EQ-{i}",
            group_id="G1",
            total_amount_inr=1000.00,
            paid_by={"Aarav": 1000.00},
            participants=users,
            split_mode="equal",
        )
        for i in range(3)
    ]

    for res in results:
        assert sum(res.owed_share_paise.values()) == 100000
        assert sum(res.net_delta_paise.values()) == 0

    # Extra 1 paisa must rotate across Aarav -> Bhavna -> Chirag rather than hitting Aarav every time
    extra_receivers = [
        max(r.rounding_adjustment_paise, key=lambda u: r.rounding_adjustment_paise[u])
        for r in results
    ]
    assert set(extra_receivers) == set(users)


def test_weighted_and_multi_payer_split() -> None:
    splitter = FairExpenseSplitter()
    res = splitter.split_transaction(
        tx_id="MULTI-1",
        group_id="Roommates",
        total_amount_inr=12000.00,
        paid_by={"Aarav": 8500.00, "Bhavna": 3500.00},
        participants=["Aarav", "Bhavna", "Farah", "Gaurav"],
        split_mode="percentage",
        split_params={"Aarav": 25.0, "Bhavna": 25.0, "Farah": 30.0, "Gaurav": 20.0},
    )

    assert res.owed_share_inr == {"Aarav": 3000.0, "Bhavna": 3000.0, "Farah": 3600.0, "Gaurav": 2400.0}
    assert res.net_delta_inr == {"Aarav": 5500.0, "Bhavna": 500.0, "Farah": -3600.0, "Gaurav": -2400.0}
    assert sum(res.net_delta_paise.values()) == 0


def test_proportional_partial_refund_reverses_original_shares() -> None:
    splitter = FairExpenseSplitter()
    orig = splitter.split_transaction(
        tx_id="ORIG-1",
        group_id="Trip",
        total_amount_inr=1000.00,
        paid_by={"Aarav": 1000.00},
        participants=["Aarav", "Bhavna"],
        split_mode="weighted",
        split_params={"Aarav": 3.0, "Bhavna": 1.0},
    )
    refund = splitter.split_transaction(
        tx_id="REF-1",
        group_id="Trip",
        total_amount_inr=400.00,
        paid_by={"Aarav": 400.00},
        participants=["Aarav", "Bhavna"],
        split_mode="weighted",
        split_params={"Aarav": 3.0, "Bhavna": 1.0},
        tx_type="refund",
    )

    combined = {
        u: orig.net_delta_paise[u] + refund.net_delta_paise[u]
        for u in orig.net_delta_paise
    }
    # Remaining net expense is ₹600 split 3:1 (Aarav ₹450, Bhavna ₹150), paid by Aarav -> Bhavna owes ₹150
    assert combined == {"Aarav": 15000, "Bhavna": -15000}


def test_invalid_percentage_sum_raises() -> None:
    splitter = FairExpenseSplitter()
    with pytest.raises(ValueError, match="100%"):
        splitter.split_transaction(
            tx_id="BAD-PCT",
            group_id="G1",
            total_amount_inr=500.00,
            paid_by={"Aarav": 500.00},
            participants=["Aarav", "Bhavna"],
            split_mode="percentage",
            split_params={"Aarav": 50.0, "Bhavna": 30.0},
        )
