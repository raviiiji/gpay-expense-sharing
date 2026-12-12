"""Tests for graph-based debt simplification and net-balance conservation."""

from __future__ import annotations

from collections import defaultdict

from gpay_split.settlement import build_raw_pairwise_graph, simplify_net_balances
from gpay_split.splitter import FairExpenseSplitter


def test_simplify_net_balances_preserves_balances_and_minimizes_transfers() -> None:
    balances = {
        "Aarav": 450000,
        "Bhavna": 150000,
        "Chirag": -200000,
        "Diya": -150000,
        "Eshan": -250000,
    }
    transfers = simplify_net_balances(balances, group_id="TestGroup")

    # 5 users -> at most 4 transfers; here Diya<->Bhavna exact match yields 3 transfers
    assert len(transfers) == 3

    reconstructed: dict[str, int] = defaultdict(int)
    for t in transfers:
        reconstructed[t.from_user] -= t.amount_paise
        reconstructed[t.to_user] += t.amount_paise

    assert dict(reconstructed) == balances


def test_cyclic_debt_simplification_reduces_edge_count() -> None:
    splitter = FairExpenseSplitter()
    # A->B, B->C, C->A cycle of ₹500 each + extra ₹200
    r1 = splitter.split_transaction("T1", "Cyc", 1000.0, {"A": 1000.0}, ["A", "B"])
    r2 = splitter.split_transaction("T2", "Cyc", 1000.0, {"B": 1000.0}, ["B", "C"])
    r3 = splitter.split_transaction("T3", "Cyc", 1400.0, {"C": 1400.0}, ["C", "A"])

    raw_graph = build_raw_pairwise_graph([r1, r2, r3], group_id="Cyc")
    assert raw_graph.number_of_edges() == 3

    net = defaultdict(int)
    for r in [r1, r2, r3]:
        for u, d in r.net_delta_paise.items():
            net[u] += d

    simplified = simplify_net_balances(net, group_id="Cyc")
    # Net balances: A = -200, B = 0, C = +200 -> only 1 transfer needed!
    assert len(simplified) == 1
    assert simplified[0].from_user == "A"
    assert simplified[0].to_user == "C"
    assert simplified[0].amount_inr == 200.0
