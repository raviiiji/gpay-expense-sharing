"""Graph-based debt simplification and Google Pay UPI settlement optimizer."""

from __future__ import annotations

import heapq
import json
from collections import defaultdict
from typing import Any

import networkx as nx
import pandas as pd

from gpay_split.models import ExpenseSplitResult, SettlementTransfer
from gpay_split.splitter import from_paise, to_paise


def build_raw_pairwise_graph(
    split_results: list[ExpenseSplitResult],
    group_id: str | None = None,
) -> nx.DiGraph:
    """Build a directed pairwise debt graph before multi-party simplification.

    For each transaction, if there is one or more net creditors (paid > owed) and
    net debtors (owed > paid), debt is attributed proportionally from debtors to
    creditors, cancelling only direct bilateral A<->B reversals.
    """
    pairwise_paise: dict[tuple[str, str], int] = defaultdict(int)
    users: set[str] = set()

    for res in split_results:
        if group_id is not None and res.group_id != group_id:
            continue

        creditors = [(u, amt) for u, amt in res.net_delta_paise.items() if amt > 0]
        debtors = [(u, -amt) for u, amt in res.net_delta_paise.items() if amt < 0]
        total_credit = sum(amt for _, amt in creditors)
        if total_credit == 0:
            continue

        for u in res.net_delta_paise:
            users.add(u)

        for d_user, d_amt in debtors:
            allocated = 0
            for idx, (c_user, c_amt) in enumerate(creditors):
                if idx == len(creditors) - 1:
                    edge_amt = d_amt - allocated
                else:
                    edge_amt = int(round(d_amt * (c_amt / total_credit)))
                    allocated += edge_amt
                if edge_amt > 0:
                    pairwise_paise[(d_user, c_user)] += edge_amt

    # Cancel direct bilateral edges (u -> v vs v -> u)
    graph = nx.DiGraph()
    for u in sorted(users):
        graph.add_node(u)

    visited: set[tuple[str, str]] = set()
    for (u, v), amt_uv in list(pairwise_paise.items()):
        if (u, v) in visited or (v, u) in visited:
            continue
        visited.add((u, v))
        amt_vu = pairwise_paise.get((v, u), 0)
        net = amt_uv - amt_vu
        if net > 0:
            graph.add_edge(u, v, weight_paise=net, weight_inr=from_paise(net))
        elif net < 0:
            graph.add_edge(v, u, weight_paise=-net, weight_inr=from_paise(-net))

    return graph


def simplify_net_balances(
    net_balances_paise: dict[str, int],
    group_id: str = "ALL",
    reliability_lookup: dict[str, dict[str, Any]] | None = None,
) -> list[SettlementTransfer]:
    """Minimize settlement transfers using exact-pair matching + greedy heap min-cash-flow.

    Guarantees at most (N - 1) transfers for N active participants while strictly
    conserving every user's net balance.
    """
    # Filter non-zero balances
    balances = {u: int(b) for u, b in net_balances_paise.items() if int(b) != 0}
    if not balances:
        return []

    assert sum(balances.values()) == 0, f"Group {group_id} net balances must sum to 0, got {sum(balances.values())}"

    transfers: list[SettlementTransfer] = []
    rel_map = reliability_lookup or {}

    # Phase 1: Exact-match cancellation (if debtor owes X and creditor is owed X, 1-to-1 clears both)
    debtors_by_amt: dict[int, list[str]] = defaultdict(list)
    creditors_by_amt: dict[int, list[str]] = defaultdict(list)
    for user, bal in sorted(balances.items()):
        if bal < 0:
            debtors_by_amt[-bal].append(user)
        elif bal > 0:
            creditors_by_amt[bal].append(user)

    for amt in sorted(list(debtors_by_amt.keys()), reverse=True):
        while debtors_by_amt[amt] and creditors_by_amt.get(amt):
            d_user = debtors_by_amt[amt].pop(0)
            c_user = creditors_by_amt[amt].pop(0)
            balances[d_user] = 0
            balances[c_user] = 0
            transfers.append(_make_transfer(group_id, d_user, c_user, amt, rel_map))

    # Phase 2: Max-heap greedy matching on remaining non-zero balances
    creditor_heap: list[tuple[int, str]] = []
    debtor_heap: list[tuple[int, str]] = []
    for user, bal in balances.items():
        if bal > 0:
            heapq.heappush(creditor_heap, (-bal, user))
        elif bal < 0:
            heapq.heappush(debtor_heap, (bal, user))  # bal is negative, so smallest = largest debt

    while creditor_heap and debtor_heap:
        neg_credit, c_user = heapq.heappop(creditor_heap)
        neg_debt, d_user = heapq.heappop(debtor_heap)
        credit_amt = -neg_credit
        debt_amt = -neg_debt

        settle_amt = min(credit_amt, debt_amt)
        transfers.append(_make_transfer(group_id, d_user, c_user, settle_amt, rel_map))

        rem_credit = credit_amt - settle_amt
        rem_debt = debt_amt - settle_amt
        if rem_credit > 0:
            heapq.heappush(creditor_heap, (-rem_credit, c_user))
        if rem_debt > 0:
            heapq.heappush(debtor_heap, (-rem_debt, d_user))

    return transfers


def _make_transfer(
    group_id: str,
    from_user: str,
    to_user: str,
    amount_paise: int,
    rel_map: dict[str, dict[str, Any]],
) -> SettlementTransfer:
    """Construct a SettlementTransfer annotated with debtor reliability risk."""
    user_rel = rel_map.get(from_user, {})
    score = float(user_rel.get("reliability_score", 100.0))
    missed_cnt = int(user_rel.get("missed_count", 0))
    is_risk = score < 75.0 or missed_cnt >= 3
    note = (
        f"High risk (Reliability {score:.1f}/100, {missed_cnt} missed)"
        if is_risk
        else f"Trusted (Reliability {score:.1f}/100)"
    )
    return SettlementTransfer(
        group_id=group_id,
        from_user=from_user,
        to_user=to_user,
        amount_paise=amount_paise,
        amount_inr=from_paise(amount_paise),
        is_overdue_risk=is_risk,
        reliability_note=note,
    )


def compute_group_settlement_comparison(
    split_results: list[ExpenseSplitResult],
    reliability_df: pd.DataFrame | None = None,
) -> tuple[dict[str, dict[str, Any]], list[SettlementTransfer]]:
    """Compare raw pairwise transfers vs simplified transfers for every group.

    Returns:
        (per_group_summary_dict, all_simplified_transfers)
    """
    rel_lookup: dict[str, dict[str, Any]] = {}
    if reliability_df is not None and not reliability_df.empty:
        rel_lookup = {
            str(r["user"]): r for r in reliability_df.to_dict(orient="records")
        }

    groups = sorted({res.group_id for res in split_results})
    summary: dict[str, dict[str, Any]] = {}
    all_transfers: list[SettlementTransfer] = []

    for grp in groups:
        raw_graph = build_raw_pairwise_graph(split_results, group_id=grp)
        raw_edges = raw_graph.number_of_edges()
        raw_volume_paise = sum(d["weight_paise"] for _, _, d in raw_graph.edges(data=True))

        net_paise: dict[str, int] = defaultdict(int)
        for res in split_results:
            if res.group_id == grp:
                for u, delta in res.net_delta_paise.items():
                    net_paise[u] += delta

        simplified = simplify_net_balances(net_paise, group_id=grp, reliability_lookup=rel_lookup)
        simp_edges = len(simplified)
        simp_volume_paise = sum(t.amount_paise for t in simplified)

        tx_reduction_pct = (
            round((1.0 - (simp_edges / raw_edges)) * 100.0, 1) if raw_edges > 0 else 0.0
        )
        vol_reduction_pct = (
            round((1.0 - (simp_volume_paise / raw_volume_paise)) * 100.0, 1)
            if raw_volume_paise > 0
            else 0.0
        )

        # Build simplified NetworkX graph for visualization/inspection
        simp_graph = nx.DiGraph()
        for node in raw_graph.nodes():
            simp_graph.add_node(node)
        for t in simplified:
            simp_graph.add_edge(t.from_user, t.to_user, weight_paise=t.amount_paise, weight_inr=t.amount_inr)

        summary[grp] = {
            "group_id": grp,
            "raw_transfer_count": raw_edges,
            "simplified_transfer_count": simp_edges,
            "transfer_reduction_pct": tx_reduction_pct,
            "raw_volume_inr": from_paise(raw_volume_paise),
            "simplified_volume_inr": from_paise(simp_volume_paise),
            "volume_reduction_pct": vol_reduction_pct,
            "net_balances_inr": {u: from_paise(v) for u, v in sorted(net_paise.items())},
            "raw_graph": raw_graph,
            "simplified_graph": simp_graph,
        }
        all_transfers.extend(simplified)

    return summary, all_transfers


def compute_unsettled_overdue_obligations(cleaned_df: pd.DataFrame, split_results: list[ExpenseSplitResult]) -> pd.DataFrame:
    """Compute real-time remaining unsettled obligations per transaction considering missed/partial status."""
    split_map = {r.tx_id: r for r in split_results}
    rows: list[dict[str, Any]] = []

    for row in cleaned_df.itertuples(index=False):
        if str(row.tx_type) != "expense" or str(row.settlement_status) == "settled":
            continue
        res = split_map[str(row.tx_id)]
        debtor_raw = getattr(row, "debtor_settlement_json", "")
        debtor_map: dict[str, dict[str, Any]] = {}
        if pd.notna(debtor_raw) and str(debtor_raw).strip():
            debtor_map = json.loads(str(debtor_raw))

        creditors = [(u, amt) for u, amt in res.net_delta_paise.items() if amt > 0]
        total_credit = sum(amt for _, amt in creditors)
        if total_credit == 0:
            continue

        for d_user, d_delta in res.net_delta_paise.items():
            if d_delta >= 0:
                continue
            u_info = debtor_map.get(d_user, {})
            u_status = str(u_info.get("status", row.settlement_status))
            u_ratio = float(u_info.get("ratio", row.settled_ratio))
            unpaid_fraction = max(0.0, 1.0 - u_ratio)
            if u_status == "settled" or unpaid_fraction <= 0:
                continue
            unpaid_debt_paise = int(round((-d_delta) * unpaid_fraction))
            for c_user, c_amt in creditors:
                owed_to_c = int(round(unpaid_debt_paise * (c_amt / total_credit)))
                if owed_to_c > 0:
                    rows.append(
                        {
                            "tx_id": row.tx_id,
                            "group_id": row.group_id,
                            "from_user": d_user,
                            "to_user": c_user,
                            "status": u_status,
                            "unpaid_inr": from_paise(owed_to_c),
                            "due_date": str(row.due_date)[:10],
                        }
                    )

    return pd.DataFrame(rows)
