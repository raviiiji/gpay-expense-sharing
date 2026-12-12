"""Expense splitting and fairness apportionment engine.

Implements exact integer-paise arithmetic, Hamilton's Largest Remainder Method
with cumulative fairness tie-breaking (eliminating systematic penny/paisa drift),
multi-payer uneven contributions, proportional refunds, and missed-payment
reliability scoring.
"""

from __future__ import annotations

import json
from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd

from gpay_split.models import ExpenseSplitResult, SplitMode, TransactionType


def to_paise(amount_inr: float) -> int:
    """Convert an INR float to exact integer paise."""
    return int(round(float(amount_inr) * 100))


def from_paise(paise: int) -> float:
    """Convert integer paise back to INR float rounded to 2 decimals."""
    return round(paise / 100.0, 2)


class FairExpenseSplitter:
    """Stateful expense splitter tracking cumulative rounding fairness across users."""

    def __init__(self) -> None:
        # Positive value means user has absorbed extra remainder paise historically;
        # negative means user received slightly less. Tie-breaking balances this toward 0.
        self.cumulative_rounding_bias_paise: dict[str, int] = defaultdict(int)
        self.naive_rounding_bias_paise: dict[str, int] = defaultdict(int)

    def _allocate_weights_paise(
        self,
        total_paise: int,
        participants: list[str],
        weights: dict[str, float],
    ) -> tuple[dict[str, int], dict[str, int]]:
        """Allocate integer paise across participants via Hamilton Largest Remainder
        with a fairness tie-breaker that minimizes cumulative rounding drift.
        """
        if not participants:
            raise ValueError("Participants list cannot be empty.")

        weight_arr = np.array([float(weights[u]) for u in participants], dtype=float)
        if np.any(weight_arr < 0) or weight_arr.sum() <= 0:
            raise ValueError("Participant weights must be non-negative and sum to > 0.")

        exact_shares = (total_paise * weight_arr) / weight_arr.sum()
        floors = np.floor(exact_shares).astype(int)
        remainders = exact_shares - floors
        leftover = int(total_paise - floors.sum())

        # Compare against naive alphabetical first-k tie-breaker for fairness benchmarking
        naive_floors = floors.copy()
        naive_order = sorted(
            range(len(participants)),
            key=lambda i: (-round(float(remainders[i]), 9), participants[i]),
        )
        for idx in naive_order[:leftover]:
            naive_floors[idx] += 1

        # Fairness-aware tie-breaker: on identical remainders, prefer user with lowest
        # cumulative rounding burden so far so no user systematically overpays over time.
        fair_order = sorted(
            range(len(participants)),
            key=lambda i: (
                -round(float(remainders[i]), 9),
                self.cumulative_rounding_bias_paise[participants[i]],
                participants[i],
            ),
        )
        fair_floors = floors.copy()
        for idx in fair_order[:leftover]:
            fair_floors[idx] += 1

        # Track rounding adjustment relative to exact rational share (in paise-units * 100 or +/-1 indicator)
        allocated: dict[str, int] = {}
        rounding_adj: dict[str, int] = {}
        for i, user in enumerate(participants):
            allocated[user] = int(fair_floors[i])
            adj = int(fair_floors[i] - floors[i])
            rounding_adj[user] = adj
            if leftover > 0:
                # Track signed deviation from exact rational share in millipaise (0.001 paisa)
                # so active users do not accumulate upward bias purely from transaction volume.
                self.cumulative_rounding_bias_paise[user] += int(
                    round((fair_floors[i] - exact_shares[i]) * 1000)
                )
                self.naive_rounding_bias_paise[user] += int(
                    round((naive_floors[i] - exact_shares[i]) * 1000)
                )

        return allocated, rounding_adj

    def _resolve_shares_paise(
        self,
        total_paise: int,
        participants: list[str],
        split_mode: str,
        split_params: dict[str, float] | None = None,
    ) -> tuple[dict[str, int], dict[str, int]]:
        """Resolve owed shares in integer paise for equal, exact, percentage, or weighted modes."""
        mode = SplitMode(split_mode.lower())
        params = split_params or {}

        if mode == SplitMode.EQUAL:
            weights = {u: 1.0 for u in participants}
            return self._allocate_weights_paise(total_paise, participants, weights)

        if mode == SplitMode.WEIGHTED:
            weights = {u: float(params.get(u, 1.0)) for u in participants}
            return self._allocate_weights_paise(total_paise, participants, weights)

        if mode == SplitMode.PERCENTAGE:
            pcts = {u: float(params.get(u, 0.0)) for u in participants}
            pct_sum = sum(pcts.values())
            if abs(pct_sum - 100.0) > 0.5:
                raise ValueError(f"Percentage split must sum to 100%, got {pct_sum:.2f}%.")
            return self._allocate_weights_paise(total_paise, participants, pcts)

        if mode == SplitMode.EXACT:
            raw_paise = {u: to_paise(float(params.get(u, 0.0))) for u in participants}
            diff = total_paise - sum(raw_paise.values())
            if abs(diff) > max(5, len(participants)):
                raise ValueError(
                    f"Exact split sum ({sum(raw_paise.values())}p) differs from total ({total_paise}p)."
                )
            if diff != 0:
                # Distribute tiny FX/rounding residue deterministically to largest share
                target_u = max(participants, key=lambda u: raw_paise[u])
                raw_paise[target_u] += diff
            return raw_paise, {u: (diff if u == max(participants, key=lambda x: raw_paise[x]) else 0) for u in participants}

        raise ValueError(f"Unsupported split mode: {split_mode}")

    def split_transaction(
        self,
        tx_id: str,
        group_id: str,
        total_amount_inr: float,
        paid_by: dict[str, float],
        participants: list[str],
        split_mode: str = "equal",
        split_params: dict[str, float] | None = None,
        tx_type: str = "expense",
        status: str = "settled",
    ) -> ExpenseSplitResult:
        """Split a single expense or refund transaction across participants.

        Conservation invariant:
            sum(net_delta_paise.values()) == 0 for every transaction.
        """
        total_paise = to_paise(abs(total_amount_inr))
        all_users = list(dict.fromkeys([*participants, *paid_by.keys()]))

        # Convert paid_by to exact integer paise summing to total_paise
        paid_paise_raw = {u: to_paise(paid_by.get(u, 0.0)) for u in all_users}
        paid_diff = total_paise - sum(paid_paise_raw.values())
        if paid_diff != 0:
            top_payer = max(paid_by.keys(), key=lambda u: paid_paise_raw[u])
            paid_paise_raw[top_payer] += paid_diff

        allocated_paise, rounding_adj = self._resolve_shares_paise(
            total_paise=total_paise,
            participants=participants,
            split_mode=split_mode,
            split_params=split_params,
        )
        owed_full = {u: allocated_paise.get(u, 0) for u in all_users}
        rounding_full = {u: rounding_adj.get(u, 0) for u in all_users}

        t_type = TransactionType(tx_type.lower())
        if t_type == TransactionType.REFUND:
            # Refund reverses original direction: merchant returns money to `paid_by`
            # (reducing their creditor claim), and participants' owed shares decrease.
            paid_effect = {u: -paid_paise_raw[u] for u in all_users}
            owed_effect = {u: -owed_full[u] for u in all_users}
        else:
            paid_effect = paid_paise_raw
            owed_effect = owed_full

        net_delta = {u: paid_effect[u] - owed_effect[u] for u in all_users}

        # Sanity invariant check: zero-sum conservation
        assert sum(net_delta.values()) == 0, f"Zero-sum violated on {tx_id}: {net_delta}"

        return ExpenseSplitResult(
            tx_id=tx_id,
            group_id=group_id,
            tx_type=t_type.value,
            split_mode=split_mode,
            total_amount_inr=round(total_paise / 100.0, 2),
            total_paise=total_paise,
            paid_by_paise=paid_effect,
            owed_share_paise=owed_effect,
            net_delta_paise=net_delta,
            rounding_adjustment_paise=rounding_full,
            status=status,
        )

    def process_ledger(self, cleaned_df: pd.DataFrame) -> tuple[list[ExpenseSplitResult], pd.DataFrame]:
        """Process an entire cleaned DataFrame into split results and a per-user ledger table."""
        results: list[ExpenseSplitResult] = []
        ledger_rows: list[dict[str, Any]] = []

        # Index parent expenses for fallback metadata on refunds
        parent_lookup: dict[str, dict[str, Any]] = {}

        for row in cleaned_df.itertuples(index=False):
            participants = [p.strip() for p in str(row.participants).split("|") if p.strip()]
            paid_by = json.loads(str(row.paid_by_json))
            split_params = json.loads(str(row.split_params_json)) if str(row.split_params_json).strip() else None

            split_mode = str(row.split_mode)
            if str(row.tx_type) == "refund" and str(row.parent_tx_id) in parent_lookup:
                parent_meta = parent_lookup[str(row.parent_tx_id)]
                # Guarantee refund inherits parent's exact splitting proportions
                split_mode = parent_meta["split_mode"]
                split_params = parent_meta["split_params"]
                participants = parent_meta["participants"]

            res = self.split_transaction(
                tx_id=str(row.tx_id),
                group_id=str(row.group_id),
                total_amount_inr=float(row.amount_inr),
                paid_by=paid_by,
                participants=participants,
                split_mode=split_mode,
                split_params=split_params,
                tx_type=str(row.tx_type),
                status=str(row.settlement_status),
            )
            results.append(res)

            if str(row.tx_type) == "expense":
                parent_lookup[str(row.tx_id)] = {
                    "split_mode": split_mode,
                    "split_params": split_params,
                    "participants": participants,
                }

            debtor_settlement_raw = getattr(row, "debtor_settlement_json", "")
            debtor_settlement_map: dict[str, dict[str, Any]] = {}
            if pd.notna(debtor_settlement_raw) and str(debtor_settlement_raw).strip():
                debtor_settlement_map = json.loads(str(debtor_settlement_raw))

            tx_settled_ratio = float(row.settled_ratio)
            for user in res.net_delta_paise:
                net_paise = res.net_delta_paise[user]
                u_info = debtor_settlement_map.get(user, {})
                u_status = str(u_info.get("status", row.settlement_status))
                u_ratio = float(u_info.get("ratio", tx_settled_ratio))
                u_days = u_info.get("days", row.days_to_settle)

                # For debtors (net_paise < 0), calculate unsettled exposure factoring partial repayments
                if net_paise < 0:
                    if u_status == "settled":
                        outstanding_paise = 0
                    elif u_status == "partial":
                        outstanding_paise = int(round(net_paise * (1.0 - u_ratio)))
                    else:
                        outstanding_paise = net_paise
                else:
                    outstanding_paise = net_paise

                ledger_rows.append(
                    {
                        "tx_id": row.tx_id,
                        "parent_tx_id": row.parent_tx_id,
                        "timestamp": row.timestamp,
                        "group_id": row.group_id,
                        "category": row.category,
                        "tx_type": row.tx_type,
                        "split_mode": split_mode,
                        "user": user,
                        "paid_inr": from_paise(res.paid_by_paise[user]),
                        "owed_inr": from_paise(res.owed_share_paise[user]),
                        "net_delta_inr": from_paise(net_paise),
                        "outstanding_delta_inr": from_paise(outstanding_paise),
                        "rounding_adj_paise": res.rounding_adjustment_paise[user],
                        "settlement_status": u_status,
                        "settled_ratio": u_ratio,
                        "days_to_settle": np.nan if u_days is None else u_days,
                        "is_iqr_outlier": bool(row.is_iqr_outlier),
                    }
                )

        ledger_df = pd.DataFrame(ledger_rows)
        return results, ledger_df


def compute_user_reliability_scores(ledger_df: pd.DataFrame) -> pd.DataFrame:
    """Compute a 0-100 Payment Reliability Score per user from debtor obligations.

    Evaluates only rows where the user had a debtor obligation (`net_delta_inr < 0`)
    on expense transactions so anchor payers are not penalized or inflated unfairly.
    """
    debtor_rows = ledger_df[
        (ledger_df["tx_type"] == "expense") & (ledger_df["net_delta_inr"] < 0)
    ].copy()

    records: list[dict[str, Any]] = []
    for user, grp in debtor_rows.groupby("user"):
        total_obligations = len(grp)
        settled_cnt = int((grp["settlement_status"] == "settled").sum())
        partial_cnt = int((grp["settlement_status"] == "partial").sum())
        missed_cnt = int((grp["settlement_status"] == "missed").sum())
        pending_cnt = int((grp["settlement_status"] == "pending").sum())

        closed_cnt = settled_cnt + partial_cnt + missed_cnt
        on_time_rate = (settled_cnt / closed_cnt) if closed_cnt > 0 else 1.0
        missed_rate = (missed_cnt / closed_cnt) if closed_cnt > 0 else 0.0
        avg_delay = float(grp["days_to_settle"].dropna().mean()) if grp["days_to_settle"].notna().any() else 2.0

        missed_amount = float((-grp.loc[grp["settlement_status"] == "missed", "net_delta_inr"]).sum())
        partial_unpaid = float((-grp.loc[grp["settlement_status"] == "partial", "outstanding_delta_inr"]).sum())
        total_overdue_inr = round(missed_amount + partial_unpaid, 2)

        # Reliability score (0-100): weighted blend of on-time completion, low missed rate, and low delay
        delay_penalty = min(25.0, avg_delay * 1.5)
        score = max(
            0.0,
            min(
                100.0,
                round(75.0 * on_time_rate + 25.0 * (1.0 - missed_rate) - 0.5 * delay_penalty, 1),
            ),
        )

        tier = (
            "Trusted" if score >= 85.0
            else "Moderate Risk" if score >= 65.0
            else "High Missed-Payment Risk"
        )

        records.append(
            {
                "user": user,
                "debtor_obligations": total_obligations,
                "settled_count": settled_cnt,
                "partial_count": partial_cnt,
                "missed_count": missed_cnt,
                "pending_count": pending_cnt,
                "on_time_rate": round(on_time_rate, 3),
                "missed_rate": round(missed_rate, 3),
                "avg_delay_days": round(avg_delay, 2),
                "overdue_exposure_inr": total_overdue_inr,
                "reliability_score": score,
                "reliability_tier": tier,
            }
        )

    return pd.DataFrame(records).sort_values("reliability_score", ascending=False).reset_index(drop=True)
