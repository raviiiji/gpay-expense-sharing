"""Core data models and typed schemas for the Google Pay Expense Sharing system."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class SplitMode(str, Enum):
    """Supported expense splitting strategies."""

    EQUAL = "equal"
    EXACT = "exact"
    PERCENTAGE = "percentage"
    WEIGHTED = "weighted"


class TransactionType(str, Enum):
    """Ledger event types supported by the expense engine."""

    EXPENSE = "expense"
    REFUND = "refund"
    SETTLEMENT = "settlement"


@dataclass
class PreprocessingReport:
    """Audit summary emitted by the data preprocessing pipeline."""

    raw_row_count: int
    cleaned_row_count: int
    duplicates_removed: int
    invalid_rows_dropped: int
    fx_conversions_applied: int
    categories_imputed: int
    participants_imputed: int
    refunds_linked: int
    outliers_flagged: int
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize report to a JSON-friendly dictionary."""
        return asdict(self)


@dataclass
class ExpenseSplitResult:
    """Result of splitting a single transaction across participants."""

    tx_id: str
    group_id: str
    tx_type: str
    split_mode: str
    total_amount_inr: float
    total_paise: int
    paid_by_paise: dict[str, int]
    owed_share_paise: dict[str, int]
    net_delta_paise: dict[str, int]
    rounding_adjustment_paise: dict[str, int]
    status: str = "active"
    notes: str = ""

    @property
    def paid_by_inr(self) -> dict[str, float]:
        """Return upfront contributions in INR."""
        return {u: round(v / 100.0, 2) for u, v in self.paid_by_paise.items()}

    @property
    def owed_share_inr(self) -> dict[str, float]:
        """Return allocated shares in INR."""
        return {u: round(v / 100.0, 2) for u, v in self.owed_share_paise.items()}

    @property
    def net_delta_inr(self) -> dict[str, float]:
        """Return net creditor (+)/debtor (-) balance delta in INR."""
        return {u: round(v / 100.0, 2) for u, v in self.net_delta_paise.items()}


@dataclass
class SettlementTransfer:
    """Directed settlement transfer between a debtor and a creditor."""

    group_id: str
    from_user: str
    to_user: str
    amount_paise: int
    amount_inr: float
    is_overdue_risk: bool = False
    reliability_note: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize transfer to dictionary."""
        return asdict(self)
