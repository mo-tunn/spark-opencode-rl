from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

STAGE_LIMITS = {"pilot": Decimal("1.35"), "train": Decimal("20.86"), "eval": Decimal("4.79")}
RESERVE = Decimal(3)
AUTOMATION_LIMIT = Decimal(27)


@dataclass(frozen=True)
class Budget:
    stage: str
    verified_credit: Decimal | None
    committed_total: Decimal
    committed_stage: Decimal
    hourly_rate_ceiling: Decimal
    cleanup_seconds: int = 120
    fixed_cost_ceiling: Decimal = Decimal("0.15")
    spend_remaining_credit: bool = False

    def timeout_seconds(self) -> int:
        if self.verified_credit is None:
            raise ValueError("Remaining workspace credit is unverified")
        amounts = (self.verified_credit, self.committed_total, self.committed_stage,
                   self.hourly_rate_ceiling, self.fixed_cost_ceiling)
        if any(not value.is_finite() or value < 0 for value in amounts):
            raise ValueError("Budget values must be finite and nonnegative")
        if self.stage not in STAGE_LIMITS or self.hourly_rate_ceiling == 0:
            raise ValueError("Unknown stage or invalid upper-bound rate")
        if self.committed_stage > self.committed_total or self.cleanup_seconds < 0:
            raise ValueError("Inconsistent budget ledger")
        if self.spend_remaining_credit:
            if self.stage != "train":
                raise ValueError("Spending the remaining credit is restricted to training")
            available = self.verified_credit
        else:
            available = min(
                self.verified_credit - RESERVE,
                AUTOMATION_LIMIT - self.committed_total,
                STAGE_LIMITS[self.stage] - self.committed_stage,
            )
        available -= self.fixed_cost_ceiling
        seconds = int(3600 * available / self.hourly_rate_ceiling) - self.cleanup_seconds
        if seconds <= 0:
            raise ValueError("No execution time remains within the stage cap")
        return seconds
