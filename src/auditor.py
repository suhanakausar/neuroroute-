import random
from typing import Callable, Optional

from src.controller import Controller


class Auditor:
    """Shadow auditor that double-checks 5% of cheap answers against strong."""

    def __init__(
        self,
        controller: Controller,
        audit_rate: float = 0.05,
        rng: Optional[random.Random] = None,
        seed: int = 42,
    ) -> None:
        self.controller = controller
        self.audit_rate = float(audit_rate)
        self.rng = rng or random.Random(seed)
        self.audited_count = 0
        self.regret_count = 0
        self.audit_overhead_cost = 0.0

    def evaluate(
        self,
        tier: str,
        answer_correct: bool,
        get_strong_outcome: Callable[[], tuple[bool, float]],
    ) -> tuple[bool, bool, float]:
        """Audit 5% of cheap-tier answers and feed unbiased outcomes to Controller.

        Returns (audited, regret, extra_audit_cost).
        """
        if tier in ("small", "medium"):
            if self.rng.random() < self.audit_rate:
                strong_correct, audit_cost = get_strong_outcome()
                self.audited_count += 1
                self.audit_overhead_cost += float(audit_cost)
                regret = (not answer_correct) and bool(strong_correct)
                if regret:
                    self.regret_count += 1
                self.controller.record_audit(regret)
                return True, regret, float(audit_cost)
            return False, False, 0.0

        # Strong tier is the reference model (zero regret at zero extra cost).
        # Sample at the same rate into the controller so population regret stays unbiased.
        if self.rng.random() < self.audit_rate:
            self.controller.record_audit(False)
        return False, False, 0.0

    def reset(self) -> None:
        self.audited_count = 0
        self.regret_count = 0
        self.audit_overhead_cost = 0.0
