from collections import deque
import math


def wilson_upper(failures: int, n: int, z: float = 1.645) -> float:
    """Return the Wilson score upper confidence bound for a failure proportion."""
    if n <= 0:
        return 1.0
    failures = max(0, min(int(failures), int(n)))
    p = failures / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = p + z2 / (2.0 * n)
    margin = z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)
    return min(1.0, (center + margin) / denom)


class Controller:
    """Adaptive threshold controller keeping regret upper bound under the SLA."""

    MIN_TAU = 0.50
    MAX_TAU = 0.99
    HISTORY_LIMIT = 300
    UPDATE_INTERVAL = 10

    def __init__(
        self,
        tau: float = 0.80,
        sla: float = 0.02,
        window_size: int = 250,
    ) -> None:
        self.initial_tau = self._clamp_tau(tau)
        self.tau = self.initial_tau
        self.sla = float(sla)
        self.window_size = int(window_size)
        self.audits = 0
        self.regrets = 0
        self._since_update = 0
        self._window: deque[int] = deque(maxlen=self.window_size)
        self.tau_history: list[float] = []
        self.bound_history: list[float] = []

    @classmethod
    def _clamp_tau(cls, value: float) -> float:
        return round(max(cls.MIN_TAU, min(cls.MAX_TAU, float(value))), 4)

    @property
    def regret_rate(self) -> float:
        if not self._window:
            return 0.0
        return sum(self._window) / len(self._window)

    @property
    def regret_upper_bound(self) -> float:
        if not self._window:
            return 1.0
        return wilson_upper(sum(self._window), len(self._window))

    def set_sla(self, sla: float) -> float:
        self.sla = round(max(0.005, min(0.10, float(sla))), 4)
        return self.sla

    def record_audit(self, regret: bool) -> float:
        """Record one audited outcome and adjust tau every 10 new audits."""
        is_regret = 1 if regret else 0
        self.audits += 1
        self.regrets += is_regret
        self._window.append(is_regret)
        self._since_update += 1

        if self._since_update >= self.UPDATE_INTERVAL:
            self._since_update = 0
            bound = self.regret_upper_bound
            if bound > self.sla:
                self.tau = self._clamp_tau(self.tau + 0.02)
            elif self.audits >= 30 and bound < 0.6 * self.sla:
                self.tau = self._clamp_tau(self.tau - 0.01)

            self.tau_history.append(round(self.tau, 4))
            self.bound_history.append(round(bound, 5))
            if len(self.tau_history) > self.HISTORY_LIMIT:
                self.tau_history = self.tau_history[-self.HISTORY_LIMIT :]
            if len(self.bound_history) > self.HISTORY_LIMIT:
                self.bound_history = self.bound_history[-self.HISTORY_LIMIT :]

        return self.tau

    def reset(self) -> None:
        self.tau = self.initial_tau
        self.audits = 0
        self.regrets = 0
        self._since_update = 0
        self._window.clear()
        self.tau_history = []
        self.bound_history = []
