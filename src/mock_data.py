from collections import deque
import random
import threading
import time
from typing import Any

from src.auditor import Auditor
from src.config import PRICE_PER_1M_TOKENS
from src.controller import Controller
from src.router import Router, choose_tier

# 40 realistic sample queries grouped by difficulty band (easy, medium, hard)
SAMPLE_QUESTIONS: list[tuple[str, str]] = [
    # Easy chat & quick facts (low difficulty)
    ("easy", "What is the capital of France?"),
    ("easy", "How many minutes are in an hour?"),
    ("easy", "What is 15 percent of 200?"),
    ("easy", "Convert 72 degrees Fahrenheit to Celsius."),
    ("easy", "Summarize the difference between HTTP and HTTPS in two sentences."),
    ("easy", "What is the chemical symbol for potassium?"),
    ("easy", "Write a polite two-line follow-up email for a meeting."),
    ("easy", "Which planet in our solar system has the most moons?"),
    ("easy", "What is the square root of 144?"),
    ("easy", "Format this date '2026-12-03' as 'December 3, 2026'."),
    ("easy", "What gas makes up about 78% of Earth's atmosphere?"),
    ("easy", "List three primary colors in additive RGB lighting."),
    ("easy", "What does JSON stand for in web development?"),
    ("easy", "Name the largest ocean on Earth."),
    # Medium science, facts & standard coding/math
    ("medium", "Explain how photosynthesis converts light energy into glucose."),
    ("medium", "Write a Python function to check whether a string is a palindrome."),
    ("medium", "What caused the 1929 Wall Street crash and Great Depression?"),
    ("medium", "Solve for x: 3(2x - 5) + 4 = 25."),
    ("medium", "Explain the difference between TCP and UDP with a streaming example."),
    ("medium", "Why does ice float on liquid water at the molecular level?"),
    ("medium", "Write a SQL query to find the top 5 customers by total spend."),
    ("medium", "Compare mitosis and meiosis in eukaryotic cell division."),
    ("medium", "A train travels 180 km in 2.5 hours; what is its average speed in m/s?"),
    ("medium", "Describe how Postgres MVCC handles concurrent read/write transactions."),
    ("medium", "What is the role of hemoglobin in oxygen transport?"),
    ("medium", "Explain why sky color shifts from blue at noon to red at sunset."),
    ("medium", "Implement binary search in JavaScript without off-by-one errors."),
    ("medium", "How does public-key TLS handshake establish a symmetric session key?"),
    # Hard multi-step math, science & systems reasoning (drift queries)
    ("hard", "Prove that the square root of 2 is irrational using parity arguments."),
    ("hard", "Derive the Kalman filter state update equation for noisy 2D tracking."),
    ("hard", "Explain Raft vs Paxos leader election safety under split-brain partitions."),
    ("hard", "A store raises a price by 25% then discounts by 20%; find net % change and prove it."),
    ("hard", "Analyze a subtle lock-free ring buffer race condition under C++20 memory_order_acquire."),
    ("hard", "Compute the expected number of coin flips to observe two consecutive heads."),
    ("hard", "Explain why Bell's inequality rules out local hidden-variable quantum theories."),
    ("hard", "Determine whether sum_{n=1..inf} ln(n) / n^2 converges and justify rigorously."),
    ("hard", "Compare CRDT state-based vs op-based convergence guarantees under packet duplication."),
    ("hard", "Solve the recurrence T(n) = 2T(n/2) + n log n using recursion-tree analysis."),
    ("hard", "Design a zero-downtime schema migration for a 500M-row sharded orders table."),
    ("hard", "Find all real solutions to x^4 - 5x^2 + 4 = 0 and verify complex roots if any."),
]

QUESTIONS_BY_BAND = {
    "easy": [q for band, q in SAMPLE_QUESTIONS if band == "easy"],
    "medium": [q for band, q in SAMPLE_QUESTIONS if band == "medium"],
    "hard": [q for band, q in SAMPLE_QUESTIONS if band == "hard"],
}

BASE_LATENCY = {
    "small": 0.3,
    "medium": 0.9,
    "strong": 2.5,
}

SETUP_NAMES = ("always_strong", "always_small", "plain_router", "cascade", "neuroroute")


def _clip(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


class MockDataGenerator:
    """Thread-safe synthetic workload generator driving the closed-loop router."""

    DRIFT_DURATION_SECONDS = 30.0
    TICK_SECONDS = 0.5
    BATCH_PER_TICK = 160

    def __init__(self, seed: int = 42, warmup_queries: int = 24000) -> None:
        self.rng = random.Random(seed)
        self.controller = Controller(tau=0.80, sla=0.02, window_size=400)
        self.router = Router()
        self.auditor = Auditor(self.controller, audit_rate=0.05, rng=self.rng)

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._init_state()
        if warmup_queries > 0:
            with self._lock:
                for idx in range(warmup_queries):
                    self._simulate_one_locked(record_recent=(idx >= warmup_queries - 20))

    def _init_state(self) -> None:
        self.queries = 0
        self.drift_until = 0.0
        self.tier_counts = {"small": 0, "medium": 0, "strong": 0}
        self.latencies: deque[float] = deque(maxlen=1000)
        self.recent_items: deque[dict[str, Any]] = deque(maxlen=20)
        self.setup_cost = {name: 0.0 for name in SETUP_NAMES}
        self.setup_correct = {name: 0 for name in SETUP_NAMES}
        self.sla_checks = 0
        self.sla_violations = 0

    def step(self) -> dict[str, Any]:
        with self._lock:
            return self._simulate_one_locked(record_recent=True)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, daemon=True, name="mock-traffic")
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            with self._lock:
                # Simulate a batch per 0.5s tick so drift crosses and recovers within ~30s,
                # while keeping the live feed updating at ~2 queries/sec.
                picked_for_feed = False
                for idx in range(self.BATCH_PER_TICK):
                    is_last = idx == self.BATCH_PER_TICK - 1
                    item = self._simulate_one_locked(record_recent=False)
                    if not picked_for_feed and (item["regret"] or item["audited"] or is_last):
                        self.recent_items.appendleft(item)
                        picked_for_feed = True
            self._stop_event.wait(self.TICK_SECONDS)

    def _sample_difficulty(self, in_drift: bool) -> float:
        if in_drift:
            return _clip(self.rng.uniform(0.45, 0.85))
        r = self.rng.random()
        if r < 0.80:
            return self.rng.uniform(0.0, 0.004)
        if r < 0.90:
            return self.rng.uniform(0.18, 0.28)
        return self.rng.uniform(0.45, 0.75)

    def _pick_question(self, difficulty: float) -> str:
        if difficulty < 0.25:
            band = "easy"
        elif difficulty < 0.55:
            band = "medium"
        else:
            band = "hard"
        return self.rng.choice(QUESTIONS_BY_BAND[band])

    def _simulate_one_locked(self, record_recent: bool = True) -> dict[str, Any]:
        in_drift = time.monotonic() < self.drift_until
        d = self._sample_difficulty(in_drift)
        # During sudden concept drift, router confidence temporarily underestimates difficulty
        d_est = max(0.0, d - 0.55) if in_drift else d
        query_text = self._pick_question(d)

        true_probs = {
            "small": _clip(0.997 - 0.9 * d),
            "medium": _clip(0.998 - 0.6 * d),
            "strong": _clip(0.999 - 0.3 * d),
        }
        est_base = {
            "small": _clip(0.997 - 0.9 * d_est),
            "medium": _clip(0.998 - 0.6 * d_est),
            "strong": _clip(0.999 - 0.3 * d_est),
        }
        est_probs = {
            tier: _clip(prob + self.rng.gauss(0.0, 0.10), 0.0, 0.96)
            for tier, prob in est_base.items()
        }

        u = self.rng.random()
        correct = {tier: (u < prob) for tier, prob in true_probs.items()}

        tokens = self.rng.randint(200, 600)
        tier_costs = {
            tier: tokens * PRICE_PER_1M_TOKENS[tier] / 1_000_000.0
            for tier in ("small", "medium", "strong")
        }

        # 1. Always strong
        self.setup_cost["always_strong"] += tier_costs["strong"]
        self.setup_correct["always_strong"] += int(correct["strong"])

        # 2. Always small
        self.setup_cost["always_small"] += tier_costs["small"]
        self.setup_correct["always_small"] += int(correct["small"])

        # 3. Plain router (fixed tau 0.80, no audit)
        plain_tier = choose_tier(est_probs, 0.80)
        self.setup_cost["plain_router"] += tier_costs[plain_tier]
        self.setup_correct["plain_router"] += int(correct[plain_tier])

        # 4. Cascade (small first, escalate to strong if small estimate < 0.80)
        cascade_cost = tier_costs["small"]
        if est_probs["small"] < 0.80:
            cascade_cost += tier_costs["strong"]
            cascade_ok = correct["strong"]
        else:
            cascade_ok = correct["small"]
        self.setup_cost["cascade"] += cascade_cost
        self.setup_correct["cascade"] += int(cascade_ok)

        # 5. NeuroRoute (adaptive tau + 5% shadow audit)
        nr_tier = self.router.select_tier(est_probs, self.controller.tau)
        audited, regret, audit_cost = self.auditor.evaluate(
            nr_tier,
            correct[nr_tier],
            lambda: (correct["strong"], tier_costs["strong"]),
        )
        nr_cost = tier_costs[nr_tier] + audit_cost
        self.setup_cost["neuroroute"] += nr_cost
        self.setup_correct["neuroroute"] += int(correct[nr_tier])

        latency = max(
            0.05,
            round(BASE_LATENCY[nr_tier] * self.rng.uniform(0.75, 1.30), 3),
        )

        if self.controller.audits >= 10:
            self.sla_checks += 1
            if self.controller.regret_upper_bound > self.controller.sla:
                self.sla_violations += 1

        self.queries += 1
        self.tier_counts[nr_tier] += 1
        self.latencies.append(latency)

        short_query = query_text if len(query_text) <= 90 else query_text[:87] + "..."
        item = {
            "id": self.queries,
            "query": short_query,
            "tier": nr_tier,
            "latency": latency,
            "tokens": tokens,
            "cost": round(nr_cost, 6),
            "audited": audited,
            "regret": regret,
            "correct": bool(correct[nr_tier]),
        }
        if record_recent:
            self.recent_items.appendleft(item)
        return item

    def trigger_drift(self, duration_seconds: float = DRIFT_DURATION_SECONDS) -> dict[str, Any]:
        with self._lock:
            self.drift_until = time.monotonic() + float(duration_seconds)
        return {"status": "drift_started", "duration_seconds": duration_seconds}

    def set_sla(self, sla: float) -> dict[str, float]:
        with self._lock:
            updated = self.controller.set_sla(sla)
        return {"sla": updated}

    def reset(self) -> dict[str, str]:
        with self._lock:
            self.controller.reset()
            self.auditor.reset()
            self._init_state()
        return {"status": "reset"}

    def metrics(self) -> dict[str, Any]:
        with self._lock:
            strong_cost = self.setup_cost["always_strong"]
            nr_cost = self.setup_cost["neuroroute"]
            net_savings = strong_cost - nr_cost
            cost_saved_pct = (
                (net_savings / strong_cost) * 100.0
                if strong_cost > 0
                else 0.0
            )

            strong_correct = self.setup_correct["always_strong"]
            baselines = {}
            for name in SETUP_NAMES:
                cost_per_1k = (
                    (self.setup_cost[name] / self.queries) * 1000.0
                    if self.queries > 0
                    else 0.0
                )
                rel_acc = (
                    (self.setup_correct[name] / strong_correct) * 100.0
                    if strong_correct > 0
                    else 100.0
                )
                baselines[name] = {
                    "cost": round(cost_per_1k, 4),
                    "accuracy": round(min(100.0, rel_acc), 2),
                }

            lat_list = list(self.latencies)
            sla_violation_rate = (
                self.sla_violations / self.sla_checks if self.sla_checks > 0 else 0.0
            )
            return {
                "queries": self.queries,
                "cost_saved_pct": round(cost_saved_pct, 2),
                "tau": round(self.controller.tau, 4),
                "sla": round(self.controller.sla, 4),
                "regret_rate": round(self.controller.regret_rate, 5),
                "regret_upper_bound": round(self.controller.regret_upper_bound, 5),
                "audited": self.auditor.audited_count,
                "tier_counts": dict(self.tier_counts),
                "latency_p50": round(_percentile(lat_list, 50), 3),
                "latency_p95": round(_percentile(lat_list, 95), 3),
                "tau_history": list(self.controller.tau_history),
                "bound_history": list(self.controller.bound_history),
                "baselines": baselines,
                "audit_overhead_cost": round(self.auditor.audit_overhead_cost, 6),
                "net_savings": round(net_savings, 6),
                "sla_violation_rate": round(sla_violation_rate, 4),
                "data_mode": "SIMULATED",
                "drift_active": time.monotonic() < self.drift_until,
            }

    def recent(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self.recent_items)

    # Backward-compatible aliases
    def get_metrics(self) -> dict[str, Any]:
        return self.metrics()

    def get_recent(self) -> list[dict[str, Any]]:
        return self.recent()
