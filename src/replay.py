from collections import deque
import os
import random
import threading
import time
from typing import Any

import pandas as pd

from src.auditor import Auditor
from src.config import PRICE_PER_1M_TOKENS
from src.controller import Controller
from src.router import DEFAULT_ROUTER_PATH, TIER_ORDER, LearnedRouter, route

TEST_CSV = os.path.join("data", "test.csv")
RESULTS_TEST_CSV = os.path.join("data", "results_test.csv")
SETUP_NAMES = ("always_strong", "always_small", "plain_router", "cascade", "neuroroute")


def truncate_query(text: str, limit: int = 90) -> str:
    clean = " ".join(str(text).split())
    if len(clean) <= limit:
        return clean
    return clean[: limit - 3] + "..."


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def replay_files_exist(
    test_path: str = TEST_CSV,
    results_path: str = RESULTS_TEST_CSV,
    router_path: str = DEFAULT_ROUTER_PATH,
) -> bool:
    return (
        os.path.exists(test_path)
        and os.path.exists(results_path)
        and os.path.exists(router_path)
    )


class ReplayStream:
    """Replays measured test-set outcomes from results_test.csv using LearnedRouter."""

    TICK_SECONDS = 0.5
    DRIFT_QUEUE_SIZE = 100

    def __init__(
        self,
        test_path: str = TEST_CSV,
        results_path: str = RESULTS_TEST_CSV,
        router_path: str = DEFAULT_ROUTER_PATH,
        seed: int = 42,
    ) -> None:
        self.seed = seed
        self.rng = random.Random(seed)
        self.router_model = LearnedRouter.load(router_path)
        self.rows = self._load_rows(test_path, results_path)
        self.small_wrong_rows = [r for r in self.rows if not r["outcomes"]["small"]["correct"]]
        if not self.small_wrong_rows:
            self.small_wrong_rows = list(self.rows)

        self.controller = Controller(tau=0.80, sla=0.02, window_size=300)
        self.auditor = Auditor(self.controller, audit_rate=0.05, seed=seed)

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._init_state()

    @staticmethod
    def _load_rows(test_path: str, results_path: str) -> list[dict[str, Any]]:
        test_df = pd.read_csv(test_path)
        res_df = pd.read_csv(results_path)

        outcomes_by_id: dict[Any, dict[str, dict[str, Any]]] = {}
        for _, row in res_df.iterrows():
            qid = row["id"]
            tier = str(row["tier"])
            outcomes_by_id.setdefault(qid, {})[tier] = {
                "correct": bool(int(row["correct"])),
                "latency": float(row["latency"]),
                "tokens": int(row["tokens"]),
            }

        rows: list[dict[str, Any]] = []
        for _, row in test_df.iterrows():
            qid = row["id"]
            outcomes = outcomes_by_id.get(qid, {})
            if all(t in outcomes for t in TIER_ORDER):
                rows.append(
                    {
                        "id": int(qid),
                        "question": str(row["question"]),
                        "outcomes": outcomes,
                    }
                )
        if not rows:
            raise ValueError("No complete (small, medium, strong) rows found in test replay data.")
        return rows

    def _init_state(self) -> None:
        self.queries = 0
        self.tier_counts = {"small": 0, "medium": 0, "strong": 0}
        self.recent_items: deque[dict[str, Any]] = deque(maxlen=20)
        self.setup_cost = {name: 0.0 for name in SETUP_NAMES}
        self.setup_correct = {name: 0 for name in SETUP_NAMES}
        self.setup_latencies: dict[str, deque[float]] = {
            name: deque(maxlen=2000) for name in SETUP_NAMES
        }
        self.sla_checks = 0
        self.sla_violations = 0

        self._order = list(range(len(self.rows)))
        self.rng.shuffle(self._order)
        self._cursor = 0
        self._drift_queue: deque[dict[str, Any]] = deque()

    @property
    def total_questions(self) -> int:
        return len(self.rows)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, daemon=True, name="replay-stream")
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            self.step()
            self._stop_event.wait(self.TICK_SECONDS)

    def _next_row_locked(self) -> dict[str, Any]:
        if self._drift_queue:
            return self._drift_queue.popleft()
        if self._cursor >= len(self._order):
            self.rng.shuffle(self._order)
            self._cursor = 0
        row = self.rows[self._order[self._cursor]]
        self._cursor += 1
        return row

    def step(self) -> dict[str, Any]:
        with self._lock:
            row = self._next_row_locked()
            est_probs = self.router_model.predict_proba(row["question"])
            outcomes = row["outcomes"]

            tier_costs = {
                tier: outcomes[tier]["tokens"] / 1_000_000.0 * PRICE_PER_1M_TOKENS[tier]
                for tier in TIER_ORDER
            }

            # 1. Always strong
            self.setup_cost["always_strong"] += tier_costs["strong"]
            self.setup_correct["always_strong"] += int(outcomes["strong"]["correct"])
            self.setup_latencies["always_strong"].append(outcomes["strong"]["latency"])

            # 2. Always small
            self.setup_cost["always_small"] += tier_costs["small"]
            self.setup_correct["always_small"] += int(outcomes["small"]["correct"])
            self.setup_latencies["always_small"].append(outcomes["small"]["latency"])

            # 3. Plain router (fixed tau 0.80, no audit)
            plain_tier = route(est_probs, 0.80)
            self.setup_cost["plain_router"] += tier_costs[plain_tier]
            self.setup_correct["plain_router"] += int(outcomes[plain_tier]["correct"])
            self.setup_latencies["plain_router"].append(outcomes[plain_tier]["latency"])

            # 4. Cascade (small first, then strong if small estimate < 0.80)
            cascade_cost = tier_costs["small"]
            cascade_latency = outcomes["small"]["latency"]
            if est_probs["small"] < 0.80:
                cascade_cost += tier_costs["strong"]
                cascade_latency += outcomes["strong"]["latency"]
                cascade_ok = outcomes["strong"]["correct"]
            else:
                cascade_ok = outcomes["small"]["correct"]
            self.setup_cost["cascade"] += cascade_cost
            self.setup_correct["cascade"] += int(cascade_ok)
            self.setup_latencies["cascade"].append(cascade_latency)

            # 5. NeuroRoute
            nr_tier = route(est_probs, self.controller.tau)
            nr_out = outcomes[nr_tier]
            audited, regret, audit_cost = self.auditor.evaluate(
                nr_tier,
                nr_out["correct"],
                lambda: (outcomes["strong"]["correct"], tier_costs["strong"]),
            )
            nr_cost = tier_costs[nr_tier] + audit_cost
            self.setup_cost["neuroroute"] += nr_cost
            self.setup_correct["neuroroute"] += int(nr_out["correct"])
            self.setup_latencies["neuroroute"].append(nr_out["latency"])

            if self.controller.audits >= 10:
                self.sla_checks += 1
                if self.controller.regret_upper_bound > self.controller.sla:
                    self.sla_violations += 1

            self.queries += 1
            self.tier_counts[nr_tier] += 1

            item = {
                "id": self.queries,
                "query": truncate_query(row["question"], 90),
                "tier": nr_tier,
                "latency": round(nr_out["latency"], 3),
                "tokens": nr_out["tokens"],
                "cost": round(nr_cost, 6),
                "audited": audited,
                "regret": regret,
                "correct": bool(nr_out["correct"]),
            }
            self.recent_items.appendleft(item)
            return item

    def trigger_drift(self) -> dict[str, Any]:
        with self._lock:
            self._drift_queue.clear()
            for _ in range(self.DRIFT_QUEUE_SIZE):
                self._drift_queue.append(self.rng.choice(self.small_wrong_rows))
        return {"status": "drift_started", "queued_hard_queries": self.DRIFT_QUEUE_SIZE}

    def set_sla(self, value: float) -> dict[str, float]:
        with self._lock:
            updated = self.controller.set_sla(value)
        return {"sla": updated}

    def reset(self) -> dict[str, str]:
        with self._lock:
            self.rng = random.Random(self.seed)
            self.controller.reset()
            self.auditor = Auditor(self.controller, audit_rate=0.05, seed=self.seed)
            self._init_state()
        return {"status": "reset"}

    def metrics(self) -> dict[str, Any]:
        with self._lock:
            strong_cost = self.setup_cost["always_strong"]
            nr_cost = self.setup_cost["neuroroute"]
            net_savings = strong_cost - nr_cost
            cost_saved_pct = (net_savings / strong_cost) * 100.0 if strong_cost > 0 else 0.0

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

            nr_lats = list(self.setup_latencies["neuroroute"])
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
                "latency_p50": round(percentile(nr_lats, 50), 3),
                "latency_p95": round(percentile(nr_lats, 95), 3),
                "tau_history": list(self.controller.tau_history),
                "bound_history": list(self.controller.bound_history),
                "baselines": baselines,
                "audit_overhead_cost": round(self.auditor.audit_overhead_cost, 6),
                "net_savings": round(net_savings, 6),
                "sla_violation_rate": round(sla_violation_rate, 4),
                "data_mode": "REAL MEASURED RESULTS (REPLAY)",
                "prices_note": "Prices are simulated; latency and tokens are measured",
                "drift_active": len(self._drift_queue) > 0,
            }

    def recent(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self.recent_items)

    def detailed_evaluation(self) -> dict[str, dict[str, Any]]:
        """Return full comparison metrics across all 5 setups for evaluate.py."""
        with self._lock:
            strong_cost = self.setup_cost["always_strong"]
            strong_correct = self.setup_correct["always_strong"]
            summary: dict[str, dict[str, Any]] = {}
            for name in SETUP_NAMES:
                total_cost = self.setup_cost[name]
                cost_per_1k = (total_cost / self.queries) * 1000.0 if self.queries > 0 else 0.0
                pct_saved = ((strong_cost - total_cost) / strong_cost) * 100.0 if strong_cost > 0 else 0.0
                rel_acc = (self.setup_correct[name] / strong_correct) * 100.0 if strong_correct > 0 else 100.0
                lats = list(self.setup_latencies[name])
                net_sav = strong_cost - total_cost

                if name == "neuroroute":
                    viol_rate = self.sla_violations / self.sla_checks if self.sla_checks > 0 else 0.0
                elif name == "always_strong":
                    viol_rate = 0.0
                else:
                    # Empirical quality loss relative to strong compared against SLA
                    emp_loss = max(0.0, (strong_correct - self.setup_correct[name]) / max(1, self.queries))
                    viol_rate = 1.0 if emp_loss > self.controller.sla else 0.0

                summary[name] = {
                    "queries": self.queries,
                    "cost_per_1000": round(cost_per_1k, 4),
                    "pct_saved_vs_always_strong": round(pct_saved, 2),
                    "relative_accuracy_pct": round(min(100.0, rel_acc), 2),
                    "latency_p50": round(percentile(lats, 50), 3),
                    "latency_p95": round(percentile(lats, 95), 3),
                    "sla_violation_rate": round(viol_rate, 4),
                    "net_savings_usd": round(net_sav, 6),
                }
            return summary
