import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.auditor import Auditor
from src.controller import Controller, wilson_upper
from src.router import choose_tier


def test_wilson_upper_known_values():
    assert wilson_upper(0, 0) == 1.0

    # 0 failures out of 100 at z=1.645 -> z^2 / (n + z^2)
    z2 = 1.645 ** 2
    expected_zero = z2 / (100.0 + z2)
    assert abs(wilson_upper(0, 100, z=1.645) - expected_zero) < 1e-6

    # 5 failures out of 100 at z=1.645 -> ~0.09917
    got_five = wilson_upper(5, 100, z=1.645)
    assert abs(got_five - 0.0991708) < 1e-5

    # 10 failures out of 10 -> bounded at 1.0
    assert abs(wilson_upper(10, 10, z=1.645) - 1.0) < 1e-9


def test_tau_rises_when_bound_above_sla():
    ctrl = Controller(tau=0.80, sla=0.02)
    # 9 audits should not yet trigger an update
    for _ in range(9):
        ctrl.record_audit(True)
    assert ctrl.tau == 0.80
    assert len(ctrl.tau_history) == 0

    # 10th audit triggers update; bound is way above 0.02 so tau rises by 0.02
    ctrl.record_audit(True)
    assert ctrl.tau == 0.82
    assert len(ctrl.tau_history) == 1
    assert len(ctrl.bound_history) == 1
    assert ctrl.bound_history[0] > ctrl.sla


def test_tau_lowers_with_headroom_and_clamps():
    # With sla=0.10, small-sample bounds (n=10, 20) push tau from 0.80 to 0.84,
    # then once n>=50 (bound < 0.06), tau drops back below 0.80.
    ctrl = Controller(tau=0.80, sla=0.10, window_size=100)
    for _ in range(100):
        ctrl.record_audit(False)
    assert ctrl.tau < 0.80

    # Clamping upper bound at 0.99
    high_ctrl = Controller(tau=0.98, sla=0.02)
    for _ in range(20):
        high_ctrl.record_audit(True)
    assert high_ctrl.tau == 0.99

    # Clamping lower bound at 0.50
    low_ctrl = Controller(tau=0.51, sla=0.10)
    for _ in range(100):
        low_ctrl.record_audit(False)
    assert low_ctrl.tau == 0.50


    # set_sla clamps to [0.005, 0.10]
    assert low_ctrl.set_sla(0.001) == 0.005
    assert low_ctrl.set_sla(0.25) == 0.10


def test_history_capped_at_300():
    ctrl = Controller(tau=0.80, sla=0.02)
    for _ in range(3200):
        ctrl.record_audit(False)
    assert len(ctrl.tau_history) == 300
    assert len(ctrl.bound_history) == 300


def test_router_and_auditor():
    probs = {"small": 0.75, "medium": 0.85, "strong": 0.95}
    assert choose_tier(probs, 0.70) == "small"
    assert choose_tier(probs, 0.80) == "medium"
    assert choose_tier(probs, 0.90) == "strong"
    assert choose_tier(probs, 0.99) == "strong"

    ctrl = Controller(tau=0.80, sla=0.02)
    auditor = Auditor(ctrl, audit_rate=1.0)
    audited, regret, cost = auditor.evaluate("small", False, lambda: (True, 0.001))
    assert audited is True
    assert regret is True
    assert cost == 0.001
    assert ctrl.audits == 1
    assert ctrl.regrets == 1


if __name__ == "__main__":
    test_wilson_upper_known_values()
    test_tau_rises_when_bound_above_sla()
    test_tau_lowers_with_headroom_and_clamps()
    test_history_capped_at_300()
    test_router_and_auditor()
    print("All controller tests passed.")
