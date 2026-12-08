import os
import sys
import tempfile

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.router import LearnedRouter, route


def test_route_selects_cheapest_above_tau():
    probs = {"small": 0.72, "medium": 0.85, "strong": 0.94}
    assert route(probs, 0.70) == "small"
    assert route(probs, 0.72) == "small"
    assert route(probs, 0.80) == "medium"
    assert route(probs, 0.90) == "strong"
    assert route(probs, 0.99) == "strong"


def test_learned_router_fit_predict_and_save_load():
    questions = [
        "What is 2 + 2?",
        "What is the capital of France?",
        "How many minutes in an hour?",
        "What color is the sky?",
        "Prove that sqrt(2) is irrational using parity.\nShow all steps?",
        "Solve x^4 - 5x^2 + 4 = 0 and verify 4 roots?\nExplain.",
        "Derive Kalman filter gain matrix for 2D tracking step by step.",
        "Analyze lock-free ring buffer memory ordering under C++20?",
    ]
    correct_by_tier = {
        "small": [1, 1, 1, 1, 0, 0, 0, 0],
        "medium": [1, 1, 1, 1, 1, 0, 0, 0],
        # Single-class labels on strong to verify constant-class fallback
        "strong": [1, 1, 1, 1, 1, 1, 1, 1],
    }

    router = LearnedRouter().fit(questions, correct_by_tier)
    easy_probs = router.predict_proba("What is 3 + 5?")
    hard_probs = router.predict_proba("Prove the convergence of 2D Kalman filter?\nDerive step 1 and 2.")

    for tier in ("small", "medium", "strong"):
        assert 0.0 <= easy_probs[tier] <= 1.0
        assert 0.0 <= hard_probs[tier] <= 1.0

    assert easy_probs["small"] > hard_probs["small"]
    assert easy_probs["strong"] == 1.0
    assert hard_probs["strong"] == 1.0

    with tempfile.TemporaryDirectory() as tmpdir:
        pkl_path = os.path.join(tmpdir, "router.pkl")
        router.save(pkl_path)
        loaded = LearnedRouter.load(pkl_path)
        assert loaded.predict_proba("What is 3 + 5?") == easy_probs


if __name__ == "__main__":
    test_route_selects_cheapest_above_tau()
    test_learned_router_fit_predict_and_save_load()
    print("All router tests passed.")
