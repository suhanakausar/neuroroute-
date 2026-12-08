import os
import pickle
from typing import Mapping, Sequence

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

TIER_ORDER = ("small", "medium", "strong")
DEFAULT_ROUTER_PATH = os.path.join("data", "router.pkl")


def route(probs: Mapping[str, float], tau: float) -> str:
    """Pick the cheapest tier with estimated success probability >= tau, else strong."""
    for tier in TIER_ORDER:
        if float(probs.get(tier, 0.0)) >= tau:
            return tier
    return "strong"


def choose_tier(estimated_probs: Mapping[str, float], tau: float) -> str:
    """Backward-compatible alias for route()."""
    return route(estimated_probs, tau)


class Router:
    """Stateless threshold router selecting the cheapest safe model tier."""

    def select_tier(self, estimated_probs: Mapping[str, float], tau: float) -> str:
        return route(estimated_probs, tau)


def _text_stats(questions: Sequence[str]) -> np.ndarray:
    rows = []
    for q in questions:
        text = str(q)
        length = float(len(text))
        digits = float(sum(1 for ch in text if ch.isdigit()))
        qmarks = float(text.count("?"))
        lines = float(len(text.splitlines()) or 1)
        rows.append([length, digits, qmarks, lines])
    return np.asarray(rows, dtype=np.float64)


class LearnedRouter:
    """Per-tier LogisticRegression router trained on text-only features."""

    def __init__(self) -> None:
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=3000)
        self.scaler = StandardScaler()
        self.models: dict[str, LogisticRegression | float] = {}
        self._is_fitted = False

    def _featurize_fit(self, questions: Sequence[str]):
        texts = [str(q) for q in questions]
        tfidf = self.vectorizer.fit_transform(texts)
        stats = self.scaler.fit_transform(_text_stats(texts))
        return sparse.hstack([tfidf, sparse.csr_matrix(stats)], format="csr")

    def _featurize_transform(self, questions: Sequence[str]):
        texts = [str(q) for q in questions]
        tfidf = self.vectorizer.transform(texts)
        stats = self.scaler.transform(_text_stats(texts))
        return sparse.hstack([tfidf, sparse.csr_matrix(stats)], format="csr")

    def fit(
        self,
        questions: Sequence[str],
        correct_by_tier: Mapping[str, Sequence[int | bool]],
    ) -> "LearnedRouter":
        if len(questions) == 0:
            raise ValueError("Cannot fit LearnedRouter on an empty dataset.")

        X = self._featurize_fit(questions)
        self.models = {}
        for tier in TIER_ORDER:
            y = np.asarray(correct_by_tier[tier], dtype=int)
            unique = np.unique(y)
            if len(unique) < 2:
                self.models[tier] = float(unique[0])
            else:
                clf = LogisticRegression(max_iter=1000, random_state=42)
                clf.fit(X, y)
                self.models[tier] = clf

        self._is_fitted = True
        return self

    def predict_proba(self, question: str) -> dict[str, float]:
        if not self._is_fitted:
            raise RuntimeError("LearnedRouter must be fitted before predict_proba().")
        X = self._featurize_transform([question])
        probs: dict[str, float] = {}
        for tier in TIER_ORDER:
            model = self.models[tier]
            if isinstance(model, float):
                probs[tier] = model
            else:
                probs[tier] = float(model.predict_proba(X)[0, 1])
        return probs

    def save(self, path: str = DEFAULT_ROUTER_PATH) -> None:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: str = DEFAULT_ROUTER_PATH) -> "LearnedRouter":
        with open(path, "rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected LearnedRouter in {path}, got {type(obj).__name__}")
        return obj
