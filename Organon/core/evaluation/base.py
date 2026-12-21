"""
ORGANON - Evaluator Interface

Defines the abstract contract for RAG quality evaluators.
"""

from abc import ABC, abstractmethod

from core.evaluation.models import EvaluationCase, MetricScore


class Evaluator(ABC):
    """Abstract base class for ORGANON RAG quality evaluators."""

    name: str = "base"

    @abstractmethod
    def evaluate(self, case: EvaluationCase) -> MetricScore:
        """Score an EvaluationCase between 0.0 and 1.0."""
        pass
