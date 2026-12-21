"""
ORGANON - Built-in RAG Evaluators

Measures retrieval relevance, answer groundedness, and citation accuracy.
"""

import re
from collections.abc import Sequence

from core.evaluation.base import Evaluator
from core.evaluation.models import EvaluationCase, EvaluationReport, MetricScore
from core.exceptions import ConfigurationError
from core.generation.models import QueryResult


class RetrievalRelevanceEvaluator(Evaluator):
    """Evaluates retrieval scores and optional recall against expected document IDs."""

    name = "retrieval_relevance"

    def __init__(self, min_score: float = 0.5) -> None:
        if isinstance(min_score, bool) or not isinstance(min_score, (int, float)) or not 0.0 <= float(min_score) <= 1.0:
            raise ConfigurationError("min_score must be between 0.0 and 1.0.")
        self.min_score = float(min_score)

    def evaluate(self, case: EvaluationCase) -> MetricScore:
        if not case.retrieved_chunks:
            return MetricScore(
                name=self.name,
                score=0.0,
                passed=False,
                details="No retrieved chunks to evaluate.",
            )

        scores = [min(1.0, max(0.0, float(chunk.score))) for chunk in case.retrieved_chunks]
        mean_score = sum(scores) / len(scores)

        if case.expected_document_ids:
            retrieved_doc_ids = {
                str(chunk.metadata.get("document_id") or chunk.id)
                for chunk in case.retrieved_chunks
            }
            expected = set(case.expected_document_ids)
            recall = len(retrieved_doc_ids & expected) / len(expected)
            final_score = round((0.5 * mean_score) + (0.5 * recall), 4)
            details = f"mean_score={mean_score:.3f}, recall={recall:.3f}"
        else:
            final_score = round(mean_score, 4)
            details = f"mean_score={mean_score:.3f}"

        return MetricScore(
            name=self.name,
            score=final_score,
            passed=final_score >= self.min_score,
            details=details,
        )


class GroundednessEvaluator(Evaluator):
    """Measures how well the generated answer's claims overlap retrieved context."""

    name = "groundedness"
    _WORD_RE = re.compile(r"[A-Za-z0-9_]+")
    _STOPWORDS = frozenset(
        {
            "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
            "has", "he", "in", "is", "it", "its", "of", "on", "that", "the",
            "to", "was", "were", "will", "with",
        }
    )

    def __init__(self, min_score: float = 0.4) -> None:
        if isinstance(min_score, bool) or not isinstance(min_score, (int, float)) or not 0.0 <= float(min_score) <= 1.0:
            raise ConfigurationError("min_score must be between 0.0 and 1.0.")
        self.min_score = float(min_score)

    @classmethod
    def _content_tokens(cls, text: str) -> set[str]:
        cleaned = re.sub(r"\[\d+\]", " ", text.lower())
        return {
            token
            for token in cls._WORD_RE.findall(cleaned)
            if len(token) > 1 and token not in cls._STOPWORDS
        }

    def evaluate(self, case: EvaluationCase) -> MetricScore:
        if not case.answer.strip() or not case.retrieved_chunks:
            return MetricScore(
                name=self.name,
                score=0.0,
                passed=False,
                details="Missing answer or retrieved context.",
            )

        answer_tokens = self._content_tokens(case.answer)
        if not answer_tokens:
            return MetricScore(
                name=self.name,
                score=0.0,
                passed=False,
                details="Answer contains no content tokens.",
            )

        context_tokens: set[str] = set()
        for chunk in case.retrieved_chunks:
            context_tokens.update(self._content_tokens(chunk.document))

        grounded_tokens = answer_tokens & context_tokens
        score = round(len(grounded_tokens) / len(answer_tokens), 4)
        return MetricScore(
            name=self.name,
            score=score,
            passed=score >= self.min_score,
            details=f"{len(grounded_tokens)}/{len(answer_tokens)} content tokens grounded.",
        )


class CitationValidationEvaluator(Evaluator):
    """Verifies inline [index] citations match valid retrieved source citations."""

    name = "citation_accuracy"
    _CITATION_RE = re.compile(r"\[(\d+)\]")

    def __init__(self, min_score: float = 0.8) -> None:
        if isinstance(min_score, bool) or not isinstance(min_score, (int, float)) or not 0.0 <= float(min_score) <= 1.0:
            raise ConfigurationError("min_score must be between 0.0 and 1.0.")
        self.min_score = float(min_score)

    def evaluate(self, case: EvaluationCase) -> MetricScore:
        valid_indices = {c.index for c in case.citations}
        found = [int(m) for m in self._CITATION_RE.findall(case.answer)]

        if not found:
            score = 0.0 if case.citations else 1.0
            return MetricScore(
                name=self.name,
                score=score,
                passed=score >= self.min_score,
                details="No inline citations found in answer.",
            )

        valid_refs = [idx for idx in found if idx in valid_indices]
        score = round(len(valid_refs) / len(found), 4)
        return MetricScore(
            name=self.name,
            score=score,
            passed=score >= self.min_score,
            details=f"{len(valid_refs)}/{len(found)} inline citations valid.",
        )


class EvaluationSuite:
    """Runs multiple evaluators over an EvaluationCase or QueryResult."""

    def __init__(self, evaluators: Sequence[Evaluator] | None = None) -> None:
        self.evaluators: tuple[Evaluator, ...] = (
            tuple(evaluators)
            if evaluators is not None
            else (
                RetrievalRelevanceEvaluator(),
                GroundednessEvaluator(),
                CitationValidationEvaluator(),
            )
        )

    def evaluate(self, case: EvaluationCase) -> EvaluationReport:
        """Execute all evaluators and return an aggregated EvaluationReport."""

        if not self.evaluators:
            return EvaluationReport(overall_score=0.0, metrics=[], passed=False)

        metrics = [evaluator.evaluate(case) for evaluator in self.evaluators]
        overall = round(sum(m.score for m in metrics) / len(metrics), 4)
        passed = all(m.passed for m in metrics)

        return EvaluationReport(
            overall_score=overall,
            metrics=metrics,
            passed=passed,
        )

    def evaluate_query_result(
        self,
        query: str,
        result: QueryResult,
        *,
        expected_answer: str | None = None,
        expected_document_ids: tuple[str, ...] = (),
    ) -> EvaluationReport:
        """Convenience helper to evaluate an OrganonEngine QueryResult."""

        case = EvaluationCase(
            query=query,
            answer=result.answer,
            retrieved_chunks=list(result.retrieved_chunks),
            citations=list(result.citations),
            expected_answer=expected_answer,
            expected_document_ids=expected_document_ids,
        )
        return self.evaluate(case)
