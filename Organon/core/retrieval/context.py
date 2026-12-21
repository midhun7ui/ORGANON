"""
ORGANON - Context Builder & Relevance Evaluation

Constructs prompt-ready untrusted context with source citations and sufficiency checks.
"""

import re
from collections.abc import Sequence
from html import escape

from core.exceptions import ConfigurationError
from core.retrieval.models import BuiltContext, Citation
from core.vectorstores.base import VectorSearchResult


class ContextBuilder:
    """Evaluates retrieval sufficiency and formats cited LLM context."""

    _TAG_BREAKOUT_RE = re.compile(r"<(/?)retrieved_context\b", re.IGNORECASE)

    def __init__(
        self,
        max_context_chars: int = 8000,
        min_relevance_score: float = 0.0,
        min_results: int = 1,
    ) -> None:
        if (
            isinstance(max_context_chars, bool)
            or not isinstance(max_context_chars, int)
            or max_context_chars <= 0
        ):
            raise ConfigurationError("max_context_chars must be a positive integer.")
        if (
            isinstance(min_relevance_score, bool)
            or not isinstance(min_relevance_score, (int, float))
        ):
            raise ConfigurationError("min_relevance_score must be a number.")
        if (
            isinstance(min_results, bool)
            or not isinstance(min_results, int)
            or min_results <= 0
        ):
            raise ConfigurationError("min_results must be a positive integer.")

        self.max_context_chars = max_context_chars
        self.min_relevance_score = float(min_relevance_score)
        self.min_results = min_results

    @staticmethod
    def _resolve_document_id(result: VectorSearchResult) -> str:
        doc_id = result.metadata.get("document_id")
        if isinstance(doc_id, str) and doc_id.strip():
            return doc_id
        return result.id

    def build(self, results: Sequence[VectorSearchResult]) -> BuiltContext:
        """Build context with relevance evaluation, deduplication, and citations."""

        if not results:
            return BuiltContext(
                context_text="",
                citations=[],
                used_results=[],
                dropped_count=0,
                sufficient_context=False,
                top_score=0.0,
                insufficiency_reason="No relevant documents were retrieved.",
            )

        sorted_results = sorted(results, key=lambda item: item.score, reverse=True)
        top_score = float(sorted_results[0].score)

        relevant_results = [
            item for item in sorted_results if float(item.score) >= self.min_relevance_score
        ]

        if len(relevant_results) < self.min_results:
            return BuiltContext(
                context_text="",
                citations=[],
                used_results=[],
                dropped_count=len(sorted_results),
                sufficient_context=False,
                top_score=top_score,
                insufficiency_reason=(
                    f"Retrieved context did not meet relevance threshold "
                    f"({top_score:.4f} < {self.min_relevance_score:.4f})."
                ),
            )

        seen_texts: set[str] = set()
        blocks: list[str] = []
        citations: list[Citation] = []
        used_results: list[VectorSearchResult] = []
        current_chars = 0
        dropped_count = len(sorted_results) - len(relevant_results)

        for item in relevant_results:
            normalized = " ".join(item.document.split())
            if not normalized or normalized in seen_texts:
                dropped_count += 1
                continue

            citation_index = len(citations) + 1
            document_id = self._resolve_document_id(item)
            version_id = item.metadata.get("version_id")
            chunk_index = item.metadata.get("chunk_index")
            source = item.metadata.get("source")
            section_title = item.metadata.get("section_title")

            attrs = [
                f'index="{citation_index}"',
                f'document_id="{escape(str(document_id), quote=True)}"',
            ]
            if isinstance(source, str) and source.strip():
                attrs.append(f'source="{escape(source, quote=True)}"')
            if isinstance(section_title, str) and section_title.strip():
                attrs.append(f'section="{escape(section_title, quote=True)}"')

            safe_body = self._TAG_BREAKOUT_RE.sub(
                r"&lt;\1retrieved_context",
                item.document.strip(),
            )
            block = (
                f"[{citation_index}] <retrieved_context {' '.join(attrs)}>\n"
                f"{safe_body}\n"
                f"</retrieved_context>"
            )

            separator_len = 2 if blocks else 0
            if current_chars + separator_len + len(block) > self.max_context_chars:
                dropped_count += 1
                continue

            seen_texts.add(normalized)
            blocks.append(block)
            current_chars += separator_len + len(block)
            used_results.append(item)
            citations.append(
                Citation(
                    index=citation_index,
                    document_id=document_id,
                    score=float(item.score),
                    version_id=str(version_id) if version_id is not None else None,
                    chunk_index=int(chunk_index)
                    if isinstance(chunk_index, int) and not isinstance(chunk_index, bool)
                    else None,
                    source=str(source) if source is not None else None,
                    section_title=str(section_title) if section_title is not None else None,
                )
            )

        if not used_results:
            return BuiltContext(
                context_text="",
                citations=[],
                used_results=[],
                dropped_count=len(sorted_results),
                sufficient_context=False,
                top_score=top_score,
                insufficiency_reason="Retrieved chunks exceeded max_context_chars budget.",
            )

        return BuiltContext(
            context_text="\n\n".join(blocks),
            citations=citations,
            used_results=used_results,
            dropped_count=dropped_count,
            sufficient_context=True,
            top_score=top_score,
            insufficiency_reason=None,
        )
