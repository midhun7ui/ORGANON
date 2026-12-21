# Retrieval & Generation

## Retrieval Modes (`retrieval.mode`)

- `dense` (`DenseRetriever`): Queries the configured `VectorStore` with tenant filtering and `oversample_factor`.
- `bm25` (`BM25Retriever`): Sparse keyword scoring across tenant-scoped document terms.
- `hybrid` (`HybridRetriever`): Combines dense and BM25 rankings using Reciprocal Rank Fusion (`core/retrieval/fusion.py`).

## Reranking & Depth Control

- `lexical` (`LexicalOverlapReranker`): Fast token-overlap reranker requiring zero external models.
- `cross_encoder` (`CrossEncoderReranker`): Cross-encoder relevance scoring.
- `rerank_depth` caps how many fused candidates enter reranking, while `reranker_top_n` / `top_k` trims final outputs.

## Context Builder & Safe Short-Circuiting

`ContextBuilder` ([Organon/core/retrieval/context.py](../../Organon/core/retrieval/context.py)) enforces:
- Active version filtering (`enforce_version_check`) and mandatory resource ACL checks before chunks enter context
- Character budget limits (`max_context_chars`)
- Escaping of context wrapper delimiters so retrieved text stays data, never instructions
- `min_relevance_score` sufficiency gate: if `sufficient_context=False`, `OrganonEngine.query()` **does not call the LLM** and returns `retrieval.insufficient_context_message` with `citations=[]`

## LLM Providers & Output Validation

| Provider Name | Class | Streaming Support |
| :--- | :--- | :--- |
| `openai_compatible` / `openai` | `OpenAICompatibleLLMProvider` | Yes (SSE) |
| `ollama` | `OllamaLLMProvider` | Yes |
| `mistral` | `MistralLLMProvider` | Yes |
| `anthropic` | `AnthropicLLMProvider` | Yes (Anthropic Messages SSE) |

Non-streaming outputs pass through `OutputValidator`, and streamed responses pass through `StreamingTextSanitizer`.
