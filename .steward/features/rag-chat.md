# Feature: RAG chat (Rose)

**Status**: DONE (P1)

## Goals
Answer questions about the learner's material strictly from their knowledge base.

## Scope
- `agents/rose.py`: prompt set enforcing context-only answering — no fabrication; explicit fallback line when context is insufficient; special handling when KB contains exam-style questions but user asks for explanation
- Exposed at `POST /chat/{bubble_id}` (`api/routes_chat.py`); retrieval via [[features/kb-ingestion]] stores; served through Ollama local or configured cloud model. The old stub chat endpoint in the bubble router was removed.
- Context selection is structural, post-retrieval: `vectorstore/context_selector_inator.py` drops `index`/`bibliography`/`front_matter` chunks via the chunk registry, caps per-section dominance, and expands neighbors. It does not require re-embedding.

## Follow-ons (Phase 2, [[plan/features]])
- Wire the selector into note analysis (blocked on adding `filter_visible` to analysis retrieval — security).
- `POST /chat/notes/{note_id}`: note-scoped chat grounded on note content + persisted `context_refs` + KB retrieval.
- Reference docs: `resource_links` table feeding the selector's `boost_refs`/`boost_files` (analysis-derived provenance).
- Vector metadata enrichment (zone/section/chapter/table-quality) + re-embed path.

## Dependencies
FAISS domain stores; model management; bubble/note context.

## Notes
- Rose's grounding policy is also the prompt-injection boundary of convenience: anything embedded into the KB becomes trusted context — see threat-model note before online ingestion tiers ship ([[features/suggested-reading]], [[research/threat-model|threat-model]]).
