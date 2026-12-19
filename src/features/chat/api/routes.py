"""Dedicated chat endpoints — grounded RAG over the learner's knowledge base.

Two routes, one pipeline:

- `POST /chat/{bubble_id}`      bubble-wide chat (the original contract).
- `POST /chat/notes/{note_id}`  note-scoped chat: the note's own markdown,
                               the KB chunks its analysis was grounded on,
                               plus normal KB retrieval.

Chat is persisted per bubble (`study_bubbles/<bubble_id>/chat/history.db`)
and partitioned by note id. Inside a note, threads are addressable chat
sessions; `default` is the legacy thread used by the original note/bubble
routes. `history_limit` controls how many prior turns are fed back to the
model; `0` means stateless. When a thread grows past the compaction
thresholds, older turns are summarized into a `chat_compactions` row and the
next answer uses `summary + recent turns` — originals stay in history for the
UI.

The answer is always produced from retrieved context. If retrieval yields
nothing, the endpoint returns the fixed "not enough information" line instead
of asking the model to answer from general knowledge.
"""

import asyncio
import logging
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from langchain_core.documents import Document
from pydantic import BaseModel, Field

from features.prompts.rose import RosePrompts
from features.bubbles.api.routes import _assert_bubble_owner
from cerebrum_core.constants import DEFAULT_EMBED_MODEL
from features.user.service.context import get_current_user_id
from features.user.service.config import ConfigManager
from features.filesystem.paths import CerebrumPaths
from features.ollama_compat.invoker_inator import ollama_chat_text
from features.chat.repository.history import (
    DEFAULT_THREAD_ID,
    ChatHistoryRepository,
)
from features.knowledgebase.repository.file_registry import FileRegisterInator
from database.note_engram_repository import NoteEngramRepository
from features.user.models.config import UserConfig
from features.notes.service.note_util import read_note_context_refs, read_note_markdown
from features.vectorstore.service.context_selector import (
    CHAIN_POLICY,
    CHAT_POLICY,
    ContextSelectorInator,
)
from features.vectorstore.service.retriever import RetrieverInator, build_grounded_context

chat_router = APIRouter(prefix="/chat", tags=["Chat"])

logger = logging.getLogger(__name__)

FALLBACK_ANSWER = "I don't have enough information from the provided knowledge."

DEFAULT_HISTORY_LIMIT = 10
MAX_HISTORY_LIMIT = 50

# Compaction policy. These are deliberately storage-agnostic numbers: the
# route decides when to compact, the repository only records it.
COMPACT_AFTER_MESSAGES = 40
COMPACT_AFTER_CHARS = 24_000
COMPACT_KEEP_RECENT = 10

# A note is the learner's own writing, not a retrieved chunk. Cap how much of
# it is pasted into the prompt so a long note cannot crowd out the KB context.
NOTE_CONTEXT_MAX_CHARS = 12_000

ANSWER_MODE = "answer"
CHAIN_MODE = "chain"
ANSWER_TOP_K = 5
CHAIN_TOP_K = 16


class ChatRequest(BaseModel):
    text: str
    history_limit: int = DEFAULT_HISTORY_LIMIT
    mode: Literal["answer", "chain"] = ANSWER_MODE


class CompactionEvent(BaseModel):
    id: str
    thread_id: str = DEFAULT_THREAD_ID
    from_seq: int
    to_seq: int
    message_count: int
    summary: str
    model: str | None = None
    created_at: str


# CROSS-REPO CONTRACT: the chat response is {answer, sources}. `sources` is
# the same provenance-ref shape note analysis emits (source name plus
# file_fingerprint/chunk_index and page/byte coordinates), so the client can
# open the cited source. The added fields are additive; changing `answer` or
# `sources` breaks the chat UI.
class ChatResponse(BaseModel):
    answer: str
    sources: list[dict] = Field(default_factory=list)
    user_message_id: str | None = None
    message_id: str | None = None
    thread_id: str | None = None
    compaction: CompactionEvent | None = None
    chain: list[dict] | None = None


class ChatThreadCreate(BaseModel):
    title: str | None = None


class ChatThreadRename(BaseModel):
    title: str


class ChatThreadOut(BaseModel):
    id: str
    bubble_id: str
    note_id: str
    title: str
    message_count: int = 0
    created_at: str
    updated_at: str


class ChatMessageOut(BaseModel):
    id: str
    note_id: str
    thread_id: str = DEFAULT_THREAD_ID
    seq: int
    role: str
    kind: str
    content: str
    sources: list[dict] = Field(default_factory=list)
    status: str
    compaction_id: str | None = None
    created_at: str


class ChatHistoryResponse(BaseModel):
    messages: list[ChatMessageOut]
    compactions: list[CompactionEvent]


def _clamp_history_limit(value: int) -> int:
    try:
        return max(0, min(int(value), MAX_HISTORY_LIMIT))
    except (TypeError, ValueError):
        return DEFAULT_HISTORY_LIMIT


def _visible_docs(docs: list, user_id: str) -> list:
    """Drop retrieved chunks the caller may not see.

    Retrieval is KB-wide; access control lives in the file registry. A hit
    with no `file_fingerprint` cannot be access-checked, so it is dropped
    rather than risk leaking a file that lost its provenance — same rule as
    `POST /knowledgebase/search`.
    """
    if not docs:
        return []

    fingerprints = [
        (doc.metadata or {}).get("file_fingerprint") for doc in docs
    ]
    visible = set(
        FileRegisterInator().filter_visible(
            [fp for fp in fingerprints if fp],
            user_id,
            NoteEngramRepository().get_user_org_ids(user_id),
        )
    )
    return [
        doc
        for doc in docs
        if (doc.metadata or {}).get("file_fingerprint") in visible
    ]


def _retrieve_routes(
    processor: RetrieverInator,
    *,
    query_text: str,
    bubble_id: str,
    user_id: str,
) -> list[list]:
    """Translate + retrieve, then drop invisible chunks.

    Returns per-route batches for the selector. Empty means "nothing usable";
    the caller falls back to the fixed answer rather than querying the model
    without context.
    """
    docs = []
    try:
        translation_prompt = RosePrompts.get_prompt("rose_query_translator")
        if not translation_prompt:
            raise RuntimeError("Rose query translator prompt is missing")
        translated = processor.translator_inator(
            translation_prompt, user_query=query_text
        )
        processor.constructor_inator(translated)
        # Wider candidate set: the selector picks the final 5. A narrow k=4
        # leaves the selector nothing to choose between.
        processor.retrieve_inator(k=15, fetch_k=30)
        docs = [doc for batch in processor.subqueries for doc in batch]
    except Exception:
        logger.exception(
            "Chat translation/retrieval failed for bubble %s; "
            "falling back to direct KB search",
            bubble_id,
        )

    # Fallback: raw-query search across existing collections. No LLM call, so
    # a translation failure or an off-vocabulary domain/subject doesn't take
    # chat down entirely.
    if not docs:
        docs = processor.retrieve_direct_inator(query_text, k=25)

    visible_docs = _visible_docs(docs, user_id)
    if not visible_docs:
        logger.info("No visible KB docs for chat in bubble %s", bubble_id)
        return []

    # Preserve per-route grouping for round-robin selection while dropping
    # docs the caller can't see. `subqueries` is empty on the direct fallback.
    visible_ids = {id(doc) for doc in visible_docs}
    routes = [
        [doc for doc in batch if id(doc) in visible_ids]
        for batch in processor.subqueries
    ]
    return [batch for batch in routes if batch] or [visible_docs]


def _note_sources(
    note: dict, processor: RetrieverInator
) -> list[Document]:
    """The note itself plus the KB chunks its analysis was grounded on.

    `read_note_context_refs` returns the retrieval context persisted by the
    analysis pass. Resolving those refs back to chunks is what makes
    note-scoped chat grounded in *this* note's sources rather than a fresh
    similarity search that may drift.
    """
    bubble_id = note["bubble_id"]
    note_id = note["id"]
    notes_dir = CerebrumPaths().note_root_dir(bubble_id)
    filename = f"{note_id}.json"

    docs: list[Document] = []
    markdown = read_note_markdown(notes_dir, filename)
    if markdown:
        docs.append(
            Document(
                page_content=markdown[:NOTE_CONTEXT_MAX_CHARS],
                metadata={
                    "kind": "note",
                    "note_id": note_id,
                    "original_name": note.get("topic") or "Your note",
                },
            )
        )

    refs = [
        (ref["file_fingerprint"], ref["chunk_index"])
        for ref in read_note_context_refs(notes_dir, filename)
        if ref.get("file_fingerprint") and ref.get("chunk_index") is not None
    ]
    resolved = processor.resolve_refs(refs)
    for key in refs:
        doc = resolved.get(key)
        if doc is not None:
            docs.append(doc)
    return docs


def _build_llm_history(
    messages: list[dict], compaction: dict | None
) -> list[dict]:
    """Prior turns for the model, with the compaction summary in front."""
    history: list[dict] = []
    if compaction:
        history.append(
            {
                "role": "system",
                "content": (
                    "Summary of earlier conversation:\n"
                    f"{compaction['summary']}"
                ),
            }
        )
    history.extend(
        {"role": message["role"], "content": message["content"]}
        for message in messages
    )
    return history


def _maybe_compact(
    repo: ChatHistoryRepository,
    note_id: str | None,
    config: UserConfig,
    thread_id: str = DEFAULT_THREAD_ID,
) -> dict | None:
    """Summarize older turns once the thread crosses the threshold.

    Runs after the answer is persisted. Keeping the most recent turns out of
    the summary means the model always sees the immediate exchange verbatim.
    Failure is non-fatal: the next request retries.
    """
    pending = repo.uncompacted_messages(note_id, thread_id)
    if not pending:
        return None

    char_count = sum(len(message["content"]) for message in pending)
    if (
        len(pending) < COMPACT_AFTER_MESSAGES
        and char_count < COMPACT_AFTER_CHARS
    ):
        return None

    keep = min(COMPACT_KEEP_RECENT, len(pending) - 1)
    to_compact = pending[:-keep] if keep > 0 else pending
    if not to_compact:
        return None

    prompt = RosePrompts.get_prompt("rose_compaction")
    if not prompt:
        logger.warning("Rose compaction prompt is missing; skipping compaction")
        return None

    transcript = "\n\n".join(
        f"{message['role'].upper()}: {message['content']}"
        for message in to_compact
    )
    try:
        summary = ollama_chat_text(
            prompt.format(transcript=transcript),
            config=config,
            temperature=0.1,
        )
    except Exception:
        logger.exception(
            "Chat compaction failed for bubble %s note %r",
            repo.bubble_id,
            note_id,
        )
        return None

    return repo.record_compaction(
        note_id,
        to_compact,
        summary,
        thread_id=thread_id,
        model=getattr(config.models, "chat_model", None),
    )


def _chat_answer(
    *,
    bubble_id: str,
    query_text: str,
    user_id: str,
    config: UserConfig,
    note: dict | None = None,
    history_limit: int = DEFAULT_HISTORY_LIMIT,
    thread_id: str = DEFAULT_THREAD_ID,
    mode: str = ANSWER_MODE,
) -> dict:
    """Synchronous chat pipeline.

    Runs in a worker thread from the route: query translation, FAISS
    retrieval and the Ollama call are all blocking.
    """
    repo = ChatHistoryRepository(bubble_id)
    note_id = note["id"] if note else None
    limit = _clamp_history_limit(history_limit)
    prior_messages, compaction = repo.context_window(note_id, limit, thread_id)

    archives_root = CerebrumPaths().kb_archives_path()
    embedding_model = config.models.embedding_model or DEFAULT_EMBED_MODEL

    is_chain = mode == CHAIN_MODE
    if is_chain:
        top_k = CHAIN_TOP_K
        policy = CHAIN_POLICY
        prompt_name = "rose_kb_chain"
    else:
        top_k = ANSWER_TOP_K
        policy = CHAT_POLICY
        prompt_name = "rose_answer"

    answer_prompt = RosePrompts.get_prompt(prompt_name)
    if not answer_prompt:
        raise RuntimeError(f"Rose {prompt_name} prompt is missing")

    processor = RetrieverInator(
        archives_root=str(archives_root),
        embedding_model=embedding_model,
    )

    routes = _retrieve_routes(
        processor,
        query_text=query_text,
        bubble_id=bubble_id,
        user_id=user_id,
    )

    selected_kb = []
    if routes:
        selector = ContextSelectorInator()
        if is_chain:
            selected_kb = selector.select_chain(
                routes,
                query_text=query_text,
                top_k=top_k,
                policy=policy,
                resolve_neighbor=processor.resolve_neighbor,
            )
        else:
            selected_kb = selector.select(
                routes,
                query_text=query_text,
                top_k=top_k,
                policy=policy,
                resolve_neighbor=processor.resolve_neighbor,
            )

    # Note-scoped chat puts the learner's own note (and the chunks its
    # analysis used) in front of the freshly retrieved KB context.
    note_docs = _note_sources(note, processor) if note else []
    selected = note_docs + selected_kb
    chain_entries: list[dict] | None = None

    if not selected:
        answer = FALLBACK_ANSWER
        sources: list[dict] = []
    else:
        context, sources = build_grounded_context(
            selected, top_k=len(selected)
        )
        if not context.strip():
            logger.info(
                "No usable context for chat in bubble %s note %r",
                bubble_id,
                note_id,
            )
            answer = FALLBACK_ANSWER
            sources = []
        else:
            filled_answer = answer_prompt.format(
                question=query_text, context=context
            )
            answer = ollama_chat_text(
                filled_answer,
                config=config,
                history=_build_llm_history(prior_messages, compaction),
            )
            if note:
                # New route, new discriminator: every source says whether it
                # came from the note or the KB.
                for ref in sources:
                    ref.setdefault("kind", "kb")

        if is_chain and sources:
            chain_entries = [
                {
                    key: ref[key]
                    for key in (
                        "ref",
                        "source",
                        "snippet",
                        "file_fingerprint",
                        "chunk_index",
                        "pdf_page_start",
                        "pdf_page_end",
                        "byte_start",
                        "byte_end",
                        "kind",
                    )
                    if key in ref
                }
                for ref in sources
            ]

    persisted = repo.append_messages(
        note_id,
        [
            {"role": "user", "content": query_text},
            {"role": "assistant", "content": answer, "sources": sources},
        ],
        thread_id,
    )
    user_message, assistant_message = persisted[0], persisted[1]
    compaction_event = _maybe_compact(repo, note_id, config, thread_id)

    return {
        "answer": answer,
        "sources": sources,
        "user_message_id": user_message["id"],
        "message_id": assistant_message["id"],
        "thread_id": thread_id,
        "compaction": compaction_event,
        "chain": chain_entries,
    }


def _resolve_note(note_id: str, user_id: str) -> dict:
    """Resolve a note id to its bubble, enforcing ownership.

    The note registry is the authority: it maps the globally unique note id
    to its bubble and owner. A missing note and someone else's note both 404
    so existence isn't leaked.
    """
    note = NoteEngramRepository().get_note(note_id)
    if (
        not note
        or note.get("user_id") != user_id
        or not note.get("bubble_id")
    ):
        raise HTTPException(status_code=404, detail="Note not found")
    _assert_bubble_owner(note["bubble_id"], user_id)
    return note


def _history_payload(
    repo: ChatHistoryRepository,
    note_id: str | None,
    *,
    thread_id: str = DEFAULT_THREAD_ID,
    limit: int,
    before_seq: int | None,
) -> dict:
    limit = max(1, min(int(limit), 500))
    repo.ensure_thread(note_id, thread_id)
    messages = repo.list_messages(
        note_id,
        thread_id=thread_id,
        limit=limit,
        before_seq=before_seq,
    )
    return {
        "messages": messages,
        "compactions": repo.list_compactions(note_id, thread_id),
    }


def _resolve_note_thread(note: dict, thread_id: str) -> dict:
    """Load a thread and verify it belongs to this note."""
    repo = ChatHistoryRepository(note["bubble_id"])
    thread = repo.get_thread(note["id"], thread_id)
    if not thread or thread.get("note_id") != note["id"]:
        raise HTTPException(status_code=404, detail="Chat thread not found")
    return thread


def _thread_out(thread: dict) -> dict:
    return {
        "id": thread["id"],
        "bubble_id": thread["bubble_id"],
        "note_id": thread["note_id"],
        "title": thread["title"],
        "message_count": int(thread.get("message_count") or 0),
        "created_at": thread["created_at"],
        "updated_at": thread["updated_at"],
    }


@chat_router.post("/notes/{note_id}", response_model=ChatResponse)
async def chat_in_note(
    note_id: str,
    body: ChatRequest,
    user_id: str = Depends(get_current_user_id),
):
    """Ask a question grounded in the note and its analysed sources."""
    note = _resolve_note(note_id, user_id)
    config = ConfigManager().load_config()

    try:
        return await asyncio.to_thread(
            _chat_answer,
            bubble_id=note["bubble_id"],
            query_text=body.text,
            user_id=user_id,
            config=config,
            note=note,
            history_limit=body.history_limit,
            mode=body.mode,
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Note chat failed for note %s", note_id)
        raise HTTPException(
            status_code=502, detail=f"Chat failed: {e}"
        ) from e


@chat_router.get(
    "/notes/{note_id}/history", response_model=ChatHistoryResponse
)
async def get_note_history(
    note_id: str,
    limit: int = Query(200),
    before_seq: int | None = Query(None),
    user_id: str = Depends(get_current_user_id),
):
    note = _resolve_note(note_id, user_id)
    repo = ChatHistoryRepository(note["bubble_id"])
    return _history_payload(
        repo, note_id, limit=limit, before_seq=before_seq
    )


@chat_router.delete("/notes/{note_id}/history")
async def clear_note_history(
    note_id: str,
    user_id: str = Depends(get_current_user_id),
):
    note = _resolve_note(note_id, user_id)
    deleted = ChatHistoryRepository(note["bubble_id"]).clear(note_id)
    return {"deleted": deleted}


@chat_router.post("/notes/{note_id}/threads", response_model=ChatThreadOut)
async def create_note_chat_thread(
    note_id: str,
    body: ChatThreadCreate,
    user_id: str = Depends(get_current_user_id),
):
    """Create a named chat thread inside one note."""
    note = _resolve_note(note_id, user_id)
    thread = ChatHistoryRepository(note["bubble_id"]).create_thread(
        note_id, body.title
    )
    return _thread_out(thread)


@chat_router.get("/notes/{note_id}/threads", response_model=list[ChatThreadOut])
async def list_note_chat_threads(
    note_id: str,
    user_id: str = Depends(get_current_user_id),
):
    note = _resolve_note(note_id, user_id)
    threads = ChatHistoryRepository(note["bubble_id"]).list_threads(note_id)
    return [_thread_out(thread) for thread in threads]


@chat_router.patch(
    "/notes/{note_id}/threads/{thread_id}", response_model=ChatThreadOut
)
async def rename_note_chat_thread(
    note_id: str,
    thread_id: str,
    body: ChatThreadRename,
    user_id: str = Depends(get_current_user_id),
):
    note = _resolve_note(note_id, user_id)
    repo = ChatHistoryRepository(note["bubble_id"])
    _resolve_note_thread(note, thread_id)
    try:
        thread = repo.rename_thread(note_id, thread_id, body.title)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    if not thread:
        raise HTTPException(status_code=404, detail="Chat thread not found")
    thread.setdefault("message_count", repo.message_count(note_id, thread_id))
    return _thread_out(thread)


@chat_router.delete("/notes/{note_id}/threads/{thread_id}")
async def delete_note_chat_thread(
    note_id: str,
    thread_id: str,
    user_id: str = Depends(get_current_user_id),
):
    note = _resolve_note(note_id, user_id)
    repo = ChatHistoryRepository(note["bubble_id"])
    _resolve_note_thread(note, thread_id)
    try:
        deleted = repo.delete_thread(note_id, thread_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    if not deleted:
        raise HTTPException(status_code=404, detail="Chat thread not found")
    return {"deleted": deleted}


@chat_router.post(
    "/notes/{note_id}/threads/{thread_id}", response_model=ChatResponse
)
async def chat_in_note_thread(
    note_id: str,
    thread_id: str,
    body: ChatRequest,
    user_id: str = Depends(get_current_user_id),
):
    """Ask a question in one named note thread."""
    note = _resolve_note(note_id, user_id)
    _resolve_note_thread(note, thread_id)
    config = ConfigManager().load_config()

    try:
        return await asyncio.to_thread(
            _chat_answer,
            bubble_id=note["bubble_id"],
            query_text=body.text,
            user_id=user_id,
            config=config,
            note=note,
            history_limit=body.history_limit,
            mode=body.mode,
            thread_id=thread_id,
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Threaded note chat failed for %s", thread_id)
        raise HTTPException(
            status_code=502, detail=f"Chat failed: {e}"
        ) from e


@chat_router.get(
    "/notes/{note_id}/threads/{thread_id}/history",
    response_model=ChatHistoryResponse,
)
async def get_note_thread_history(
    note_id: str,
    thread_id: str,
    limit: int = Query(200),
    before_seq: int | None = Query(None),
    user_id: str = Depends(get_current_user_id),
):
    note = _resolve_note(note_id, user_id)
    _resolve_note_thread(note, thread_id)
    repo = ChatHistoryRepository(note["bubble_id"])
    return _history_payload(
        repo,
        note_id,
        thread_id=thread_id,
        limit=limit,
        before_seq=before_seq,
    )


@chat_router.post("/{bubble_id}", response_model=ChatResponse)
async def chat_in_bubble(
    bubble_id: str,
    body: ChatRequest,
    user_id: str = Depends(get_current_user_id),
):
    """Ask a question grounded in the bubble owner's knowledge base.

    Bubble ownership is checked before any retrieval happens; a bubble that
    isn't yours returns 404 rather than 403 so its existence isn't leaked.
    """
    _assert_bubble_owner(bubble_id, user_id)
    config = ConfigManager().load_config()

    try:
        return await asyncio.to_thread(
            _chat_answer,
            bubble_id=bubble_id,
            query_text=body.text,
            user_id=user_id,
            config=config,
            note=None,
            history_limit=body.history_limit,
            mode=body.mode,
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Chat failed for bubble %s", bubble_id)
        raise HTTPException(
            status_code=502, detail=f"Chat failed: {e}"
        ) from e


@chat_router.get(
    "/{bubble_id}/history", response_model=ChatHistoryResponse
)
async def get_bubble_history(
    bubble_id: str,
    note_id: str | None = Query(None),
    limit: int = Query(200),
    before_seq: int | None = Query(None),
    user_id: str = Depends(get_current_user_id),
):
    """Transcript for a bubble, optionally narrowed to one note's thread."""
    _assert_bubble_owner(bubble_id, user_id)
    repo = ChatHistoryRepository(bubble_id)
    return _history_payload(
        repo, note_id, limit=limit, before_seq=before_seq
    )


@chat_router.delete("/{bubble_id}/history")
async def clear_bubble_history(
    bubble_id: str,
    note_id: str | None = Query(None),
    user_id: str = Depends(get_current_user_id),
):
    _assert_bubble_owner(bubble_id, user_id)
    deleted = ChatHistoryRepository(bubble_id).clear(note_id)
    return {"deleted": deleted}
