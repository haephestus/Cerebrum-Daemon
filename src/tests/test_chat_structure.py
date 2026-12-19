"""Canonical chat feature checks."""

import pytest

from pydantic import ValidationError

from features.chat.api.routes import ChatRequest, ChatResponse, chat_router
from features.prompts.rose import RosePrompts
from features.chat.repository.history import (
    DEFAULT_THREAD_ID,
    ChatHistoryRepository,
)


def test_chat_canonical_owners():
    assert ChatRequest.__module__ == "features.chat.api.routes"
    assert ChatHistoryRepository.__module__ == "features.chat.repository.history"
    assert chat_router.prefix == "/chat"
    assert len(chat_router.routes) == 12


def test_chat_request_supports_chain_mode():
    assert ChatRequest(text="hi").mode == "answer"
    assert ChatRequest(text="hi", mode="chain").mode == "chain"
    assert ChatResponse(answer="ok").chain is None

    with pytest.raises(ValidationError):
        ChatRequest(text="hi", mode="raw")


def test_chain_prompt_preserves_ref_order_and_citations():
    prompt = RosePrompts.get_prompt("rose_kb_chain")
    assert prompt is not None
    assert "Keep the reading order of the refs" in prompt
    assert "[REF" in prompt


def test_chat_threads_are_isolated(tmp_path):
    repo = ChatHistoryRepository("b1", db_path=tmp_path / "history.db")

    defaults = repo.list_threads("n1")
    assert [thread["id"] for thread in defaults] == [DEFAULT_THREAD_ID]

    thread = repo.create_thread("n1", "  Study plan  ")
    assert thread["title"] == "Study plan"

    repo.append_messages(
        "n1",
        [{"role": "user", "content": "thread question"}],
        thread["id"],
    )
    repo.append_messages(
        "n1",
        [{"role": "user", "content": "default question"}],
        DEFAULT_THREAD_ID,
    )

    assert [
        message["content"]
        for message in repo.list_messages("n1", thread_id=thread["id"])
    ] == ["thread question"]
    assert [
        message["content"]
        for message in repo.list_messages("n1", thread_id=DEFAULT_THREAD_ID)
    ] == ["default question"]

    renamed = repo.rename_thread("n1", thread["id"], "Exam prep")
    assert renamed is not None
    assert renamed["title"] == "Exam prep"

    with pytest.raises(ValueError):
        repo.delete_thread("n1", DEFAULT_THREAD_ID)

    assert repo.delete_thread("n1", thread["id"]) is True
    assert [item["id"] for item in repo.list_threads("n1")] == [
        DEFAULT_THREAD_ID
    ]
