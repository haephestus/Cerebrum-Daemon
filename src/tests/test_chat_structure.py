"""Canonical chat feature checks."""

from features.chat.api.routes import ChatRequest, chat_router
from features.chat.repository.history import ChatHistoryRepository


def test_chat_canonical_owners():
    assert ChatRequest.__module__ == "features.chat.api.routes"
    assert ChatHistoryRepository.__module__ == "features.chat.repository.history"
    assert chat_router.prefix == "/chat"
    assert len(chat_router.routes) == 6
