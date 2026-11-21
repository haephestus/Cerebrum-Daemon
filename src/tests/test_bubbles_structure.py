"""Canonical bubbles feature API checks."""

from features.bubbles.api.routes import RenamePayload, bubble_router


def test_bubbles_canonical_owners():
    assert RenamePayload.__module__ == "features.bubbles.api.routes"
    assert bubble_router.prefix == "/bubbles"
    assert len(bubble_router.routes) == 14
