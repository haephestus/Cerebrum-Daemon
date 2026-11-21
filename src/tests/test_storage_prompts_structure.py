"""Canonical storage and prompts feature checks."""

from features.prompts.rose import RosePrompts
from features.storage.cloud_storage import CloudNoteStore, get_object_store


def test_storage_and_prompts_canonical_owners():
    assert RosePrompts.__module__ == "features.prompts.rose"
    assert CloudNoteStore.__module__ == "features.storage.cloud_storage"
    assert get_object_store.__module__ == "features.storage.cloud_storage"
