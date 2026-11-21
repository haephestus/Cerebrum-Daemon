"""Canonical sync feature checks."""

from features.sync.api.routes import router_sync
from features.sync.repository.store import SyncStoreInator
from features.sync.service.merge import merge_note
from features.sync.service.push import sync_push_note


def test_sync_canonical_owners():
    assert SyncStoreInator.__module__ == "features.sync.repository.store"
    assert merge_note.__module__ == "features.sync.service.merge"
    assert sync_push_note.__module__ == "features.sync.service.push"
    assert router_sync.prefix == "/sync"
