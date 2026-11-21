"""Canonical notes feature checks."""

from features.notes.repository.migrate_add_note_owner import migrate
from features.notes.repository.note_chunk_registry import NoteChunkRegisterInator
from features.notes.repository.resync_inator import resync
from features.notes.service.block_chunker import Block
from features.notes.service.chunking_queue import SingleWorkerQueue
from features.notes.service.markdown_handler import MarkdownChunker
from features.notes.service.note_util import NoteChunkerInator


def test_notes_canonical_owners():
    for obj, owner in (
        (Block, "features.notes.service.block_chunker"),
        (SingleWorkerQueue, "features.notes.service.chunking_queue"),
        (MarkdownChunker, "features.notes.service.markdown_handler"),
        (NoteChunkerInator, "features.notes.service.note_util"),
        (NoteChunkRegisterInator, "features.notes.repository.note_chunk_registry"),
        (migrate, "features.notes.repository.migrate_add_note_owner"),
        (resync, "features.notes.repository.resync_inator"),
    ):
        assert obj.__module__ == owner
