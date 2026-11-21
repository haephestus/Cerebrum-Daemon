"""Note and page storage DTOs — the on-disk shape of notes."""

from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field, computed_field, field_validator, model_validator


#############################################################################
#                                                                           #
#                          MODELS FOR NOTES                                 #
#                                                                           #
############################################################################


class ContentDiff(BaseModel):
    version: float
    ts: datetime
    ops: list[dict]


class InkDiffOp(str, Enum):
    ADD = "add"
    REMOVE = "remove"
    MODIFY = "modify"


class InkDiff(BaseModel):
    version: float
    ts: datetime
    ops: list[dict]


class PageHistory(BaseModel):
    """A page's diff journals — the on-disk `history.json` sidecar."""

    content: list[ContentDiff] = Field(default_factory=list)
    ink: list[InkDiff] = Field(default_factory=list)


class PageManifest(BaseModel):
    """The page folder's `manifest.json`: identity + per-page versioning + sync
    clocks. A page is the unit of sync/merge (gap 1): `version_vector` is the
    page's per-replica logical clocks; ink is additive (stroke-id union) so it
    rarely conflicts."""

    page_id: str = ""
    page_index: int = 0
    content_hash: str = ""
    content_version: float = 0
    ink_hash: str = ""
    ink_version: float = 0
    version_vector: dict[str, int] = Field(default_factory=dict)
    last_modified: datetime = Field(default_factory=lambda: datetime.now())


# The in-memory view of a page FOLDER (analysis, content, history, ink, manifest).
# Kept flat (`document` dict, `ink` list) so the merge engine and chunker address
# it directly; `analysis.json` stays a pure sidecar (write/read_page_analysis) and
# is NOT loaded here — it's large and only the analysis routes need it.
class Page(BaseModel):
    """One page of a note: an AppFlowy document subtree + its ink + history +
    manifest. Pages are the hard boundary above chunks (page > chunk > block),
    the unit of per-page analysis, and the unit of offline-sync merge."""

    # Stable identity assigned by the front end and stored in the page manifest;
    # it is ALSO the page's folder name (folders are never renamed — order lives
    # in the note manifest's page_order map, so reorder/delete don't touch it).
    page_id: str
    # Display order. Mirrored into the note manifest's page_order hashtable.
    page_index: int = 0
    document: dict = Field(default_factory=dict)
    ink: list[dict] = Field(default_factory=list)
    history: PageHistory = Field(default_factory=PageHistory)
    metadata: PageManifest = Field(default_factory=PageManifest)

    @field_validator("page_id", mode="before")
    @classmethod
    def _page_id_none_to_empty(cls, v):
        return "" if v is None else v

    @field_validator("page_index", mode="before")
    @classmethod
    def _page_index_none_to_zero(cls, v):
        return 0 if v is None else v

    @field_validator("document", mode="before")
    @classmethod
    def _document_none_to_empty(cls, v):
        return {} if v is None else v

    @field_validator("ink", mode="before")
    @classmethod
    def _ink_none_to_empty(cls, v):
        if v is None:
            return []
        if isinstance(v, dict):
            # Legacy/client-variant: ink may arrive as {page_id: [strokes]} (or a
            # page_id-keyed map) instead of the expected per-page list[dict].
            # Flatten to a list so saves don't 422; preserve stroke maps when possible.
            strokes: list = []
            for val in v.values():
                if isinstance(val, list):
                    strokes.extend([s for s in val if isinstance(s, dict)])
                elif isinstance(val, dict):
                    strokes.append(val)
            return strokes
        return v

    @field_validator("history", mode="before")
    @classmethod
    def _history_none_to_default(cls, v):
        return {} if v is None else v

    @field_validator("metadata", mode="before")
    @classmethod
    def _metadata_none_to_default(cls, v):
        return {} if v is None else v


class NoteManifest(BaseModel):
    """The note folder's top-level `manifest.json`: note identity, the
    note-level analysis overview + note-level version (the overview cache keys
    off `content_version`), the sync clock, and `page_order` — a page_id→index
    hashtable that carries display order WITHOUT encoding it in folder names."""

    title: str = ""
    note_id: str = ""
    bubble_id: str = ""
    analyse_note: bool = True
    content_hash: str = ""
    content_version: float = 0
    ink_hash: str = ""
    ink_version: float = 0
    # Sync-ready (gap 1): per-replica logical clocks {replica_id: counter}. A
    # writer bumps only its own slot; the merge engine compares vectors to tell
    # "newer" from "concurrent".
    version_vector: dict[str, int] = Field(default_factory=dict)
    last_modified: datetime = Field(default_factory=lambda: datetime.now())
    # Note-level analysis overview (set by write_note_overview); preserved across
    # plain saves since it's not part of what a writer sends.
    overview: dict = Field(default_factory=dict)
    # page_id -> display index. The single source of truth for page order.
    page_order: dict[str, int] = Field(default_factory=dict)

    @field_validator("overview", mode="before")
    @classmethod
    def _overview_none_to_empty(cls, v):
        return {} if v is None else v


# WARN: this is the note storage model — pages are disk-truth, everything else
# derives from them. `manifest` mirrors the note folder's manifest.json.
class Note(BaseModel):
    manifest: NoteManifest = Field(default_factory=NoteManifest)
    pages: list[Page] = Field(default_factory=list)

    # Note-level scalars surfaced at the TOP LEVEL of the serialized note (not
    # just under `manifest`) — `computed_field` so they appear in responses. This
    # keeps clients that read `note.title` / `note.version` working while
    # `manifest`/`pages` carry the structured truth. In-app these also keep the
    # many `note.note_id` / `note.title` reads as one-liners; writes go through
    # `note.manifest.*`.
    @computed_field
    @property
    def note_id(self) -> str:
        return self.manifest.note_id

    @computed_field
    @property
    def title(self) -> str:
        return self.manifest.title

    @computed_field
    @property
    def bubble_id(self) -> str:
        return self.manifest.bubble_id

    @computed_field
    @property
    def analyse_note(self) -> bool:
        return self.manifest.analyse_note

    @computed_field
    @property
    def version(self) -> float:
        return self.manifest.content_version

    @computed_field
    @property
    def content(self) -> dict:
        """Compat mirror of the FIRST page as the old `{"document": {...}}`
        wrapper, so a client still reading `note.content.document` keeps working
        while it migrates to `pages`. Always a valid document (with `children`)
        so a new/empty page can't surface a null the client `!`-asserts on."""
        ordered = sorted(self.pages, key=lambda p: p.page_index)
        doc = ordered[0].document if ordered else {}
        if not (isinstance(doc, dict) and isinstance(doc.get("children"), list)):
            doc = {
                "type": "page",
                "children": [
                    {"type": "paragraph", "data": {"delta": [{"insert": ""}]}}
                ],
            }
        return {"document": doc}

    @computed_field
    @property
    def ink(self) -> list[dict]:
        """Compat mirror of the first page's ink (never null)."""
        ordered = sorted(self.pages, key=lambda p: p.page_index)
        return ordered[0].ink if ordered else []


class NoteInput(BaseModel):
    """What a client POSTs on create/update: the whole note as pages. The
    client holds all pages loaded, so it sends them all — the server reconciles
    (edit/add/delete/reorder) by page_id. Server-managed fields on each Page
    (metadata/history) are ignored/overwritten; only page_id, page_index,
    document and ink are read from the input.

    Back-compat: a client that hasn't migrated its SEND path yet may still POST
    the old flat body `{title, content: {document}, ink}` with no `pages`. The
    validator below turns that into a single page, so an un-migrated client
    can't accidentally submit an empty `pages` (which on update would wipe the
    note)."""

    title: str = ""
    note_id: str = ""
    bubble_id: str = ""
    pages: list[Page] = Field(default_factory=list)
    # Legacy flat body (ignored when `pages` is provided).
    content: dict = Field(default_factory=dict)
    ink: list[dict] = Field(default_factory=list)

    @field_validator("title", mode="before")
    @classmethod
    def _title_none_to_empty(cls, v):
        return "" if v is None else v

    @field_validator("note_id", "bubble_id", mode="before")
    @classmethod
    def _ids_none_to_empty(cls, v):
        return "" if v is None else v

    @field_validator("pages", mode="before")
    @classmethod
    def _pages_none_to_empty(cls, v):
        return [] if v is None else v

    @field_validator("content", mode="before")
    @classmethod
    def _content_none_to_empty(cls, v):
        return {} if v is None else v

    @field_validator("ink", mode="before")
    @classmethod
    def _ink_none_to_empty(cls, v):
        if v is None:
            return []
        if isinstance(v, dict):
            # Legacy/client-variant: ink may arrive as {page_id: [strokes]}.
            strokes: list = []
            for val in v.values():
                if isinstance(val, list):
                    strokes.extend([s for s in val if isinstance(s, dict)])
                elif isinstance(val, dict):
                    strokes.append(val)
            return strokes
        return v

    @model_validator(mode="after")
    def _synth_pages_from_legacy(self):
        if not self.pages and self.content is not None:
            doc = (
                self.content.get("document", {})
                if isinstance(self.content, dict)
                else {}
            )
            self.pages = [
                Page(page_id="p1", page_index=0, document=doc, ink=self.ink or [])
            ]
        return self


class NoteOut(Note):
    """A Note as returned over HTTP — adds the `filename` the client keys URLs
    on (always `<note_id>.json`)."""

    filename: str = ""
