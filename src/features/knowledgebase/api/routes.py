"""
Knowledgebase routes, collapsed into one resource layout.

    /files                              GET list · POST upload · POST bulk process
    /files/process/batch                POST queue a subset/limited batch
    /files/{fp}                         GET detail+status · DELETE full cleanup
    /files/{fp}/content                 GET source PDF
    /files/{fp}/process                 POST enqueue · /reset POST reset status
    /files/{fp}/reprocess               POST force OCR-aware convert + re-embed
    /files/{fp}/events                  GET SSE progress
    /files/{fp}/access                  GET · POST · DELETE grants
    /files/{fp}/chunks                  GET list chunks for this file
    /files/{fp}/chunks/{i}              GET locate (+ ?text=true for content)
    /files/{fp}/figures[/{i}/image]     GET
    /files/{fp}/concepts                GET
    /files/{fp}/vectors                 GET vector docs for this file
    /queue                              GET
    /search                             POST (post-filtered by visibility)
    /collections, /stats                GET/DELETE (unscoped, see ADMIN section)
    /admin/documents/by-metadata        DELETE vector docs by metadata filter

Rule that keeps CRUD in sync: every route is authenticated (router-level
dependency), and every route with a {file_fingerprint} goes through
`visible_file`, so access control lives in exactly one place.
"""

import asyncio
import json
import shutil
from pathlib import Path
from typing import Optional
from urllib.parse import quote

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel

from features.knowledgebase.service.manager import FileMarkdownChunker, KnowledgebaseManager
from features.user.service.context import get_current_user_id
from features.filesystem.paths import CerebrumPaths
from features.knowledgebase.repository.concept_index import ConceptIndexInator
from features.knowledgebase.repository.figure_registry import FigureRegisterInator
from features.knowledgebase.models.requests import (
    BatchProcessRequest,
    DeleteByMetadataRequest,
    FileAccessGrant,
    SearchRequest,
)
from features.knowledgebase.repository.file_registry import FileRegisterInator
from features.notes.service.chunking_queue import QueuedJob, file_processing_queue
from features.notes.service.markdown_handler import MarkdownConverter
from features.vectorstore.service.embed import EmbeddInator

# Auth by default: nothing in this router is reachable anonymously.
router = APIRouter(prefix="/knowledgebase", dependencies=[Depends(get_current_user_id)])
knowledgebase_dir = CerebrumPaths().kb_source_files_path()


# ========================================
# Shared helpers / dependencies
# ========================================


def _user_org_ids(request: Request, user_id: str) -> list:
    """Caller's org ids, resolved via note_registry (file registry is a separate DB)."""
    return request.app.state.note_registry.get_user_org_ids(user_id)


def visible_file(
    file_fingerprint: str,
    request: Request,
    user_id: str = Depends(get_current_user_id),
):
    """Resolve a fingerprint to its registry row, or 404 if the caller can't see it.
    404 (not 403) so private files don't reveal their existence."""
    registry = request.app.state.file_registry
    org_ids = _user_org_ids(request, user_id)
    if not registry.filter_visible([file_fingerprint], user_id, org_ids):
        raise HTTPException(status_code=404, detail="File not found")
    row = registry.get_by_fingerprint(file_fingerprint)
    if row is None:
        raise HTTPException(status_code=404, detail="File not found")
    return row


def _chunked_path(row) -> Path:
    """Single definition of where a converted file's chunked markdown lives."""
    if not (row["domain"] and row["subject"] and row["sanitized_name"]):
        raise HTTPException(
            status_code=409, detail="File not yet converted — no chunked artifact"
        )
    # kb_artifacts_path already returns the per-file DIRECTORY. with_name()
    # would replace that directory with a sibling file and make every
    # chunk-text lookup 404 even though the artifact exists.
    return CerebrumPaths().kb_artifacts_path(
        row["domain"], row["subject"], row["sanitized_name"]
    ) / f"{row['sanitized_name']}.chunked.md"


def _file_status(registry: FileRegisterInator, fingerprint: str) -> dict:
    converted = registry.check_inator(fingerprint, "converted")
    embedded = registry.check_inator(fingerprint, "embedded")
    return {
        "converted": converted,
        "embedded": embedded,
        "status": "completed" if embedded else "processing" if converted else "pending",
    }


def _chunk_meta(chunk) -> dict:
    return {
        "chunk_index": chunk["chunk_index"],
        "chunk_type": chunk["chunk_type"],
        "pdf_page_start": chunk["pdf_page_start"],
        "pdf_page_end": chunk["pdf_page_end"],
        "chapter_title": chunk["chapter_title"],
        "section_title": chunk["section_title"],
        "section_path": (
            json.loads(chunk["section_path"]) if chunk["section_path"] else []
        ),
        "question_number": chunk["question_number"],
        "marks": chunk["marks"],
        "zone": chunk["zone"],
    }


# ========================================
# Processing pipeline (single path: the queue)
# ========================================


def _convert_and_chunk_step(file_info: dict, file_registry: FileRegisterInator):
    """Stage 1: source -> markdown (LLM sanitize) -> chunked markdown -> registry."""
    filepath = Path(file_info["filepath"])
    if not filepath.exists():
        raise FileNotFoundError(f"File not found: {filepath}")

    converter = MarkdownConverter(filepath=filepath)
    markdown_path, metadata = converter.convert(metadata=None)

    chunked_path = FileMarkdownChunker().chunk(
        markdown_path=markdown_path,
        file_fingerprint=file_info["file_fingerprint"],
        doc_type=metadata.doc_type,
    )

    file_registry.mark_converted_inator(
        file_fingerprint=file_info["file_fingerprint"],
        domain=metadata.domain,
        subject=metadata.subject,
        sanitized_name=metadata.title,
        doc_type=metadata.doc_type,
    )
    return chunked_path, metadata


def _embed_step(
    file_info: dict,
    domain: str,
    subject: str,
    chunked_path: Path,
    file_registry: FileRegisterInator,
):
    """Stage 2: embed chunked markdown into the vector store."""
    EmbeddInator(
        file_fingerprint=file_info["file_fingerprint"],
        original_name=file_info["original_name"],
    ).embed_from_chunked_markdown(
        chunked_markdown=chunked_path,
        collection_name=subject,
        domain=domain,
        subject=subject,
    )
    file_registry.mark_embedded_inator(file_fingerprint=file_info["file_fingerprint"])


def process_single_file_task(file_info: dict, file_registry: FileRegisterInator):
    """Convert + chunk + embed one file. Resumable at file level: an
    already-converted file skips conversion (and the LLM rename call)."""
    fingerprint = file_info["file_fingerprint"]
    name = file_info["original_name"]

    try:
        if file_registry.check_inator(fingerprint, "embedded"):
            print(f"Already fully processed: {name}")
            return

        if file_registry.check_inator(fingerprint, "converted"):
            print(f"Skipping conversion (already done): {name}")
            row = file_registry.get_by_fingerprint(fingerprint)
            if row is None:
                raise RuntimeError(
                    f"Registry says {fingerprint} is converted but no row found"
                )
            _embed_step(
                file_info,
                row["domain"],
                row["subject"],
                _chunked_path(row),
                file_registry,
            )
        else:
            print(f"Processing: {name}")
            chunked_path, metadata = _convert_and_chunk_step(file_info, file_registry)
            _embed_step(
                file_info,
                metadata.domain,
                metadata.subject,
                chunked_path,
                file_registry,
            )
        print(f"Completed: {name}")

    except Exception as e:
        print(f"Failed processing {name}: {e}")
        raise


async def _enqueue(file_registry: FileRegisterInator, row) -> None:
    await file_processing_queue.enqueue(
        QueuedJob(
            file_fingerprint=row["file_fingerprint"],
            original_name=row["original_name"],
            fn=lambda: process_single_file_task(row, file_registry),
        )
    )


# ========================================
# Files: list / upload / detail / delete
# ========================================


@router.get("/files")
async def list_files(request: Request, user_id: str = Depends(get_current_user_id)):
    """Files visible to the caller: public ones plus those granted to them or their orgs."""
    org_ids = _user_org_ids(request, user_id)
    return (
        request.app.state.file_registry.show_all_inator(
            user_id=user_id, org_ids=org_ids
        )
        or []
    )


@router.post("/files", status_code=201)
async def upload_file(
    request: Request, file: UploadFile = File(...), process: bool = True
):
    """
    Upload a source file. Saved to disk first, registered second (so a failed
    write can't leave a ghost registry row), then queued unless process=false.

    NOTE: assumes register_inator returns the new file's fingerprint.
    New files are public until the first grant (see /files/{fp}/access).
    """
    registry = request.app.state.file_registry

    # Path(...).name strips any directory components (path traversal).
    name = Path(file.filename or "").name
    if not name:
        raise HTTPException(status_code=400, detail="filename cannot be empty")

    dest = knowledgebase_dir / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("wb") as out:
        while block := await file.read(1024 * 1024):  # stream, don't hold in RAM
            out.write(block)

    fingerprint = registry.register_inator(name, str(dest))

    result = {"file_fingerprint": fingerprint, "filename": name, "status": "uploaded"}
    if process:
        row = registry.get_by_fingerprint(fingerprint)
        await _enqueue(registry, row)
        result["status"] = "queued"
        result["queue"] = file_processing_queue.status()
    return result


@router.get("/files/{file_fingerprint}")
async def get_file(file_fingerprint: str, request: Request, row=Depends(visible_file)):
    """File detail + processing status (polling alternative to /events)."""
    registry = request.app.state.file_registry
    return {
        "file_fingerprint": file_fingerprint,
        "original_name": row["original_name"],
        "domain": row["domain"],
        "subject": row["subject"],
        "sanitized_name": row["sanitized_name"],
        **_file_status(registry, file_fingerprint),
        "chunk_progress": request.app.state.file_chunk_registry.get_embedding_progress(
            file_fingerprint
        ),
    }


@router.delete("/files/{file_fingerprint}")
async def delete_file(
    file_fingerprint: str, request: Request, row=Depends(visible_file)
):
    """
    Remove a file everywhere: vectors, figures, concepts, chunk rows,
    markdown artifacts, then (last) the registry entry + source file.
    Registry goes last so a partial failure can be retried.
    """
    registry = request.app.state.file_registry
    warnings: list[str] = []

    vector_count = 0
    try:
        vector_count = KnowledgebaseManager().delete_by_fingerprint_all_collections(
            file_fingerprint
        )
    except Exception as e:
        warnings.append(f"vector cleanup failed: {e}")

    for label, fn in (
        (
            "figures",
            lambda: FigureRegisterInator().delete_by_fingerprint(file_fingerprint),
        ),
        (
            "concepts",
            lambda: ConceptIndexInator().delete_by_fingerprint(file_fingerprint),
        ),
        # assumes the chunk registry exposes the same method as its siblings
        (
            "chunks",
            lambda: request.app.state.file_chunk_registry.delete_by_fingerprint(
                file_fingerprint
            ),
        ),
    ):
        try:
            fn()
        except Exception as e:
            warnings.append(f"{label} cleanup failed: {e}")

    if row["domain"] and row["subject"] and row["sanitized_name"]:
        try:
            artifacts = CerebrumPaths().kb_artifacts_path(
                row["domain"], row["subject"], row["sanitized_name"]
            )
            if artifacts.exists():
                shutil.rmtree(artifacts)
        except Exception as e:
            warnings.append(f"artifact cleanup failed: {e}")

    try:
        removed = registry.remove_inator(file_fingerprint)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))

    result = {
        "detail": "File removed from knowledgebase",
        "file_fingerprint": file_fingerprint,
        "original_name": removed["original_name"],
        "vector_documents_deleted": vector_count,
    }
    if warnings:
        result["warnings"] = warnings
    return result


@router.get("/files/{file_fingerprint}/content")
async def get_file_content(row=Depends(visible_file)):
    """
    Stream the original source file through the API (never the raw folder).
    FileResponse honors Range requests, so a PDF viewer can pull one page.
    """
    filepath = Path(row["filepath"])
    if not filepath.exists():
        raise HTTPException(status_code=404, detail="Source file missing on disk")
    original_name = row["original_name"]
    return FileResponse(
        path=filepath,
        filename=row["original_name"],
        content_disposition_type="inline",
        headers={"X-Filename": quote(original_name)},
    )


# ========================================
# Processing control + progress
# ========================================


@router.post("/files/process", status_code=202)
async def process_all_visible(
    request: Request, user_id: str = Depends(get_current_user_id)
):
    """Queue every visible file that isn't fully embedded yet."""
    registry = request.app.state.file_registry
    org_ids = _user_org_ids(request, user_id)
    rows = registry.show_all_inator(user_id=user_id, org_ids=org_ids) or []

    queued = 0
    for row in rows:
        if not registry.check_inator(row["file_fingerprint"], "embedded"):
            await _enqueue(registry, row)
            queued += 1
    return {"queued": queued, "queue": file_processing_queue.status()}




@router.post("/files/process/batch", status_code=202)
async def process_batch(
    body: BatchProcessRequest,
    request: Request,
    user_id: str = Depends(get_current_user_id),
):
    """
    Queue a subset of visible unembedded files. Without `file_fingerprints`
    this is equivalent to POST /files/process, but with an optional `limit`.

    Non-visible fingerprints are silently ignored (visibility is enforced
    by show_all_inator up front) so this can't be used to probe existence.
    """
    registry = request.app.state.file_registry
    org_ids = _user_org_ids(request, user_id)
    rows = registry.show_all_inator(user_id=user_id, org_ids=org_ids) or []

    if body.file_fingerprints is not None:
        wanted = set(body.file_fingerprints)
        rows = [r for r in rows if r["file_fingerprint"] in wanted]

    rows = [
        r for r in rows if not registry.check_inator(r["file_fingerprint"], "embedded")
    ]

    if body.limit is not None:
        rows = rows[: body.limit]

    for row in rows:
        await _enqueue(registry, row)

    return {"queued": len(rows), "queue": file_processing_queue.status()}


@router.post("/files/{file_fingerprint}/process", status_code=202)
async def process_file(
    file_fingerprint: str, request: Request, row=Depends(visible_file)
):
    """Queue one file (convert + embed). One file at a time process-wide."""
    registry = request.app.state.file_registry
    if registry.check_inator(file_fingerprint, "embedded"):
        return {"file_fingerprint": file_fingerprint, "status": "completed"}

    await _enqueue(registry, row)
    return {
        "file_fingerprint": file_fingerprint,
        "status": "queued",
        "queue": file_processing_queue.status(),
        "events": f"/knowledgebase/files/{file_fingerprint}/events",
    }


@router.post("/files/{file_fingerprint}/reset")
async def reset_file(
    file_fingerprint: str,
    status: str,
    request: Request,
    row=Depends(visible_file),
):
    """Reset 'converted' or 'embedded' status for ONE file. (The old
    reset-everything form is gone; it was unauthenticated and global.)"""
    if status not in ("converted", "embedded"):
        raise HTTPException(
            status_code=400, detail="status must be 'converted' or 'embedded'"
        )
    count = request.app.state.file_registry.reset_inator(status, file_fingerprint)
    return {"message": f"Reset {status} status", "affected_rows": count}


@router.post("/files/{file_fingerprint}/reprocess", status_code=202)
async def reprocess_file(
    file_fingerprint: str, request: Request, row=Depends(visible_file)
):
    """Force a fresh convert → chunk → embed for an already-processed file.

    This is the backfill path for ingestion fixes (per-page OCR, heading-only
    chunk filtering). It clears derived state before enqueueing; the source
    PDF is never touched.
    """
    registry = request.app.state.file_registry
    vector_count = KnowledgebaseManager().delete_by_fingerprint_all_collections(
        file_fingerprint
    )
    chunk_count = request.app.state.file_chunk_registry.delete_by_fingerprint(
        file_fingerprint
    )

    if row["domain"] and row["subject"] and row["sanitized_name"]:
        artifacts = CerebrumPaths().kb_artifacts_path(
            row["domain"], row["subject"], row["sanitized_name"]
        )
        (artifacts / f"{row['sanitized_name']}.ocrpages.json").unlink(missing_ok=True)

    registry.reset_inator("embedded", file_fingerprint)
    registry.reset_inator("converted", file_fingerprint)
    queued_row = dict(row)
    queued_row["converted"] = 0
    queued_row["embedded"] = 0
    await _enqueue(registry, queued_row)

    return {
        "file_fingerprint": file_fingerprint,
        "status": "queued",
        "vectors_deleted": vector_count,
        "chunks_deleted": chunk_count,
        "events": f"/knowledgebase/files/{file_fingerprint}/events",
    }


@router.get("/queue")
async def get_queue_status():
    return file_processing_queue.status()


@router.get("/files/{file_fingerprint}/events")
async def stream_progress(
    file_fingerprint: str, request: Request, row=Depends(visible_file)
):
    """
    SSE progress stream. Ends when the file is embedded (or all chunks are
    done). Note: browser EventSource can't set an Authorization header, so
    get_current_user_id must work from a cookie/query token for this route.
    """
    registry = request.app.state.file_registry
    chunk_registry = request.app.state.file_chunk_registry

    async def event_generator():
        last_pct = -1
        while True:
            try:
                progress = chunk_registry.get_embedding_progress(file_fingerprint)
                embedded = registry.check_inator(file_fingerprint, "embedded")

                if progress["progress_pct"] != last_pct:
                    last_pct = progress["progress_pct"]
                    yield "data: " + json.dumps(
                        {
                            "file_fingerprint": file_fingerprint,
                            "total": progress["total"],
                            "completed": progress["completed"],
                            "remaining": progress["remaining"],
                            "progress_pct": progress["progress_pct"],
                            "status": "completed" if embedded else "processing",
                        }
                    ) + "\n\n"

                if embedded or (progress["remaining"] == 0 and progress["total"] > 0):
                    yield f"data: {json.dumps({'status': 'done'})}\n\n"
                    break

                await asyncio.sleep(1)
            except Exception as e:
                yield f"data: {json.dumps({'status': 'error', 'message': str(e)})}\n\n"
                break

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


# ========================================
# Access (discretionary sharing)
# ========================================




@router.get("/files/{file_fingerprint}/access")
async def list_file_access(
    file_fingerprint: str, request: Request, row=Depends(visible_file)
):
    """Empty list = public."""
    return {
        "file_fingerprint": file_fingerprint,
        "access": request.app.state.file_registry.list_access(file_fingerprint),
    }


@router.post("/files/{file_fingerprint}/access")
async def grant_file_access(
    file_fingerprint: str,
    body: FileAccessGrant,
    request: Request,
    user_id: str = Depends(get_current_user_id),
    row=Depends(visible_file),
):
    """First grant flips the file public -> private. Org grants require membership."""
    org_ids = _user_org_ids(request, user_id)
    if body.principal_type == "org" and body.principal_id not in org_ids:
        raise HTTPException(
            status_code=403, detail="You can only grant access to orgs you belong to"
        )
    try:
        request.app.state.file_registry.grant_access(
            file_fingerprint, body.principal_type, body.principal_id
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"file_fingerprint": file_fingerprint, "granted": body.model_dump()}


@router.delete("/files/{file_fingerprint}/access")
async def revoke_file_access(
    file_fingerprint: str,
    body: FileAccessGrant,
    request: Request,
    row=Depends(visible_file),
):
    """Removing the last grant makes the file public again."""
    removed = request.app.state.file_registry.revoke_access(
        file_fingerprint, body.principal_type, body.principal_id
    )
    return {"file_fingerprint": file_fingerprint, "revoked": removed}


# ========================================
# Structural layer: chunks, figures, concepts, vectors
# ========================================


@router.get("/files/{file_fingerprint}/chunks")
async def list_chunks(
    file_fingerprint: str, request: Request, row=Depends(visible_file)
):
    """
    Every chunk for the file, in index order. Complements the per-index
    route below (which resolves a single citation) — useful for UIs that
    render a chunk outline and for debugging.

    NOTE: assumes the chunk registry exposes a per-fingerprint list method
    (e.g. get_chunks / list_by_fingerprint). Adapt to its actual API.
    """
    chunks = request.app.state.file_chunk_registry.get_chunks(file_fingerprint)
    return {"file_fingerprint": file_fingerprint, "chunks": chunks or []}


@router.get("/files/{file_fingerprint}/chunks/{chunk_index}")
async def get_chunk(
    file_fingerprint: str,
    chunk_index: int,
    request: Request,
    text: bool = False,
    row=Depends(visible_file),
):
    """
    Resolve a (fingerprint, chunk_index) citation to its PDF page/section.
    With ?text=true also returns the chunk's text, sliced from the chunked
    markdown by byte span (offsets stay server-side).
    """
    chunk = request.app.state.file_chunk_registry.get_chunk(
        file_fingerprint, chunk_index
    )
    if chunk is None:
        raise HTTPException(status_code=404, detail="Chunk not found")

    result = {"file_fingerprint": file_fingerprint, **_chunk_meta(chunk)}

    if text:
        path = _chunked_path(row)
        if not path.exists():
            raise HTTPException(
                status_code=404, detail="Chunked artifact missing on disk"
            )
        with path.open("rb") as f:  # seek, don't read the whole artifact
            f.seek(chunk["byte_start"])
            raw = f.read(chunk["byte_end"] - chunk["byte_start"])
        result["content"] = raw.decode("utf-8", errors="replace")

    return result


@router.get("/files/{file_fingerprint}/figures")
async def list_figures(file_fingerprint: str, row=Depends(visible_file)):
    """Every extracted figure for the document (page, bbox, caption)."""
    return FigureRegisterInator().list_figures(file_fingerprint)


@router.get("/files/{file_fingerprint}/figures/{figure_index}/image")
def get_figure_image(
    file_fingerprint: str, figure_index: int, row=Depends(visible_file)
):
    """PNG crop of a figure's bbox from the source PDF page. Plain `def` so
    FastAPI runs the CPU-bound render in its threadpool."""
    import pymupdf

    fig = FigureRegisterInator().get_figure(file_fingerprint, figure_index)
    if fig is None:
        raise HTTPException(status_code=404, detail="Figure not found")

    filepath = Path(row["filepath"])
    if not filepath.exists():
        raise HTTPException(status_code=404, detail="Source file missing on disk")

    try:
        x0, y0, x1, y1 = json.loads(fig["bbox"])
        with pymupdf.open(filepath) as doc:
            page = doc[fig["pdf_page"] - 1]
            clip = pymupdf.Rect(x0 - 4, y0 - 4, x1 + 4, y1 + 4) & page.rect
            png = page.get_pixmap(clip=clip, dpi=150).tobytes("png")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to render figure: {e}")

    return Response(content=png, media_type="image/png")


@router.get("/files/{file_fingerprint}/toc")
async def get_file_toc(file_fingerprint: str, row=Depends(visible_file)):
    """
    TOC sidecar written at conversion time: a flat list of
    [level, title, page] (1-indexed, document order). Sources, in order:
    the PDF's embedded outline, the book's own printed Brief Contents
    (with pages resolved to PDF pages), then a typographic fallback for
    documents with neither. The reader treats this as a navigation
    fallback — the PDF bytes are never rewritten, so the fingerprint
    stays stable.

    Returns an empty list when the file has not been converted yet or
    no headings were found, rather than 404, so the client can silently
    fall back to "Page X of Y" without an error path.
    """
    if not (row["domain"] and row["subject"] and row["sanitized_name"]):
        return {"file_fingerprint": file_fingerprint, "toc": []}
    artifacts = CerebrumPaths().kb_artifacts_path(
        row["domain"], row["subject"], row["sanitized_name"]
    )
    toc_path = artifacts / f"{row['sanitized_name']}.toc.json"
    if not toc_path.exists():
        return {"file_fingerprint": file_fingerprint, "toc": []}
    try:
        toc = json.loads(toc_path.read_text(encoding="utf-8"))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to read TOC sidecar: {e}")
    return {"file_fingerprint": file_fingerprint, "toc": toc}


@router.get("/files/{file_fingerprint}/concepts")
async def list_concepts(file_fingerprint: str, row=Depends(visible_file)):
    return ConceptIndexInator().get_by_fingerprint(file_fingerprint)


@router.get("/files/{file_fingerprint}/vectors")
async def list_file_vectors(file_fingerprint: str, row=Depends(visible_file)):
    """All vector-store documents for this file, across collections."""
    try:
        docs = KnowledgebaseManager().get_documents_by_fingerprint(file_fingerprint)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Lookup failed: {e}")
    return {"file_fingerprint": file_fingerprint, "documents": docs, "count": len(docs)}


# ========================================
# Search
# ========================================




@router.post("/search")
async def search_collections(
    body: SearchRequest,
    request: Request,
    user_id: str = Depends(get_current_user_id),
):
    """Search across collections; hits from files the caller can't see are
    dropped. Hits with no fingerprint can't be access-checked, so they're
    dropped too rather than risk leaking a file that lost its provenance."""
    registry = request.app.state.file_registry
    org_ids = _user_org_ids(request, user_id)

    try:
        results = KnowledgebaseManager().search_across_collections(
            query=body.query, domains=body.domains, subjects=body.subjects, k=body.k
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Search failed: {e}")

    def fp(r):
        return (r.get("metadata") or {}).get("file_fingerprint")

    visible = set(registry.filter_visible([fp(r) for r in results], user_id, org_ids))
    results = [r for r in results if fp(r) in visible]
    return {"query": body.query, "results": results, "count": len(results)}


# ========================================
# ADMIN: unscoped vector-store management
# ========================================
# These operate on whole collections and ignore per-file visibility, so
# they currently reveal/destroy data for every user. Gate them behind an
# admin dependency before exposing beyond a single-user deployment.
# Deleting a collection also leaves the file registry saying "embedded";
# re-run POST /files/{fp}/reset?status=embedded + /process to repair.


@router.get("/collections")
async def list_all_collections():
    collections = KnowledgebaseManager().list_all_collections()
    return {"collections": collections, "count": len(collections)}


@router.get("/collections/{domain}/{subject}/{collection_name}")
async def get_collection_details(domain: str, subject: str, collection_name: str):
    try:
        return KnowledgebaseManager().get_collection_info(
            collection_name, domain, subject
        )
    except Exception as e:
        raise HTTPException(status_code=404, detail=f"Collection not found: {e}")


@router.get("/collections/{domain}/{subject}/{collection_name}/count")
async def get_collection_count(domain: str, subject: str, collection_name: str):
    try:
        store = KnowledgebaseManager().get_store(collection_name, domain, subject)
        return {
            "domain": domain,
            "subject": subject,
            "collection": collection_name,
            "count": len(store.index_to_docstore_id),
        }
    except Exception as e:
        raise HTTPException(status_code=404, detail=f"Collection not found: {e}")


@router.delete("/collections/{domain}/{subject}/{collection_name}")
async def delete_collection(domain: str, subject: str, collection_name: str):
    try:
        KnowledgebaseManager().delete_collection(collection_name, domain, subject)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to delete collection: {e}")
    return {
        "message": "Collection deleted successfully",
        "domain": domain,
        "subject": subject,
        "collection": collection_name,
    }




@router.delete("/admin/documents/by-metadata")
async def delete_by_metadata(body: DeleteByMetadataRequest):
    """
    Delete vector-store documents matching a metadata filter, scoped to a
    single collection.

    ADMIN-only in spirit — like the /collections routes above, this ignores
    per-file visibility and will delete documents for every user. Gate this
    behind an admin dependency before exposing beyond a single-user deploy.
    """
    try:
        count = KnowledgebaseManager().delete_by_metadata(
            body.collection_name,
            body.metadata_filter,
            body.domain,
            body.subject,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Delete failed: {e}")
    return {
        "message": "Documents deleted",
        "count": count,
        "filter": body.metadata_filter,
    }


@router.get("/stats")
async def get_statistics():
    collections = KnowledgebaseManager().list_all_collections()
    return {
        "total_collections": len(collections),
        "total_documents": sum(c["count"] for c in collections),
        "unique_domains": len({c["domain"] for c in collections}),
        "unique_subjects": len({c["subject"] for c in collections}),
        "collections": collections,
    }
