"""Per-page OCR detection and overlay for mixed text/image PDFs.

Whole-document "is scanned?" checks miss textbooks that are mostly
born-digital but contain scanned plate/index pages. This module flags only
those pages and returns markdown text for them without rewriting the source
PDF, so file fingerprints and chunk byte offsets stay trustworthy.
"""

from __future__ import annotations

import hashlib
import logging
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

logger = logging.getLogger("cerebrum")

MIN_TEXT_CHARS = 80
MIN_IMAGE_RATIO = 0.15
OCR_LANGUAGE = "eng"
OCR_JOBS = 2


@dataclass(frozen=True)
class OcrPageInfo:
    """One 1-indexed PDF page that needs an OCR overlay."""

    page_number: int
    char_count: int
    image_ratio: float


def source_sha256(filepath: Path) -> str:
    hasher = hashlib.sha256()
    with open(filepath, "rb") as handle:
        for piece in iter(lambda: handle.read(8192), b""):
            hasher.update(piece)
    return hasher.hexdigest()


def _image_area_ratio(page) -> float:
    page_area = abs(page.rect.width * page.rect.height)
    if page_area <= 0:
        return 0.0
    covered = 0.0
    for info in page.get_image_info():
        bbox = info.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        x0, y0, x1, y1 = bbox
        covered += max(0.0, x1 - x0) * max(0.0, y1 - y0)
    return min(1.0, covered / page_area)


def detect_ocr_pages(
    doc,
    *,
    min_text_chars: int = MIN_TEXT_CHARS,
    min_image_ratio: float = MIN_IMAGE_RATIO,
) -> list[OcrPageInfo]:
    """Flag low-text/high-image pages. Blank pages are left alone."""
    flagged: list[OcrPageInfo] = []
    for index, page in enumerate(doc):
        char_count = len(page.get_text("text").strip())
        image_ratio = _image_area_ratio(page)
        if char_count < min_text_chars and image_ratio >= min_image_ratio:
            flagged.append(OcrPageInfo(index + 1, char_count, image_ratio))
    return flagged


def _contiguous_groups(pages: Sequence[int]) -> list[list[int]]:
    groups: list[list[int]] = []
    for page in sorted(set(pages)):
        if groups and page == groups[-1][-1] + 1:
            groups[-1].append(page)
        else:
            groups.append([page])
    return groups


def ocr_pages(
    source_pdf: Path,
    pages: Sequence[int],
    *,
    language: str = OCR_LANGUAGE,
    jobs: int = OCR_JOBS,
) -> dict[int, str]:
    """Return 1-indexed page -> markdown text for the requested pages.

    Contiguous pages are OCR'd together so a 40-page scan is 1 ocrmypdf run,
    not 40. Failures are logged and skipped; the caller falls back to the
    original page text rather than aborting ingestion.
    """
    if not pages:
        return {}

    import ocrmypdf
    import pymupdf
    import pymupdf4llm

    overlays: dict[int, str] = {}
    tmp_root = Path(tempfile.mkdtemp(prefix="cerebrum-ocr-"))
    try:
        with pymupdf.open(source_pdf) as source:
            for number, group in enumerate(_contiguous_groups(pages)):
                start, end = group[0] - 1, group[-1] - 1
                group_src = tmp_root / f"group-{number}-in.pdf"
                group_out = tmp_root / f"group-{number}-ocr.pdf"
                try:
                    selection = pymupdf.open()
                    selection.insert_pdf(source, from_page=start, to_page=end)
                    selection.save(group_src)
                    selection.close()

                    ocrmypdf.ocr(
                        str(group_src),
                        str(group_out),
                        skip_text=True,
                        optimize=0,
                        progress_bar=False,
                        language=language,
                        jobs=jobs,
                    )

                    # ocrmypdf leaves the original page image in place under
                    # the text layer. pymupdf4llm drops extracted text when a
                    # full-page image is present unless images are ignored.
                    chunks = pymupdf4llm.to_markdown(
                        str(group_out),
                        pages=list(range(len(group))),
                        page_chunks=True,
                        ignore_images=True,
                        show_progress=False,
                    )
                    if len(chunks) != len(group):
                        raise RuntimeError(
                            f"OCR returned {len(chunks)} pages for {len(group)} requested"
                        )
                    for page_number, chunk in zip(group, chunks):
                        overlays[page_number] = chunk["text"]
                except Exception as exc:
                    logger.warning(
                        "OCR failed for pages %s-%s (%s); keeping original text",
                        group[0],
                        group[-1],
                        exc,
                    )
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    return overlays
