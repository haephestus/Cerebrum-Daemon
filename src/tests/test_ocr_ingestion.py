"""Ingestion tests for per-page OCR and heading-only chunk filtering."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pymupdf

from features.knowledgebase.api import routes
from features.notes.service.markdown_handler import MarkdownChunker, MarkdownConverter
from features.notes.service.ocr_page_service import detect_ocr_pages, ocr_pages


def _png(path: Path) -> None:
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 100, 100))
    pix.clear_with(255)
    pix.save(path)


def _mixed_pdf(path: Path) -> None:
    image = path.with_suffix(".png")
    _png(image)
    doc = pymupdf.open()
    page = doc.new_page(width=200, height=200)
    page.insert_text((10, 20), "This page has plenty of extractable text." * 3)
    sparse = doc.new_page(width=200, height=200)
    sparse.insert_text((10, 20), "Head")
    sparse.insert_image(pymupdf.Rect(0, 0, 200, 200), filename=str(image))
    doc.save(path)
    doc.close()


class OcrDetectionTests(unittest.TestCase):
    def test_flags_low_text_image_page_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdf = Path(tmp) / "mixed.pdf"
            _mixed_pdf(pdf)
            with pymupdf.open(pdf) as doc:
                flagged = detect_ocr_pages(doc)

        self.assertEqual([info.page_number for info in flagged], [2])
        self.assertGreaterEqual(flagged[0].image_ratio, 0.15)


class OcrPipelineTests(unittest.TestCase):
    def test_ocr_conversion_ignores_the_original_page_image(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdf = Path(tmp) / "mixed.pdf"
            _mixed_pdf(pdf)
            with (
                patch("ocrmypdf.ocr"),
                patch(
                    "pymupdf4llm.to_markdown",
                    return_value=[{"text": "OCR body"}],
                ) as to_markdown,
            ):
                result = ocr_pages(pdf, [2])

        self.assertEqual(result, {2: "OCR body"})
        self.assertTrue(to_markdown.call_args.kwargs["ignore_images"])


class OcrOverlayTests(unittest.TestCase):
    def test_overlay_is_cached_and_source_pdf_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdf = root / "mixed.pdf"
            _mixed_pdf(pdf)
            before = pdf.read_bytes()
            sidecar = root / "mixed.ocrpages.json"
            converter = MarkdownConverter(filepath=pdf)

            with patch(
                "features.notes.service.markdown_handler.ocr_pages",
                return_value={2: "OCR body"},
            ) as ocr_pages:
                first_infos, first_text = converter._ocr_overlay(pdf, sidecar)
                second_infos, second_text = converter._ocr_overlay(pdf, sidecar)

            self.assertEqual([info.page_number for info in first_infos], [2])
            self.assertEqual(first_text, {2: "OCR body"})
            self.assertEqual(second_text, {2: "OCR body"})
            self.assertEqual(ocr_pages.call_count, 1)
            self.assertEqual(pdf.read_bytes(), before)
            self.assertTrue(sidecar.exists())


class HeadingOnlyChunkTests(unittest.TestCase):
    def test_heading_only_chunk_is_not_registered(self):
        markdown = (
            "---\ntitle: Test\n---\n\n"
            "# One\n\n"
            "### **A.3.3 Concurrency**\n\n"
            "# Two\n\n"
            "Real body text that is definitely readable.\n"
        )
        annotated, rows, _ = MarkdownChunker().chunk_markdown(
            markdown, file_fingerprint="fp1"
        )

        self.assertEqual([row[2] for row in rows], [1])
        self.assertIn("Real body text", annotated)
        self.assertNotIn("A.3.3 Concurrency", annotated)


class ReprocessRouteTests(unittest.IsolatedAsyncioTestCase):
    async def test_reprocess_clears_derived_state_and_enqueues(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifact_dir = root / "mathematics" / "geometry" / "book"
            artifact_dir.mkdir(parents=True)
            sidecar = artifact_dir / "book.ocrpages.json"
            sidecar.write_text("{}", encoding="utf-8")

            row = {
                "file_fingerprint": "fp1",
                "original_name": "book.pdf",
                "domain": "mathematics",
                "subject": "geometry",
                "sanitized_name": "book",
                "converted": 1,
                "embedded": 1,
            }
            registry = SimpleNamespace(reset_inator=unittest.mock.Mock())
            request = SimpleNamespace(
                app=SimpleNamespace(
                    state=SimpleNamespace(
                        file_registry=registry,
                        file_chunk_registry=SimpleNamespace(
                            delete_by_fingerprint=lambda _: 4
                        ),
                    )
                )
            )
            manager = SimpleNamespace(
                delete_by_fingerprint_all_collections=lambda _: 3
            )
            fake_paths = SimpleNamespace(
                kb_artifacts_path=lambda domain, subject, name: root / domain / subject / name
            )

            with (
                patch.object(routes, "KnowledgebaseManager", return_value=manager),
                patch.object(routes, "CerebrumPaths", return_value=fake_paths),
                patch.object(routes, "_enqueue", new_callable=AsyncMock) as enqueue,
            ):
                result = await routes.reprocess_file("fp1", request, row)

            self.assertEqual(result["status"], "queued")
            self.assertEqual(result["vectors_deleted"], 3)
            self.assertEqual(result["chunks_deleted"], 4)
            self.assertEqual(registry.reset_inator.call_count, 2)
            self.assertFalse(sidecar.exists())
            queued_row = enqueue.await_args.args[1]
            self.assertEqual(queued_row["converted"], 0)
            self.assertEqual(queued_row["embedded"], 0)


if __name__ == "__main__":
    unittest.main()
