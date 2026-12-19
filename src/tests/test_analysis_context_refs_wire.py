"""Wire-shape and hydration checks for analysis context refs.

Run from src/: `.venv/bin/python -m unittest tests.test_analysis_context_refs_wire`
"""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from langchain_core.documents import Document

from features.analysis.api import routes
from features.analysis.service.chunk_analyser import hydrate_context_refs
from features.cache.cache_inator import AnalysisCacheInator
from features.filesystem.paths import CerebrumPaths
from features.knowledgebase.api import routes as kb_routes
from features.vectorstore.service.retriever import build_grounded_context


class RefWireTests(unittest.TestCase):
    def test_visibility_anonymous_keeps_legacy_behaviour(self):
        refs = [
            {"file_fingerprint": "fp1", "chunk_index": 0},
            {"file_fingerprint": "fp2", "chunk_index": 1},
        ]
        self.assertEqual(
            routes._visible_context_refs(refs, None, []), refs
        )

    def test_visibility_drops_unreadable_fingerprints(self):
        refs = [
            {"file_fingerprint": "fp1", "chunk_index": 0},
            {"file_fingerprint": "fp2", "chunk_index": 1},
            {"kind": "note", "note_id": "n1"},
        ]
        with patch.object(
            routes.FileRegisterInator,
            "filter_visible",
            return_value=["fp1"],
        ):
            visible = routes._visible_context_refs(refs, "u1", ["org1"])
        self.assertEqual([r["file_fingerprint"] for r in visible], ["fp1"])

    def test_hydration_decodes_section_path(self):
        ref = {"file_fingerprint": "fp1", "chunk_index": 3}
        registry = SimpleNamespace(
            get_chunks=lambda pairs: {
                ("fp1", 3): {
                    "section_path": json.dumps(
                        [{"title": "Chapter 2"}, {"title": "Mitosis"}]
                    ),
                    "section_title": "Mitosis",
                    "chapter_title": "Chapter 2",
                }
            }
        )
        result = hydrate_context_refs([dict(ref)], registry)
        self.assertEqual(result[0]["section_path"], ["Chapter 2", "Mitosis"])
        self.assertEqual(result[0]["section_title"], "Mitosis")
        self.assertEqual(result[0]["chapter_title"], "Chapter 2")

    def test_collector_puts_refs_on_outer_chunk_only(self):
        note = SimpleNamespace(
            manifest=SimpleNamespace(
                page_order={"p1": 0}, overview={"note_overview": "ok"}
            )
        )
        page_analysis = {
            "content_version": 1.0,
            "cached_at": "now",
            "chunks": [
                {
                    "chunk_id": "c0",
                    "chunk_index": 0,
                    "findings": [{"type": "gap"}],
                    "context_refs": [{"file_fingerprint": "fp1", "chunk_index": 4}],
                }
            ],
        }
        with (
            patch.object(routes, "_note_exists", return_value=True),
            patch.object(routes, "_load_note_skip_ink", return_value=note),
            patch.object(routes, "read_page_analysis", return_value=page_analysis),
            patch.object(
                routes,
                "hydrate_context_refs",
                side_effect=lambda refs, registry: refs,
            ),
            patch.object(routes, "FileChunkRegisterInator"),
        ):
            data = routes._collect_page_analyses("b", "n", user_id=None, org_ids=[])
        outer = data["chunks"][0]
        self.assertEqual(outer["context_refs"][0]["chunk_index"], 4)
        self.assertNotIn("context_refs", outer["chunk_diagnostics"][0])


class GroundedContextHeadingFilterTests(unittest.TestCase):
    def _doc(self, content, chunk_index):
        return Document(
            page_content=content,
            metadata={
                "original_name": "textbook.pdf",
                "file_fingerprint": "fp1",
                "chunk_index": chunk_index,
            },
        )

    def test_heading_only_chunk_is_not_grounded(self):
        context, refs = build_grounded_context(
            [
                self._doc("### **A.3.3 Concurrency**", 274),
                self._doc("Mitosis has four stages.", 12),
            ],
            top_k=5,
        )

        self.assertEqual(len(refs), 1)
        self.assertEqual(refs[0]["chunk_index"], 12)
        self.assertNotIn("A.3.3 Concurrency", context)
        self.assertIn("Mitosis has four stages.", context)

    def test_heading_followed_by_prose_is_grounded(self):
        content = "### **A.3.3 Concurrency**\nThreads run in parallel."
        context, refs = build_grounded_context([self._doc(content, 274)], top_k=5)

        self.assertEqual(len(refs), 1)
        self.assertEqual(refs[0]["snippet"], content[:280])
        self.assertIn(content, context)

    def test_html_heading_only_chunk_is_not_grounded(self):
        context, refs = build_grounded_context(
            [self._doc("<h3>Concurrency</h3>", 274)], top_k=5
        )

        self.assertEqual(refs, [])
        self.assertEqual(context, "")


class ChunkedArtifactPathTests(unittest.TestCase):
    def test_chunked_file_lives_inside_the_artifact_directory(self):
        row = {
            "domain": "biology",
            "subject": "genetics",
            "sanitized_name": "example-paper",
        }
        expected = (
            CerebrumPaths().kb_artifacts_path("biology", "genetics", "example-paper")
            / "example-paper.chunked.md"
        )
        self.assertEqual(kb_routes._chunked_path(row), expected)


class ChunkTextRouteTests(unittest.IsolatedAsyncioTestCase):
    async def test_text_is_sliced_from_chunked_markdown(self):
        body = 'Mitosis has four stages: prophase, metaphase, anaphase, telophase.'
        prefix = '<!-- CHUNK_START -->'
        chunk = {
            "file_fingerprint": "fp1",
            "chunk_index": 2,
            "chunk_type": "text",
            "pdf_page_start": 7,
            "pdf_page_end": 8,
            "chapter_title": "Cell division",
            "section_title": "Mitosis",
            "section_path": None,
            "question_number": None,
            "marks": None,
            "zone": None,
            "byte_start": len(prefix.encode()),
            "byte_end": len(prefix.encode()) + len(body.encode()),
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifact_dir = root / "biology" / "genetics" / "example-paper"
            artifact_dir.mkdir(parents=True)
            (artifact_dir / "example-paper.chunked.md").write_bytes(
                (prefix + body + '<!-- CHUNK_END -->').encode('utf-8')
            )
            fake_paths = SimpleNamespace(
                kb_artifacts_path=lambda domain, subject, name: root / domain / subject / name
            )
            row = {
                "domain": "biology",
                "subject": "genetics",
                "sanitized_name": "example-paper",
            }
            request = SimpleNamespace(
                app=SimpleNamespace(
                    state=SimpleNamespace(
                        file_chunk_registry=SimpleNamespace(
                            get_chunk=lambda fp, idx: chunk
                        )
                    )
                )
            )
            with patch.object(kb_routes, "CerebrumPaths", return_value=fake_paths):
                result = await kb_routes.get_chunk(
                    "fp1", 2, request, text=True, row=row
                )
        self.assertEqual(result["content"], body)
        self.assertEqual(result["chunk_index"], 2)


class CacheOrderTests(unittest.TestCase):
    def test_chunk_files_are_ordered_numerically(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i in list(range(1, 11)):
                (root / f"chunk_{i}.json").write_text(
                    json.dumps(
                        {
                            "content_version": 1.0,
                            "analysis": {"chunk_diagnostics": [], "chunk_id": f"c{i}"},
                            "cached_at": "now",
                            "metadata": {},
                        }
                    ),
                    encoding="utf-8",
                )
            fake_paths = SimpleNamespace(note_analysis_dir=lambda **kwargs: root)
            with patch("features.cache.cache_inator.CerebrumPaths", return_value=fake_paths):
                cache = AnalysisCacheInator(bubble_id="b", note_id="n")
                result = cache.get_cached_analysis(content_version=1.0)
            self.assertEqual(
                [entry["chunk_id"] for entry in result],
                [f"chunk_{i}" for i in range(1, 11)],
            )


if __name__ == "__main__":
    unittest.main()
