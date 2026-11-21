import json
import logging
import os
from pathlib import Path
from typing import Any

from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings

from features.user.service.config import ConfigManager
from features.filesystem.paths import CerebrumPaths
from features.knowledgebase.repository.concept_index import ConceptIndexInator, concept_slug
from features.knowledgebase.repository.figure_registry import FigureRegisterInator
from features.knowledgebase.repository.file_chunk_registry import FileChunkRegisterInator
from features.notes.service.markdown_handler import MarkdownChunker
from features.vectorstore.service.embeddings import get_embeddings
from features.vectorstore.repository.faiss_store import delete_by_metadata as _shared_delete_by_metadata
from features.vectorstore.repository.faiss_store import delete_store as _shared_delete_store
from features.vectorstore.repository.faiss_store import get_or_create_store, iter_docs
from features.vectorstore.repository.faiss_store import save_store as _shared_save_store

os.makedirs("./logs", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler("logs/cerebrum_debug.log"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger("cerebrum")


class KnowledgebaseManager:
    """
    Manages FAISS vector store operations independent of specific documents.
    All actual load/save/iterate/delete logic lives in faiss_store_inator —
    this class is just domain/subject path resolution plus the KB-specific
    operations (cross-collection search, fingerprint lookup) built on top.
    """

    def __init__(self):
        self.archives_path = CerebrumPaths().kb_archives_path()
        embedding_model = ConfigManager().load_config().models.embedding_model
        if not embedding_model:
            raise ValueError("Embedding model not configured")
        self.embedding_model = embedding_model

    def _embeddings(self) -> OllamaEmbeddings:
        return get_embeddings(self.embedding_model)

    def _path(self, domain: str, subject: str) -> Path:
        return Path(self.archives_path) / domain / subject

    def get_store(
        self,
        collection_name: str,
        domain: str = "default",
        subject: str = "default",
    ) -> FAISS:
        """
        Note: unlike Chroma, a FAISS index folder holds exactly one store —
        domain/subject alone determines the path. collection_name no longer
        selects among multiple collections sharing a folder; it's kept for
        call-site/route compatibility with existing callers (all of which
        currently pass subject as collection_name) and logged if it diverges.
        """
        if collection_name != subject:
            logger.warning(
                f"get_store: collection_name={collection_name!r} differs from "
                f"subject={subject!r} — FAISS keys purely off domain/subject, "
                "so collection_name is being ignored here."
            )

        return get_or_create_store(self._path(domain, subject), self._embeddings())

    def save_store(self, store: FAISS, domain: str, subject: str) -> None:
        _shared_save_store(store, self._path(domain, subject))

    def list_all_collections(self) -> list[dict[str, Any]]:
        collections = []
        archives_root = Path(self.archives_path)

        for domain_path in archives_root.iterdir():
            if not domain_path.is_dir():
                continue

            for subject_path in domain_path.iterdir():
                if not subject_path.is_dir():
                    continue

                domain = domain_path.name
                subject = subject_path.name

                if (subject_path / "index.faiss").exists():
                    try:
                        store = self.get_store(subject, domain, subject)
                        count = len(store.index_to_docstore_id)

                        collections.append(
                            {
                                "domain": domain,
                                "subject": subject,
                                "collection_name": subject,
                                "path": str(subject_path),
                                "count": count,
                            }
                        )
                    except Exception as e:
                        logger.warning(
                            f"Failed to read collection at {subject_path}: {e}"
                        )

        return collections

    def get_collection_info(
        self,
        collection_name: str,
        domain: str = "default",
        subject: str = "default",
    ) -> dict[str, Any]:
        store = self.get_store(collection_name, domain, subject)

        try:
            count = len(store.index_to_docstore_id)
            sample_docs: list[dict] = []

            for doc_id, doc in list(iter_docs(store))[:24]:
                sample_docs.append(
                    {
                        "id": doc_id,
                        "content_preview": (
                            doc.page_content if doc.page_content else ""
                        ),
                        "metadata": doc.metadata or {},
                    }
                )

            return {
                "collection_name": collection_name,
                "domain": domain,
                "subject": subject,
                "count": count,
                # FAISS has no collection-level metadata dict the way Chroma
                # does, so this key is intentionally dropped rather than faked.
                "sample_documents": sample_docs,
            }

        except Exception:
            logger.exception(
                "Failed to get collection info",
                extra={
                    "collection": collection_name,
                    "domain": domain,
                    "subject": subject,
                },
            )
            raise

    def search_across_collections(
        self,
        query: str,
        domains: list[str] | None = None,
        subjects: list[str] | None = None,
        k: int = 5,
    ) -> list[dict[str, Any]]:
        """Top-k chunks for `query` across every visible collection, sorted
        BEST-FIRST by `distance` (FAISS IndexFlatL2 — lower is closer).

        Each result carries `distance: float` alongside content/metadata, so
        callers can apply a relevance floor instead of trusting that
        everything returned is worth using. The cross-collection sort is part
        of the contract: collection iteration order is directory order, so
        unsorted position says nothing about relevance (kb_source rank scores
        and both other callers assume closest-first).
        """
        all_collections = self.list_all_collections()
        results = []

        for coll_info in all_collections:
            if domains and coll_info["domain"] not in domains:
                continue
            if subjects and coll_info["subject"] not in subjects:
                continue

            try:
                store = self.get_store(
                    coll_info["collection_name"],
                    coll_info["domain"],
                    coll_info["subject"],
                )
                docs = store.similarity_search_with_score(query, k=k)

                for doc, distance in docs:
                    results.append(
                        {
                            "domain": coll_info["domain"],
                            "subject": coll_info["subject"],
                            "collection": coll_info["collection_name"],
                            "content": doc.page_content,
                            "metadata": doc.metadata,
                            "distance": float(distance),
                        }
                    )
            except Exception as e:
                logger.warning(
                    f"Failed to search in {coll_info['domain']}/{coll_info['subject']}: {e}"
                )

        results.sort(key=lambda r: r["distance"])
        return results

    def delete_collection(
        self,
        collection_name: str,
        domain: str = "default",
        subject: str = "default",
    ) -> None:
        _shared_delete_store(self._path(domain, subject))
        logger.info(f"Deleted collection {domain}/{subject}/{collection_name}")

    def delete_by_metadata(
        self,
        collection_name: str,
        metadata_filter: dict[str, Any],
        domain: str = "default",
        subject: str = "default",
    ) -> int:
        store = self.get_store(collection_name, domain, subject)
        count = _shared_delete_by_metadata(
            store, self._path(domain, subject), metadata_filter
        )
        if count:
            logger.info(f"Deleted {count} documents matching filter: {metadata_filter}")
        else:
            logger.info("No documents matched the filter")
        return count

    def get_documents_by_fingerprint(self, fingerprint: str) -> list[dict[str, Any]]:
        all_collections = self.list_all_collections()
        documents = []

        for coll_info in all_collections:
            try:
                store = self.get_store(
                    coll_info["collection_name"],
                    coll_info["domain"],
                    coll_info["subject"],
                )

                for doc_id, doc in iter_docs(store):
                    # matches EmbeddInator.doc_metadata's "file_fingerprint" key
                    if (doc.metadata or {}).get("file_fingerprint") == fingerprint:
                        documents.append(
                            {
                                "id": doc_id,
                                "domain": coll_info["domain"],
                                "subject": coll_info["subject"],
                                "collection": coll_info["collection_name"],
                                "content": doc.page_content,
                                "metadata": doc.metadata or {},
                            }
                        )
            except Exception as e:
                logger.warning(
                    f"Failed to search in {coll_info['domain']}/{coll_info['subject']}: {e}"
                )

        return documents

    def delete_by_fingerprint_all_collections(self, fingerprint: str) -> int:
        total_deleted = 0
        all_collections = self.list_all_collections()

        for coll_info in all_collections:
            try:
                count = self.delete_by_metadata(
                    coll_info["collection_name"],
                    {"file_fingerprint": fingerprint},
                    coll_info["domain"],
                    coll_info["subject"],
                )
                total_deleted += count
            except Exception as e:
                logger.warning(
                    f"Failed to delete from {coll_info['domain']}/{coll_info['subject']}: {e}"
                )

        logger.info(f"Total deleted across all collections: {total_deleted}")
        return total_deleted


class FileMarkdownChunker(MarkdownChunker):
    """
    Chunks markdown files from knowledgebase
    """

    def __init__(self) -> None:
        super().__init__()
        self.file_chunk_registry = FileChunkRegisterInator()
        self.figure_registry = FigureRegisterInator()
        self.concept_index = ConceptIndexInator()

    def chunk(
        self,
        markdown_path: Path,
        file_fingerprint: str,
        doc_type: str | None = None,
    ) -> Path:
        markdown_text = markdown_path.read_text(encoding="utf-8")

        offsets_path = markdown_path.with_suffix("").with_suffix(".pageoffsets.json")
        page_offsets = None
        if offsets_path.exists():
            raw = json.loads(offsets_path.read_text(encoding="utf-8"))
            page_offsets = [tuple(row) for row in raw]
        else:
            logger.warning(
                f"No page-offset sidecar found at {offsets_path} — pdf_page fields will be null"
            )

        toc_path = markdown_path.with_suffix("").with_suffix(".toc.json")
        toc = None
        if toc_path.exists():
            toc = json.loads(toc_path.read_text(encoding="utf-8"))
        else:
            logger.warning(
                f"No TOC sidecar found at {toc_path} — section fields will be null"
            )

        annotated_md, registry_rows, processed_chunks = self.chunk_markdown(
            markdown_text,
            file_fingerprint=file_fingerprint,
            page_offsets=page_offsets,
            toc=toc,
            exam_mode=(doc_type == "exam_paper"),
        )

        chunked_path = markdown_path.with_name(markdown_path.stem + ".chunked.md")
        chunked_path.write_text(annotated_md, encoding="utf-8")

        self.file_chunk_registry.register_chunks(registry_rows)

        # Register figures from the converter's sidecar (bbox + caption),
        # keyed by the same file_fingerprint the chunks use.
        figures_path = markdown_path.with_suffix("").with_suffix(".figures.json")
        if figures_path.exists():
            figures = json.loads(figures_path.read_text(encoding="utf-8"))
            if figures:
                self.figure_registry.register_figures(
                    [
                        (
                            file_fingerprint,
                            fig["figure_index"],
                            fig["pdf_page"],
                            json.dumps(fig["bbox"]),
                            fig.get("caption"),
                        )
                        for fig in figures
                    ]
                )

        # Harvest glossary term/definition pairs as free concept seeds.
        self._seed_glossary_concepts(file_fingerprint, processed_chunks)

        return chunked_path

    def _seed_glossary_concepts(self, file_fingerprint: str, processed_chunks):
        """Parse term/definition pairs out of glossary-zone chunks and store
        them as concept seeds (source='glossary'). Deterministic, no LLM."""
        concept_rows = []
        for chunk in processed_chunks:
            if chunk.metadata.get("zone") != "glossary":
                continue
            chunk_index = chunk.metadata.get("chunk_index")
            pdf_page = chunk.metadata.get("pdf_page_start")
            for term, definition in self._parse_glossary_entries(chunk.page_content):
                concept_rows.append(
                    (
                        file_fingerprint,
                        term,
                        concept_slug(term),
                        definition,
                        "glossary",
                        chunk_index,
                        pdf_page,
                    )
                )
        if concept_rows:
            self.concept_index.add_concepts(concept_rows)
            logger.info(
                f"Seeded {len(concept_rows)} glossary concepts for {file_fingerprint}"
            )
