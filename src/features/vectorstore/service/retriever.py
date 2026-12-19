import json
import logging
import os
from pathlib import Path

from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings

from features.heading_filter import is_heading_only
from features.user.service.config import ConfigManager, should_use_cloud
from features.knowledgebase.service.file_index import knowledgebase_index_inator
from features.ollama_compat.invoker_inator import ollama_cloud_call, ollama_local_call
from features.vectorstore.models.query import TranslatedQuery
from features.vectorstore.service.embeddings import get_embeddings
from features.vectorstore.repository.faiss_store import get_or_create_store, iter_docs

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


def _dedupe_docs(docs: list[Document]) -> list[Document]:
    """Drop duplicate chunk contents, preserving first-seen order."""
    seen: set[str] = set()
    dedup: list[Document] = []
    for doc in docs:
        if doc.page_content not in seen:
            seen.add(doc.page_content)
            dedup.append(doc)
    return dedup


def build_grounded_context(
    docs: list[Document], top_k: int
) -> tuple[str, list[dict]]:
    """Format retrieved chunks as (prompt context, provenance refs).

    One implementation for every grounded consumer: note analysis and chat
    both need the same dedupe + `[REF n | Source ...]` header + provenance
    shape. Duplicating this is how the two paths drift and citations stop
    resolving.

    `refs` is the authoritative location record — it carries the source name
    plus whatever join keys/coordinates the embedding stored
    (`file_fingerprint`/`chunk_index`, PDF pages, byte offsets). It is an
    input fact, never something a later synthesis pass rewrites.
    """
    dedup = _dedupe_docs(docs)
    logger.info("[CONTEXT] %d unique docs (from %d)", len(dedup), len(docs))

    refs: list[dict] = []
    parts: list[str] = []
    skipped_headings = 0

    for doc in dedup[:top_k]:
        md = doc.metadata or {}
        content = doc.page_content
        # only strip a leading annotation, not any "-->" in the text
        if content.lstrip().startswith("<!--") and "-->" in content:
            content = content[content.index("-->") + 3 :].strip()
        if not content:
            continue
        if is_heading_only(content):
            skipped_headings += 1
            continue

        ref_no = len(parts) + 1  # stays contiguous even if a doc is skipped
        # `original_name` is what the vector store actually writes; the legacy
        # `source`/`title`/`chunk_id` keys are kept as fallbacks for docs
        # embedded before this was the shape. Anything else is not a source
        # name — don't invent a plausible-looking one.
        source = (
            md.get("original_name")
            or md.get("source")
            or md.get("title")
            or md.get("chunk_id")
        )
        location = {
            k: md[k]
            for k in ("pdf_page_start", "pdf_page_end", "byte_start", "byte_end")
            if md.get(k) is not None
        }
        # The durable identity of a retrieved chunk: the pair
        # /kb/locate/{file_fingerprint}/{chunk_index} resolves back to the
        # source document. Carried on every ref so a consumer can re-resolve
        # the page even if the coordinate snapshot below is absent.
        join_key = {
            k: md[k]
            for k in ("file_fingerprint", "chunk_index")
            if md.get(k) is not None
        }
        # Note-scoped chat adds the learner's own note as a source. It has no
        # fingerprint/chunk coordinates — it is addressable by note_id — so
        # carry the discriminator explicitly instead of pretending it is an
        # unresolved KB chunk.
        origin = {
            k: md[k]
            for k in ("kind", "note_id")
            if md.get(k) is not None
        }
        ref = {
            "ref": ref_no,
            "source": source or f"ref_{ref_no}",
            # The passage itself. Consumers that persist refs (note analysis →
            # suggested readings) can show *why* a document was surfaced
            # without re-scanning every vector store to re-fetch the chunk.
            # This is a preview, not the readable chunk; full text is resolved
            # from the chunked markdown via (file_fingerprint, chunk_index).
            "snippet": content[:280],
            **join_key,
            **location,
            **origin,
        }
        # A ref that carries neither a join key, coordinates, nor a note id
        # can't be resolved by the reader — flag it rather than let it pass
        # as a usable provenance record.
        if not join_key and not location and not ref.get("note_id"):
            ref["unresolved"] = True
        refs.append(ref)

        header = f"[REF {ref_no} | Source: {source or 'unknown'}"
        if "pdf_page_start" in location:
            header += f" | Page: {location['pdf_page_start']}-{location.get('pdf_page_end', location['pdf_page_start'])}"
        if "byte_start" in location:
            header += (
                f" | Bytes: {location['byte_start']}-{location.get('byte_end')}"
            )
        header += "]"
        parts.append(f"{header}\n{content}")

    if skipped_headings:
        logger.info(
            "[CONTEXT] skipped %d heading-only chunk(s) with no readable text",
            skipped_headings,
        )
    return "\n\n---\n\n".join(parts), refs


# WARN: THIS FILE IS USED FOR CHATTING, NOT DOC ANALYSIS
class RetrieverInator:
    """
    Generic RAG retriever. Accepts any filled *_to_query prompt,
    translates it into structured archive queries, and retrieves
    relevant chunks from FAISS vector stores.
    LLM generation is handled externally via ollama_local_call.
    """

    def __init__(self, archives_root: str, embedding_model: str) -> None:
        self.archives_root = archives_root
        self.embedding_model = get_embeddings(embedding_model)
        self.constructed_query = {}
        self.subqueries = []
        # Stores touched by the last retrieval. The context selector resolves
        # neighbor chunks from their in-memory docstores, so they must outlive
        # the retrieval call.
        self._stores: list = []
        self._doc_index: dict[tuple[str, int], Document] | None = None

    def _reset_store_state(self) -> None:
        self._stores = []
        self._doc_index = None

    def _build_doc_index(self) -> dict[tuple[str, int], Document]:
        """Index every embedded doc by (file_fingerprint, chunk_index).

        Neighbor expansion asks for a handful of specific chunks. Scanning the
        docstore once per request is cheaper and simpler than re-reading the
        chunked markdown artifact, and it works for any source collection.
        """
        if self._doc_index is not None:
            return self._doc_index

        index: dict[tuple[str, int], Document] = {}
        for store in self._stores:
            for _, doc in iter_docs(store):
                metadata = doc.metadata or {}
                fingerprint = metadata.get("file_fingerprint")
                chunk_index = metadata.get("chunk_index")
                if fingerprint is None or chunk_index is None:
                    continue
                try:
                    key = (str(fingerprint), int(chunk_index))
                except (TypeError, ValueError):
                    continue
                index[key] = doc

        self._doc_index = index
        return index

    def resolve_neighbor(
        self, file_fingerprint: str, chunk_index: int
    ) -> Document | None:
        """Resolve one embedded chunk for neighbor expansion."""
        try:
            key = (str(file_fingerprint), int(chunk_index))
        except (TypeError, ValueError):
            return None
        return self._build_doc_index().get(key)

    def resolve_refs(
        self, refs: list[tuple[str, int]]
    ) -> dict[tuple[str, int], Document]:
        """Resolve provenance refs across every collection.

        `resolve_neighbor` only sees the stores touched by the last query,
        which is correct for neighbor expansion but wrong for persisted note
        analysis refs: those can point at collections this query didn't route
        to. Note-scoped chat therefore needs a one-pass index over all
        collections. Call this *after* selection so resetting the store state
        doesn't drop the stores the selector still needs.
        """
        wanted = {
            (str(fingerprint), int(chunk_index))
            for fingerprint, chunk_index in refs
            if fingerprint is not None and chunk_index is not None
        }
        if not wanted:
            return {}

        self._reset_store_state()
        available_stores, _ = knowledgebase_index_inator(
            Path(self.archives_root)
        )
        for domain in available_stores["domains"]:
            for subject in available_stores["subjects"]:
                path = Path(self.archives_root) / domain / subject
                if not (path / "index.faiss").exists():
                    continue
                try:
                    self._stores.append(
                        get_or_create_store(path, self.embedding_model)
                    )
                except Exception as e:
                    logger.warning(
                        "Failed to open store %s/%s for ref resolution: %s",
                        domain,
                        subject,
                        e,
                    )

        index = self._build_doc_index()
        return {ref: index[ref] for ref in wanted if ref in index}

    def translator_inator(
        self, filled_prompt: str, user_query: str | None = None
    ) -> TranslatedQuery:
        """
        Generic translator — accepts any pre-filled *_to_query prompt
        and returns a structured TranslatedQuery.

        The caller is responsible for choosing the right prompt
        (rose_query_translator, rose_analysis_to_query, rose_note_to_query,
        etc.). If `user_query` is passed, `rose_query_translator` is filled
        here in one pass so a brace in the user's text cannot trigger a second
        placeholder substitution. Other callers pass an already-filled prompt.
        """
        available_stores, _ = knowledgebase_index_inator(Path(self.archives_root))

        if user_query is not None:
            filled_prompt = filled_prompt.format(
                user_query=user_query, available_stores=available_stores
            )
        elif "{available_stores}" in filled_prompt:
            # Only the dict is useful to the model; passing the whole
            # (dict, files) tuple leaked the file list into the prompt.
            filled_prompt = filled_prompt.replace(
                "{available_stores}", str(available_stores)
            )

        # Translation is a structured-output call, so it must honour the same
        # local/cloud split as every other LLM path. Before this it always hit
        # local Ollama, which made retrieval fail outright in cloud-only setups.
        if should_use_cloud(ConfigManager().load_config()):
            parsed = ollama_cloud_call(filled_prompt, TranslatedQuery.schema())
            logger.info(f"Raw translated query (cloud): {parsed!r}")
        else:
            raw = ollama_local_call(filled_prompt, TranslatedQuery.schema())
            logger.info(f"Raw translated query: {raw!r}")
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                raise ValueError(
                    f"ollama_local_call did not return valid JSON: {raw}"
                )

        return TranslatedQuery(**parsed)

    def constructor_inator(self, translated_query: TranslatedQuery) -> dict:
        """Construct valid archive paths from a translated query."""
        available_stores, _ = knowledgebase_index_inator(Path(self.archives_root))
        valid_paths = {
            (domain, subject)
            for domain in available_stores["domains"]
            for subject in available_stores["subjects"]
        }

        self.constructed_query = {"routes": []}

        for subquery in translated_query.subqueries:
            domain = subquery.domain
            subject = subquery.subject

            if not domain or not subject:
                logger.warning("Skipping subquery with missing domain/subject")
                continue

            if (domain, subject) not in valid_paths:
                logger.warning(
                    f"Invalid domain/subject pair: ({domain}, {subject}) - skipping"
                )
                continue

            path = Path(self.archives_root) / domain / subject
            # domains/subjects are collected independently, so their cross
            # product contains paths that don't exist. Retrieving against one
            # would make get_or_create_store() silently create an empty store
            # on disk. Only route to a collection that actually has an index.
            if not (path / "index.faiss").exists():
                logger.warning(
                    f"No index at ({domain}, {subject}) - skipping"
                )
                continue
            self.constructed_query["routes"].append(
                {"subquery": subquery, "path": str(path)}
            )

        logger.info(f"Constructed {len(self.constructed_query['routes'])} valid routes")
        return self.constructed_query

    def retrieve_inator(
        self, k: int = 3, fetch_k: int | None = None
    ) -> list[list]:
        """Query FAISS archives and return retrieved document chunks.

        `k` is the candidate count, not the final context size. Chat asks for
        a wider candidate set and lets `ContextSelectorInator` pick from it.
        """
        self.subqueries = []
        self._reset_store_state()
        fetch_k = fetch_k or max(k * 2, 15)

        for route in self.constructed_query.get("routes", []):
            store = get_or_create_store(Path(route["path"]), self.embedding_model)
            self._stores.append(store)
            retriever = store.as_retriever(
                search_type="mmr",
                search_kwargs={"k": k, "fetch_k": fetch_k},
            )
            result = retriever.invoke(route["subquery"].text)
            self.subqueries.append(result)
            logger.info(
                f"Retrieved {len(result)} chunks from '{route['subquery'].subject}'"
            )

        return self.subqueries

    def context_inator(self, top_k: int = 3) -> list[str]:
        """
        Flatten, deduplicate, and return top-k chunk contents as plain strings.
        Ready to be injected as context into an ollama_local_call prompt.
        """
        flat_docs = [doc for docs in self.subqueries for doc in docs]
        selected = [doc.page_content for doc in _dedupe_docs(flat_docs)[:top_k]]
        logger.info(f"Returning {len(selected)} deduplicated chunks")
        return selected

    def retrieve_direct_inator(self, query_text: str, k: int = 5) -> list[Document]:
        """Raw-query retrieval across every existing collection.

        No query translation / LLM call. Fallback for chat when translation
        fails or yields no valid routes. Only reads collections that have an
        index on disk — never creates one.
        """
        available_stores, _ = knowledgebase_index_inator(Path(self.archives_root))
        docs: list[Document] = []
        self._reset_store_state()

        for domain in available_stores["domains"]:
            for subject in available_stores["subjects"]:
                path = Path(self.archives_root) / domain / subject
                if not (path / "index.faiss").exists():
                    continue
                try:
                    store = get_or_create_store(path, self.embedding_model)
                    self._stores.append(store)
                    docs.extend(store.similarity_search(query_text, k=k))
                except Exception as e:
                    logger.warning(
                        "Direct retrieval failed for %s/%s: %s", domain, subject, e
                    )

        return docs
