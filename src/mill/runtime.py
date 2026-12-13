"""Long-lived Mill runtime: settings + warmed embeddings, index, and chat client.

Construct once at app startup. Call `warmup` (or the `ensure_*` helpers) before
serving questions. Batch 3 wires retrieve/ask through this object so resources
are not rebuilt per turn.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import chromadb
from chromadb.config import Settings as ChromaSettings
from openai import OpenAI

from grain.embeddings import LocalEmbeddings
from grain.lexical import LexicalIndex
from grain.rerank import LocalReranker
from mill.budget import ContextProfile, context_profile_for
from mill.config import ChatProbe, Settings, probe_chat


StatusFn = Callable[[str], None]


@dataclass
class WarmupReport:
    """What `Mill.warmup` finished (and what failed)."""

    chat_requested: bool = False
    chat_ok: bool = False
    embeddings_ok: bool = False
    reranker_ok: bool = False
    index_ok: bool = False
    index_count: int | None = None
    served_model: str | None = None
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        if self.errors:
            return False
        if self.chat_requested and not self.chat_ok:
            return False
        return self.embeddings_ok and self.index_ok


class Mill:
    """Process-scoped resources for grain + mill.

    `settings` may start with `llm_model="auto"`. After a successful chat probe,
    it holds the resolved model id and thinking budget.
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._embeddings: LocalEmbeddings | None = None
        self._reranker: LocalReranker | None = None
        self._lexical: LexicalIndex | None = None
        self._chroma: chromadb.PersistentClient | None = None
        self._collection: chromadb.Collection | None = None
        self._llm: OpenAI | None = None
        self._profile: ContextProfile | None = None
        self._profile_resolved = False
        self._chat_probed = False

    @property
    def settings(self) -> Settings:
        return self._settings

    @property
    def chat_ready(self) -> bool:
        return self._chat_probed and self._llm is not None

    @property
    def embeddings_ready(self) -> bool:
        return self._embeddings is not None

    @property
    def reranker_ready(self) -> bool:
        return self._reranker is not None

    @property
    def index_ready(self) -> bool:
        return self._collection is not None

    @property
    def profile(self) -> ContextProfile | None:
        if not self._profile_resolved:
            self._profile = context_profile_for(self._settings)
            self._profile_resolved = True
        return self._profile

    def warmup(
        self,
        *,
        chat: bool | None = None,
        embeddings: bool = True,
        index: bool = True,
        reranker: bool | None = None,
        discover_chat: bool = False,
        on_status: StatusFn | None = None,
    ) -> WarmupReport:
        """Load requested resources once. Chat LLM is opt-in (off unless configured or requested)."""

        def status(text: str) -> None:
            if on_status is not None:
                on_status(text)

        want_chat = bool(self._settings.llm_stages) if chat is None else bool(chat)
        report = WarmupReport(chat_requested=want_chat)
        want_reranker = (
            bool(embeddings and self._settings.reranker_model)
            if reranker is None
            else bool(reranker and self._settings.reranker_model)
        )

        if want_chat:
            status("Checking chat server…")
            try:
                self.ensure_chat(discover=discover_chat)
                report.chat_ok = True
                report.served_model = self._settings.llm_model
                status(f"Chat ready ({self._settings.llm_model}).")
            except Exception as exc:
                report.errors.append(f"chat: {exc}")
                status(f"Chat unavailable: {exc}")

        if embeddings:
            status("Loading embeddings…")
            try:
                self.ensure_embeddings()
                report.embeddings_ok = True
                status(f"Embeddings ready ({self._settings.embedding_model}).")
            except Exception as exc:
                report.errors.append(f"embeddings: {exc}")
                status(f"Embeddings failed: {exc}")

        if want_reranker:
            status("Loading reranker…")
            try:
                self.ensure_reranker()
                report.reranker_ok = True
                status(f"Reranker ready ({self._settings.reranker_model}).")
            except Exception as exc:
                report.errors.append(f"reranker: {exc}")
                status(f"Reranker failed: {exc}")

        if index:
            status("Opening index…")
            try:
                collection = self.ensure_index()
                report.index_ok = True
                report.index_count = collection.count()
                status(f"Index ready ({report.index_count} chunks).")
            except Exception as exc:
                report.errors.append(f"index: {exc}")
                status(f"Index failed: {exc}")

        return report

    def ensure_chat(self, *, discover: bool = False) -> OpenAI:
        """Probe the chat endpoint, resolve `auto` model, cache one OpenAI client."""
        if self._llm is not None and self._chat_probed:
            return self._llm

        probe: ChatProbe = probe_chat(self._settings, discover=discover)
        if not probe.ok or probe.settings is None:
            raise RuntimeError(probe.error or "Chat probe failed")

        self._settings = probe.settings
        self._profile = context_profile_for(self._settings)
        self._profile_resolved = True
        self._llm = OpenAI(
            base_url=self._settings.openai_base_url,
            api_key=self._settings.openai_api_key,
        )
        self._chat_probed = True
        return self._llm

    def ensure_embeddings(self) -> LocalEmbeddings:
        if self._embeddings is None:
            self._embeddings = LocalEmbeddings(self._settings)
        return self._embeddings

    def ensure_reranker(self) -> LocalReranker | None:
        if not self._settings.reranker_model:
            return None
        if self._reranker is None:
            self._reranker = LocalReranker(self._settings)
        return self._reranker

    def ensure_index(self) -> chromadb.Collection:
        if self._collection is not None:
            return self._collection
        self._settings.chroma_dir.mkdir(parents=True, exist_ok=True)
        if self._chroma is None:
            self._chroma = chromadb.PersistentClient(
                path=str(self._settings.chroma_dir),
                settings=ChromaSettings(anonymized_telemetry=False),
            )
        self._collection = self._chroma.get_or_create_collection(
            name=self._settings.collection_name,
            embedding_function=None,
        )
        return self._collection

    def ensure_lexical(self) -> LexicalIndex:
        if self._lexical is None:
            self._lexical = LexicalIndex.from_collection(self.ensure_index())
        return self._lexical

    def reset_index_handle(self) -> None:
        """Drop cached collection + lexical index after a rebuild so the next ensure reopens them."""
        self._collection = None
        self._lexical = None

    @property
    def embeddings(self) -> LocalEmbeddings:
        return self.ensure_embeddings()

    @property
    def reranker(self) -> LocalReranker | None:
        return self.ensure_reranker()

    @property
    def collection(self) -> chromadb.Collection:
        return self.ensure_index()

    @property
    def lexical(self) -> LexicalIndex:
        return self.ensure_lexical()

    @property
    def llm(self) -> OpenAI:
        return self.ensure_chat()

    def retrieve(self, question: str, *, k: int | None = None) -> list[dict]:
        """Raw hybrid retrieval hits (vector + BM25 + exact tokens), before rerank."""
        from grain.retrieve import retrieve

        return retrieve(
            self.settings,
            question,
            k=k,
            embeddings=self.embeddings,
            collection=self.collection,
            lexical=self.lexical,
        )

    def query(
        self,
        text: str,
        *,
        k: int | None = None,
        top_n: int | None = None,
        include_text: bool = False,
        llm_stages: tuple[str, ...] | None = None,
        write_run: bool = True,
        on_status: StatusFn | None = None,
    ):
        """Primary Mill contract: retrieve → filter → rerank → [opt-in LLM] → QueryResult."""
        from mill.pipeline import run_query

        return run_query(
            self,
            text,
            k=k,
            top_n=top_n,
            include_text=include_text,
            llm_stages=llm_stages,
            write_run=write_run,
            on_status=on_status,
        )

    def resolve(self, ids: list[str]) -> list[dict]:
        """Load full Spans by durable id. No embedding, no LLM. Missing ids omitted."""
        if not ids:
            return []
        collection = self.ensure_index()
        # Preserve caller order; Chroma may reorder.
        wanted = list(dict.fromkeys(ids))
        found = collection.get(ids=wanted, include=["documents", "metadatas"])
        by_id: dict[str, dict] = {}
        for cid, doc, meta in zip(
            found.get("ids") or [],
            found.get("documents") or [],
            found.get("metadatas") or [],
        ):
            if not cid or not doc:
                continue
            by_id[cid] = {
                "id": cid,
                "text": doc,
                "metadata": meta or {},
            }
        return [by_id[cid] for cid in wanted if cid in by_id]

    def resolve_one(self, span: str) -> dict | None:
        hits = self.resolve([span])
        return hits[0] if hits else None

    def ingest(
        self,
        *,
        rebuild: bool = False,
        paths=None,
        on_status: StatusFn | None = None,
    ) -> int:
        """Index grain using warmed embeddings; refresh collection handle after rebuild."""
        from grain.ingest import ingest

        written = ingest(
            self.settings,
            rebuild=rebuild,
            paths=paths,
            on_status=on_status,
            embeddings=self.embeddings,
        )
        if rebuild:
            self.reset_index_handle()
        return written
