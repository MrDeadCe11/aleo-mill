"""Long-lived Mill runtime: settings + warmed embeddings, reranker, SpanStore, and optional LLM client.

Construct once at app startup. Call `warmup` (or the `ensure_*` helpers) before
serving queries.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace

from openai import OpenAI

from grain.embeddings import LocalEmbeddings
from grain.procenv import apply_offline_env
from grain.needles import (
    NeedleOverrides,
    apply_needles,
    discover_needles,
    load_applied_phrases,
    load_overrides,
    write_discovered,
)
from grain.rerank import LocalReranker
from grain.store import SpanStore, open_store
from mill.budget import ContextProfile, context_profile_for
from mill.config import (
    ChatProbe,
    Settings,
    apply_query_overrides,
    check_llm_endpoint,
    llm_http_client,
    probe_chat,
    sdk_api_key,
)


from mill.progress import ProgressFn, StatusFn, notify


def _store_identity(settings: Settings) -> tuple[object, ...]:
    return (
        str(settings.lance_dir),
        str(settings.collection_name),
        str(getattr(settings, "corpus_id", "") or ""),
        str(settings.store_backend),
        str(settings.raw_docs_dir),
        str(settings.embedding_model),
        int(settings.chunk_size),
        int(settings.chunk_overlap),
        tuple(getattr(settings, "readers", ()) or ()),
        tuple(getattr(settings, "readers_disable", ()) or ()),
        str(getattr(settings, "pdf_reader_fallback", "") or ""),
        tuple(settings.language_packs),
        tuple(settings.context_packs),
    )


def _rebind_store(store: SpanStore, settings: Settings) -> None:
    rebind = getattr(store, "rebind", None)
    if callable(rebind) and hasattr(store, "corpus_id"):
        # MagicMock grows attributes on access; only CorpusStore exposes rebind
        # as a real method on the class.
        if type(store).__name__ == "CorpusStore" or type(store).__module__.endswith(
            "corpus"
        ):
            rebind(settings)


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


def _chat_config(settings: Settings) -> tuple[object, ...]:
    """Configured chat connection, before a probe resolves `auto` or discovers a port."""
    return (
        settings.openai_base_url.strip().rstrip("/"),
        settings.openai_api_key,
        settings.llm_model.strip().lower(),
        settings.llm_allow_remote,
    )


class Mill:
    """Process-scoped resources for grain + mill.

    `settings` may start with `llm_model="auto"`. After a successful chat probe,
    it holds the resolved model id and thinking budget.
    """

    def __init__(self, settings: Settings) -> None:
        from grain.packs import hygiene_from_settings

        self._settings = settings
        self._hygiene = hygiene_from_settings(settings)
        apply_offline_env(settings.allow_external_calls)
        self._embeddings: LocalEmbeddings | None = None
        self._reranker: LocalReranker | None = None
        self._store: SpanStore | None = None
        self._llm: OpenAI | None = None
        self._profile: ContextProfile | None = None
        self._profile_resolved = False
        self._chat_probed = False
        self._chat_config: tuple[object, ...] | None = None
        self._needle_overrides: NeedleOverrides | None = None
        self._needle_phrases: list[str] | None = None

    @property
    def settings(self) -> Settings:
        return self._settings

    @property
    def hygiene(self):
        return self._hygiene

    def apply_settings(self, settings: Settings) -> None:
        """Swap query-time settings. Corpus identity changes drop the store and caches."""
        from grain.packs import hygiene_from_settings

        incoming = settings
        if self._chat_probed:
            if _chat_config(incoming) == self._chat_config:
                incoming = replace(
                    incoming,
                    llm_model=self._settings.llm_model,
                    llm_thinking_budget=self._settings.llm_thinking_budget,
                    openai_base_url=self._settings.openai_base_url,
                    openai_api_key=self._settings.openai_api_key,
                )
            else:
                self._close_handle(self._llm)
                self._llm = None
                self._chat_probed = False
                self._chat_config = None
        if _store_identity(incoming) != _store_identity(self._settings):
            self._close_handle(self._store)
            self._store = None
            self._embeddings = None
            self._needle_overrides = None
            self._needle_phrases = None
        self._settings = incoming
        self._hygiene = hygiene_from_settings(incoming)
        apply_offline_env(incoming.allow_external_calls)
        self._profile_resolved = False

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
        return self._store is not None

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
        on_progress: ProgressFn | None = None,
    ) -> WarmupReport:
        """Load requested resources once. Chat LLM is opt-in (off unless configured or requested)."""

        want_chat = bool(self._settings.llm_stages) if chat is None else bool(chat)
        report = WarmupReport(chat_requested=want_chat)
        want_reranker = (
            bool(embeddings and self._settings.reranker_model)
            if reranker is None
            else bool(reranker and self._settings.reranker_model)
        )
        steps = [
            name
            for name, enabled in (
                ("chat", want_chat),
                ("embeddings", embeddings),
                ("reranker", want_reranker),
                ("index", index),
            )
            if enabled
        ]
        total = max(len(steps), 1)
        done = 0

        def status(text: str) -> None:
            notify(
                on_status,
                on_progress,
                current=done,
                total=total,
                message=text,
                stage="Warmup",
            )

        if want_chat:
            status("Checking chat server…")
            try:
                self.ensure_chat(discover=discover_chat)
                report.chat_ok = True
                report.served_model = self._settings.llm_model
                done += 1
                status(f"Chat ready ({self._settings.llm_model}).")
            except Exception as exc:
                done += 1
                report.errors.append(f"chat: {exc}")
                status(f"Chat unavailable: {exc}")

        if embeddings:
            status("Loading embeddings…")
            try:
                self.ensure_embeddings()
                report.embeddings_ok = True
                done += 1
                status(f"Embeddings ready ({self._settings.embedding_model}).")
            except Exception as exc:
                done += 1
                report.errors.append(f"embeddings: {exc}")
                status(f"Embeddings failed: {exc}")

        if want_reranker:
            status("Loading reranker…")
            try:
                self.ensure_reranker()
                report.reranker_ok = True
                done += 1
                status(f"Reranker ready ({self._settings.reranker_model}).")
            except Exception as exc:
                done += 1
                report.errors.append(f"reranker: {exc}")
                status(f"Reranker failed: {exc}")

        if index:
            status(f"Opening {self._settings.store_backend} index…")
            try:
                store = self.ensure_store()
                report.index_ok = True
                report.index_count = store.count()
                done += 1
                status(
                    f"Index ready ({store.backend}, {report.index_count} chunks)."
                )
            except Exception as exc:
                done += 1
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

        base_url = check_llm_endpoint(probe.settings.openai_base_url, self._settings)
        self._chat_config = _chat_config(self._settings)
        self._settings = probe.settings
        self._profile = context_profile_for(self._settings)
        self._profile_resolved = True
        self._llm = OpenAI(
            base_url=base_url,
            api_key=sdk_api_key(self._settings.openai_api_key),
            http_client=llm_http_client(),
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

    def ensure_store(self) -> SpanStore:
        if self._store is not None:
            _rebind_store(self._store, self._settings)
            return self._store
        self._store = open_store(self._settings)
        return self._store

    def ensure_index(self) -> SpanStore:
        return self.ensure_store()

    def _close_handle(self, handle: object | None) -> None:
        if handle is None:
            return
        closer = getattr(handle, "close", None)
        if callable(closer):
            try:
                closer()
            except Exception:
                pass

    def reset_index_handle(self) -> None:
        """Drop cached store handle after a rebuild so the next ensure reopens it."""
        store = self._store
        self._store = None
        self._close_handle(store)

    @property
    def embeddings(self) -> LocalEmbeddings:
        return self.ensure_embeddings()

    @property
    def reranker(self) -> LocalReranker | None:
        return self.ensure_reranker()

    @property
    def store(self) -> SpanStore:
        return self.ensure_store()

    @property
    def llm(self) -> OpenAI:
        return self.ensure_chat()

    def needle_overrides(self) -> NeedleOverrides:
        if self._needle_overrides is None:
            self._needle_overrides = load_overrides(self.settings)
        return self._needle_overrides

    def needle_phrases(self) -> list[str]:
        if self._needle_phrases is None:
            self._needle_phrases = load_applied_phrases(self.settings)
        return self._needle_phrases

    def refresh_needle_cache(self) -> None:
        """Drop cached overrides/phrases (call after needles apply)."""
        self._needle_overrides = None
        self._needle_phrases = None

    def needles_discover(
        self,
        *,
        min_df: int = 2,
        max_df_fraction: float = 0.2,
        on_status: StatusFn | None = None,
        on_progress: ProgressFn | None = None,
    ):
        """Scan index; write needles.discovered.yaml."""
        candidates = discover_needles(
            self.store,
            min_df=min_df,
            max_df_fraction=max_df_fraction,
            on_status=on_status,
            on_progress=on_progress,
            hygiene=self.hygiene,
        )
        path = write_discovered(self.settings, candidates)
        return candidates, path

    def needles_apply(
        self,
        *,
        overrides: NeedleOverrides | None = None,
        on_status: StatusFn | None = None,
        on_progress: ProgressFn | None = None,
    ):
        """Rebuild needles table from discovered + overrides (no re-embed)."""
        ov = overrides if overrides is not None else self.needle_overrides()
        stats = apply_needles(
            self.store,
            self.settings,
            overrides=ov,
            on_status=on_status,
            on_progress=on_progress,
            hygiene=self.hygiene,
        )
        checkout = getattr(self.store, "checkout_latest", None)
        if callable(checkout):
            checkout()
        self.refresh_needle_cache()
        return stats

    def retrieve(
        self,
        question: str,
        *,
        k: int | None = None,
        min_cosine: float | None = None,
        truncated: list[str] | None = None,
    ) -> list[dict]:
        """Raw hybrid retrieval hits (vector + FTS + needles), before filter/rerank."""
        from grain.retrieve import retrieve

        if k is not None and int(k) < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        if self._store is not None:
            self._store.checkout_latest()
        query_settings = (
            self.settings
            if min_cosine is None
            else apply_query_overrides(self.settings, min_cosine=min_cosine)
        )
        return retrieve(
            query_settings,
            question,
            k=k,
            embeddings=self.embeddings,
            store=self.store,
            needle_phrases=self.needle_phrases(),
            needle_overrides=self.needle_overrides(),
            truncated=truncated,
            hygiene=self.hygiene,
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
        on_progress: ProgressFn | None = None,
        min_cosine: float | None = None,
        filter_min_score: float | None = None,
        reranker_min_score: float | None = None,
        max_per_source: int | None = None,
        overlap_weight: float | None = None,
        role_penalty_table: float | None = None,
        role_penalty_noise: float | None = None,
    ):
        """Primary Mill contract: retrieve → filter → rerank → [opt-in LLM] → QueryResult."""
        from mill.pipeline import run_query

        retrieve_impl = getattr(self.retrieve, "__func__", None)
        if retrieve_impl is Mill.retrieve or self._store is not None:
            self.ensure_store()
        if self._store is not None:
            self._store.checkout_latest()
        query_settings = apply_query_overrides(
            self.settings,
            min_cosine=min_cosine,
            filter_min_score=filter_min_score,
            reranker_min_score=reranker_min_score,
            retrieve_max_per_source=max_per_source,
            filter_overlap_weight=overlap_weight,
            role_penalty_table=role_penalty_table,
            role_penalty_noise=role_penalty_noise,
        )
        return run_query(
            self,
            text,
            k=k,
            top_n=top_n,
            include_text=include_text,
            llm_stages=llm_stages,
            write_run=write_run,
            on_status=on_status,
            on_progress=on_progress,
            settings=query_settings,
        )

    def resolve(
        self,
        ids: list[str],
        *,
        expand: bool = False,
        include_bbox: bool = True,
        expand_budget: int | None = None,
    ) -> list[dict]:
        """Load full Spans by durable id. No embedding, no LLM. Missing ids omitted.

        `expand=True` attaches enclosing-section text under the same headings,
        bounded by a char budget. Empty headings leave the hit unchanged.
        Page-local `bbox` is loaded from the structure sidecar when present
        (pass `include_bbox=False` when geometry is unused).
        """
        if not ids:
            return []
        store = self.ensure_store()
        store.checkout_latest()
        hits = store.resolve(ids)
        if include_bbox:
            from grain.bbox import attach_bboxes

            hits = attach_bboxes(hits, self.settings)
        if not expand:
            return hits
        from grain.expand import expand_budget as default_expand_budget, expand_hits

        if expand_budget is not None and int(expand_budget) < 0:
            raise ValueError("expand_budget must be >= 0")
        max_chars = (
            int(expand_budget)
            if expand_budget is not None
            else self.settings.expand_max_chars
        )
        return expand_hits(
            hits,
            store,
            budget=default_expand_budget(self.settings.chunk_size, max_chars),
        )

    def resolve_one(
        self,
        span: str,
        *,
        expand: bool = False,
        include_bbox: bool = True,
        expand_budget: int | None = None,
    ) -> dict | None:
        hits = self.resolve(
            [span],
            expand=expand,
            include_bbox=include_bbox,
            expand_budget=expand_budget,
        )
        return hits[0] if hits else None

    def ingest(
        self,
        *,
        rebuild: bool = False,
        paths=None,
        on_status: StatusFn | None = None,
        on_progress: ProgressFn | None = None,
        verify_hashes: bool = False,
        allow_mass_delete: bool = False,
    ) -> int:
        """Index grain using warmed embeddings and store; refresh handle after rebuild."""
        from grain.ingest import ingest
        from grain.store import open_store_for_write

        store = self._store
        if store is not None:
            try:
                _rebind_store(store, self._settings)
            except Exception:
                store = None
                self._store = None
        if store is None:
            store = open_store_for_write(self._settings, rebuild=rebuild)
        self._store = store
        if rebuild:
            written = ingest(
                self.settings,
                rebuild=True,
                paths=paths,
                on_status=on_status,
                on_progress=on_progress,
                embeddings=self.embeddings,
                store=store,
            )
            self.reset_index_handle()
            return written
        return self.ingest_changes(
            paths=paths,
            on_status=on_status,
            on_progress=on_progress,
            verify_hashes=verify_hashes,
            allow_mass_delete=allow_mass_delete,
        )

    def ingest_changes(
        self,
        batch=None,
        *,
        paths=None,
        on_status: StatusFn | None = None,
        on_progress: ProgressFn | None = None,
        verify_hashes: bool = False,
        allow_mass_delete: bool = False,
        reconcile: bool = False,
    ) -> int:
        """Apply a ChangeBatch, targeted paths, or a full-root reconciliation diff."""
        from grain.changes import (
            ChangeBatch,
            batch_from_paths,
            batch_from_reconciliation,
            ingest_changes,
            plan_all_reconciliation,
        )
        from grain.store import open_store_for_write
        from grain.store.corpus import CorpusStore

        store = self._store
        if store is not None:
            try:
                _rebind_store(store, self._settings)
            except Exception:
                store = None
                self._store = None
        if store is None or not isinstance(store, CorpusStore) or not store._writable:
            if store is not None:
                try:
                    store.close()
                except Exception:
                    pass
            store = open_store_for_write(self._settings)
        self._store = store
        if batch is None:
            if paths:
                batch = batch_from_paths(self.settings, store, list(paths))
                reconcile = False
            else:
                ops = []
                corpus_id = store.corpus_id
                for recon in plan_all_reconciliation(
                    self.settings,
                    store=store,
                    allow_mass_delete=allow_mass_delete,
                ):
                    if recon.uncertainty:
                        message = (
                            f"root {recon.root_id} skipped: {recon.uncertainty}"
                        )
                        print(message)
                        notify(
                            on_status,
                            on_progress,
                            current=0,
                            total=0,
                            message=message,
                            stage="Ingest",
                        )
                        continue
                    if recon.mass_delete_paused:
                        message = (
                            f"prune paused for {recon.root_id}: too many deletions; "
                            "re-run with --allow-mass-delete"
                        )
                        print(message)
                        notify(
                            on_status,
                            on_progress,
                            current=0,
                            total=0,
                            message=message,
                            stage="Ingest",
                        )
                    planned = batch_from_reconciliation(
                        self.settings, store, recon, verify_hashes=verify_hashes
                    )
                    ops.extend(planned.ops)
                batch = ChangeBatch(
                    corpus_id=corpus_id, root_id="*", ops=tuple(ops)
                )
                reconcile = True
        return ingest_changes(
            self.settings,
            batch,
            embeddings=self.embeddings,
            store=store,
            on_status=on_status,
            on_progress=on_progress,
            reconcile=reconcile,
            verify_hashes=verify_hashes,
            allow_mass_delete=allow_mass_delete,
        )

    def watch(
        self,
        *,
        once: bool = False,
        on_status: StatusFn | None = None,
        stop=None,
    ) -> None:
        """Poll corpus roots and apply settled ChangeBatches until stopped."""
        from grain.watch import CorpusWatcher

        CorpusWatcher(self, on_status=on_status, stop=stop).run(once=once)

    def add_root(self, root_id: str, path) -> None:
        from pathlib import Path

        from grain.store.corpus import format_corpus_roots_setting, open_corpus_store

        store = open_corpus_store(
            self._settings, require_roots=False, writable=True
        )
        try:
            store.add_root(root_id, Path(path))
            roots = dict(store._roots)
        finally:
            store.close()
        previous = self._store
        self._store = None
        self._close_handle(previous)
        self._settings = replace(
            self._settings, corpus_roots=format_corpus_roots_setting(roots)
        )

    def remove_root(self, root_id: str, *, prune: bool = False) -> None:
        from grain.store.corpus import format_corpus_roots_setting, open_corpus_store

        store = open_corpus_store(
            self._settings, require_roots=False, writable=True
        )
        try:
            store.remove_root(root_id, prune=prune)
            roots = dict(store._roots)
        finally:
            store.close()
        previous = self._store
        self._store = None
        self._close_handle(previous)
        prior_roots = str(getattr(self._settings, "corpus_roots", "") or "").strip()
        if prior_roots or len(roots) > 1 or "default" not in roots:
            corpus_roots = format_corpus_roots_setting(roots)
        else:
            corpus_roots = ""
        self._settings = replace(self._settings, corpus_roots=corpus_roots)

    def relocate_root(self, new_path, *, root_id: str = "default") -> None:
        """Update `corpus_roots` after a mount move. Zero re-parse and re-embed."""
        from pathlib import Path

        from grain.store.corpus import open_corpus_store

        store = open_corpus_store(
            self._settings, require_roots=False, writable=True
        )
        try:
            relocate = getattr(store, "relocate_root", None)
            if not callable(relocate):
                raise RuntimeError("corpus root relocation is unavailable")
            relocate(root_id, Path(new_path))
        finally:
            store.close()
        previous = self._store
        self._store = None
        self._close_handle(previous)
        from grain.store.corpus import bound_corpus_roots, format_corpus_roots_setting

        prior_roots = str(getattr(self._settings, "corpus_roots", "") or "").strip()
        bound = bound_corpus_roots(self._settings)
        updates: dict = {}
        if prior_roots or len(bound) > 1:
            updates["corpus_roots"] = format_corpus_roots_setting(bound)
        if root_id == "default":
            updates["raw_docs_dir"] = Path(bound.get("default", new_path)).resolve()
        if updates:
            self._settings = replace(self._settings, **updates)

    def close(self) -> None:
        """Release the store, chat client, models, and any persistent reader workers."""
        from grain.readers.timed import close_reader_workers

        store = self._store
        self._store = None
        self._close_handle(store)
        llm = self._llm
        self._llm = None
        self._chat_probed = False
        self._chat_config = None
        self._close_handle(llm)
        self._embeddings = None
        self._reranker = None
        self._profile = None
        self._profile_resolved = False
        self._needle_overrides = None
        self._needle_phrases = None
        close_reader_workers()
