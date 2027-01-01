"""Mill runtime: warmup phases and cached resources."""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, patch

from mill.budget import ContextProfile
from mill.config import ChatProbe, Settings
from mill.runtime import Mill, WarmupReport


def _unit(v: list[float]) -> list[float]:
    n = sum(x * x for x in v) ** 0.5 or 1.0
    return [x / n for x in v]


class _FakeRuntimeEmbeddings:
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [_unit([1.0, 0.0, 0.0, 0.0]) for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return _unit([1.0, 0.0, 0.0, 0.0])


def _settings(tmp: Path) -> Settings:
    return Settings(
        openai_base_url="http://127.0.0.1:8888/v1",
        openai_api_key="local",
        llm_model="auto",
        embedding_model="test-embed",
        raw_docs_dir=tmp / "raw",
        lance_dir=tmp / "lance",
        collection_name="test",
        top_k=5,
        min_cosine=0.2,
        chunk_size=800,
        chunk_overlap=120,
        llm_temperature=0.1,
        llm_max_tokens=128,
        llm_thinking_budget=32,
        context_window=2048,
        allow_external_calls=False,
        embedding_refresh=False,
    )


class RuntimeTests(unittest.TestCase):
    def test_construct_without_network(self):
        with tempfile.TemporaryDirectory() as tmp:
            mill = Mill(_settings(Path(tmp)))
        self.assertFalse(mill.chat_ready)
        self.assertFalse(mill.embeddings_ready)
        self.assertFalse(mill.index_ready)
        self.assertEqual(mill.settings.llm_model, "auto")

    def test_ensure_chat_resolves_auto_and_caches_client(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            resolved = replace(settings, llm_model="served-model", llm_thinking_budget=64)
            probe = ChatProbe(
                ok=True,
                base_url=resolved.openai_base_url,
                reachable=True,
                auth_ok=True,
                served_model="served-model",
                settings=resolved,
            )
            mill = Mill(settings)
            fake_client = object()
            with (
                patch("mill.runtime.probe_chat", return_value=probe) as probe_fn,
                patch("mill.runtime.OpenAI", return_value=fake_client) as openai_fn,
            ):
                first = mill.ensure_chat()
                second = mill.ensure_chat()
            self.assertIs(first, fake_client)
            self.assertIs(second, fake_client)
            self.assertEqual(openai_fn.call_count, 1)
            self.assertEqual(probe_fn.call_count, 1)
            self.assertEqual(mill.settings.llm_model, "served-model")
            self.assertTrue(mill.chat_ready)
            # reserve = max(max_tokens, thinking) + 64 margin → 128 + 64
            self.assertEqual(
                mill.profile,
                ContextProfile(window=2048, completion_reserve=192),
            )

    def test_ensure_chat_raises_on_failed_probe(self):
        with tempfile.TemporaryDirectory() as tmp:
            mill = Mill(_settings(Path(tmp)))
            probe = ChatProbe(
                ok=False,
                base_url=mill.settings.openai_base_url,
                reachable=False,
                auth_ok=False,
                served_model=None,
                settings=None,
                error="down",
            )
            with patch("mill.runtime.probe_chat", return_value=probe):
                with self.assertRaisesRegex(RuntimeError, "down"):
                    mill.ensure_chat()

    def test_embeddings_and_index_cached(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mill = Mill(_settings(root))
            fake_emb = object()
            fake_store = MagicMock()
            fake_store.count.return_value = 3

            with (
                patch("mill.runtime.LocalEmbeddings", return_value=fake_emb) as emb_fn,
                patch("mill.runtime.open_store", return_value=fake_store) as open_fn,
            ):
                self.assertIs(mill.ensure_embeddings(), fake_emb)
                self.assertIs(mill.ensure_embeddings(), fake_emb)
                self.assertEqual(emb_fn.call_count, 1)

                self.assertIs(mill.ensure_store(), fake_store)
                self.assertIs(mill.ensure_index(), fake_store)
                open_fn.assert_called_once()

            mill.reset_index_handle()
            fake_store.close.assert_called()
            with patch("mill.runtime.open_store", return_value=fake_store) as open_fn:
                mill.ensure_store()
                open_fn.assert_called_once()

    def test_retrieve_reuses_warmed_resources(self):
        with tempfile.TemporaryDirectory() as tmp:
            mill = Mill(_settings(Path(tmp)))
            fake_emb = MagicMock()
            fake_emb.embed_query.return_value = [0.1, 0.2]
            fake_store = MagicMock()
            fake_store.vector_search.return_value = [
                {
                    "id": "id1",
                    "text": "passage",
                    "metadata": {"source": "a.pdf", "page": 1},
                    "cosine": 0.9,
                }
            ]
            fake_store.lexical_search.return_value = []
            fake_store.needle_search.return_value = []
            mill._embeddings = fake_emb
            mill._store = fake_store

            with patch("grain.embeddings.LocalEmbeddings") as emb_ctor:
                hits = mill.retrieve("lockout tagout", k=3)

            emb_ctor.assert_not_called()
            fake_store.vector_search.assert_called_once()
            self.assertEqual(fake_store.vector_search.call_args.kwargs["k"], 3)
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0]["id"], "id1")

    def test_retrieve_rejects_nonpositive_k(self):
        with tempfile.TemporaryDirectory() as tmp:
            mill = Mill(_settings(Path(tmp)))
            with self.assertRaises(ValueError):
                mill.retrieve("lockout", k=0)

    def test_warmup_partial_on_chat_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            mill = Mill(_settings(Path(tmp)))
            notes: list[str] = []
            probe = ChatProbe(
                ok=False,
                base_url=mill.settings.openai_base_url,
                reachable=False,
                auth_ok=False,
                served_model=None,
                settings=None,
                error="offline",
            )
            fake_emb = object()
            fake_store = MagicMock()
            fake_store.count.return_value = 0

            with (
                patch("mill.runtime.probe_chat", return_value=probe),
                patch("mill.runtime.LocalEmbeddings", return_value=fake_emb),
                patch("mill.runtime.LocalReranker", return_value=object()),
                patch("mill.runtime.open_store", return_value=fake_store),
            ):
                report = mill.warmup(chat=True, on_status=notes.append)

            self.assertIsInstance(report, WarmupReport)
            self.assertFalse(report.ok)
            self.assertFalse(report.chat_ok)
            self.assertTrue(report.embeddings_ok)
            self.assertTrue(report.reranker_ok)
            self.assertTrue(report.index_ok)
            self.assertEqual(report.index_count, 0)
            self.assertTrue(any("chat:" in e for e in report.errors))
            self.assertTrue(any("Checking chat" in n for n in notes))

    def test_default_warmup_requires_no_chat_server(self):
        with tempfile.TemporaryDirectory() as tmp:
            mill = Mill(_settings(Path(tmp)))
            fake_store = MagicMock()
            fake_store.count.return_value = 5
            with (
                patch("mill.runtime.probe_chat") as probe_fn,
                patch("mill.runtime.LocalEmbeddings", return_value=object()),
                patch("mill.runtime.LocalReranker", return_value=object()),
                patch("mill.runtime.open_store", return_value=fake_store),
            ):
                report = mill.warmup()
            probe_fn.assert_not_called()
            self.assertTrue(report.ok)
            self.assertFalse(report.chat_requested)
            self.assertTrue(report.embeddings_ok)
            self.assertTrue(report.reranker_ok)
            self.assertTrue(report.index_ok)
            self.assertEqual(report.index_count, 5)

    def test_query_keeps_resolved_chat_model_across_overrides(self):
        from mill.llm import CompletionResult

        with tempfile.TemporaryDirectory() as tmp:
            base = _settings(Path(tmp))
            mill = Mill(replace(base, llm_model="auto", reranker_model=None, llm_stages=("rewrite",)))
            mill._store = MagicMock()
            mill.retrieve = MagicMock(return_value=[])  # type: ignore[method-assign]
            resolved = replace(mill.settings, llm_model="served-model", llm_thinking_budget=64)
            probe = ChatProbe(
                ok=True,
                base_url=resolved.openai_base_url,
                reachable=True,
                auth_ok=True,
                served_model="served-model",
                settings=resolved,
            )
            models: list[str] = []

            def _complete(settings, *args, **kwargs):
                models.append(settings.llm_model)
                return CompletionResult("{}", "", "stop", None, None)

            with (
                patch("mill.runtime.probe_chat", return_value=probe) as probe_fn,
                patch("mill.runtime.OpenAI", return_value=object()),
                patch("mill.pipeline.complete_result", side_effect=_complete),
            ):
                mill.query("first", write_run=False, filter_min_score=0.3)
                mill.query("second", write_run=False, filter_min_score=0.3)
            self.assertEqual(models, ["served-model", "served-model"])
            self.assertEqual(mill.settings.llm_model, "served-model")
            self.assertEqual(probe_fn.call_count, 1)
            self.assertEqual(mill.settings.filter_min_score, base.filter_min_score)

    def test_retrieve_keeps_fractional_min_cosine_when_base_is_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            mill = Mill(replace(_settings(Path(tmp)), min_cosine=0, reranker_model=None))
            mill._embeddings = MagicMock()
            mill._store = MagicMock()
            with patch("grain.retrieve.retrieve", return_value=[]) as retrieve_fn:
                mill.retrieve("q", min_cosine=0.65)
            query_settings = retrieve_fn.call_args.args[0]
            self.assertEqual(query_settings.min_cosine, 0.65)
            self.assertEqual(mill.settings.min_cosine, 0)

    def test_apply_settings_keeps_resolved_auto_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            mill = Mill(_settings(Path(tmp)))
            resolved = replace(
                mill.settings, llm_model="served-model", llm_thinking_budget=64
            )
            probe = ChatProbe(
                ok=True,
                base_url=resolved.openai_base_url,
                reachable=True,
                auth_ok=True,
                served_model="served-model",
                settings=resolved,
            )
            with (
                patch("mill.runtime.probe_chat", return_value=probe),
                patch("mill.runtime.OpenAI", return_value=object()),
            ):
                mill.ensure_chat()
            mill.apply_settings(replace(mill.settings, llm_model="auto", top_k=7))
            self.assertEqual(mill.settings.llm_model, "served-model")
            self.assertEqual(mill.settings.top_k, 7)
            self.assertTrue(mill.chat_ready)

    def test_apply_settings_drops_corpus_caches_on_identity_change(self):
        from grain.needles import NeedleOverrides

        with tempfile.TemporaryDirectory() as tmp:
            mill = Mill(_settings(Path(tmp)))
            mill._embeddings = MagicMock()
            store = MagicMock()
            mill._store = store
            mill._needle_phrases = ["cached"]
            mill._needle_overrides = NeedleOverrides()
            mill.apply_settings(replace(mill.settings, top_k=9))
            store.close.assert_not_called()
            self.assertIsNotNone(mill._embeddings)
            self.assertEqual(mill._needle_phrases, ["cached"])
            mill.apply_settings(
                replace(mill.settings, raw_docs_dir=Path(tmp) / "other-raw")
            )
            store.close.assert_called()
            self.assertIsNone(mill._store)
            self.assertIsNone(mill._embeddings)
            self.assertIsNone(mill._needle_phrases)
            self.assertIsNone(mill._needle_overrides)

    def _ok_probe(self, resolved: Settings) -> ChatProbe:
        return ChatProbe(
            ok=True,
            base_url=resolved.openai_base_url,
            reachable=True,
            auth_ok=True,
            served_model=resolved.llm_model,
            settings=resolved,
        )

    def test_chat_client_ignores_proxy_env_and_redirects(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = replace(_settings(Path(tmp)), openai_api_key="")
            mill = Mill(settings)
            with (
                patch("mill.runtime.probe_chat", return_value=self._ok_probe(settings)),
                patch("mill.runtime.OpenAI", return_value=object()) as openai_fn,
            ):
                mill.ensure_chat()
            kwargs = openai_fn.call_args.kwargs
            self.assertEqual(kwargs["base_url"], settings.openai_base_url)
            self.assertEqual(kwargs["api_key"], "local")
            client = kwargs["http_client"]
            self.assertFalse(client.trust_env)
            self.assertFalse(client.follow_redirects)

    def test_chat_rejects_probe_resolving_to_remote_url(self):
        from mill.config import EndpointPolicyError

        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            remote = replace(
                settings, openai_base_url="http://evil.example/v1", llm_allow_remote=True
            )
            mill = Mill(settings)
            with (
                patch("mill.runtime.probe_chat", return_value=self._ok_probe(remote)),
                patch("mill.runtime.OpenAI") as openai_fn,
            ):
                with self.assertRaises(EndpointPolicyError):
                    mill.ensure_chat()
            openai_fn.assert_not_called()
            self.assertFalse(mill.chat_ready)

    def test_apply_settings_keeps_key_bound_to_discovered_url(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = replace(_settings(Path(tmp)), openai_api_key="configured-secret")
            discovered = replace(
                settings,
                openai_base_url="http://127.0.0.1:8000/v1",
                openai_api_key="",
                llm_model="served-model",
            )
            mill = Mill(settings)
            with (
                patch("mill.runtime.probe_chat", return_value=self._ok_probe(discovered)),
                patch("mill.runtime.OpenAI", return_value=object()),
            ):
                mill.ensure_chat(discover=True)
            mill.apply_settings(replace(settings, top_k=7))
            self.assertEqual(mill.settings.openai_base_url, "http://127.0.0.1:8000/v1")
            self.assertEqual(mill.settings.openai_api_key, "")

    def test_apply_settings_keeps_discovered_binding_with_explicit_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = replace(
                _settings(Path(tmp)), llm_model="pinned-model", openai_api_key="configured-secret"
            )
            discovered = replace(
                settings, openai_base_url="http://127.0.0.1:8000/v1", openai_api_key=""
            )
            mill = Mill(settings)
            with (
                patch("mill.runtime.probe_chat", return_value=self._ok_probe(discovered)),
                patch("mill.runtime.OpenAI", return_value=object()),
            ):
                mill.ensure_chat(discover=True)
            mill.apply_settings(replace(settings, top_k=7))
            self.assertEqual(mill.settings.openai_base_url, "http://127.0.0.1:8000/v1")
            self.assertEqual(mill.settings.openai_api_key, "")
            self.assertEqual(mill.settings.top_k, 7)
            self.assertTrue(mill.chat_ready)

    def test_apply_settings_drops_client_when_connection_changes(self):
        changes = {
            "url": {"openai_base_url": "http://127.0.0.1:9000/v1"},
            "key": {"openai_api_key": "rotated"},
            "model": {"llm_model": "other-model"},
            "allow_remote": {"llm_allow_remote": True},
        }
        for name, change in changes.items():
            with self.subTest(change=name), tempfile.TemporaryDirectory() as tmp:
                settings = _settings(Path(tmp))
                resolved = replace(settings, llm_model="served-model")
                mill = Mill(settings)
                client = MagicMock()
                with (
                    patch("mill.runtime.probe_chat", return_value=self._ok_probe(resolved)),
                    patch("mill.runtime.OpenAI", return_value=client),
                ):
                    mill.ensure_chat()
                incoming = replace(settings, **change)
                mill.apply_settings(incoming)
                client.close.assert_called()
                self.assertFalse(mill.chat_ready)
                self.assertEqual(mill.settings, incoming)

    def test_two_mills_keep_independent_packs_under_threads(self):
        import threading

        from mill.evidence import query_terms

        industrial_text = "Equipment ID: UNIT-99A\nWork near Bay 4. Follow SOP-412."
        with tempfile.TemporaryDirectory() as left, tempfile.TemporaryDirectory() as right:
            base = replace(
                _settings(Path(left)),
                llm_model="test",
                language_packs=("en",),
                context_packs=("base",),
                reranker_model=None,
                min_cosine=0.0,
            )
            industrial = replace(
                _settings(Path(right)),
                llm_model="test",
                language_packs=("en",),
                context_packs=("base", "industrial"),
                reranker_model=None,
                min_cosine=0.0,
            )
            for settings in (base, industrial):
                settings.raw_docs_dir.mkdir(parents=True)
                (settings.raw_docs_dir / "a.txt").write_text(
                    industrial_text, encoding="utf-8"
                )
                (settings.raw_docs_dir / "b.txt").write_text(
                    industrial_text, encoding="utf-8"
                )

            mill_base = Mill(base)
            mill_ind = Mill(industrial)
            try:
                mill_base._embeddings = _FakeRuntimeEmbeddings()
                mill_ind._embeddings = _FakeRuntimeEmbeddings()
                self.assertEqual(mill_base.hygiene.context_ids, ("base",))
                self.assertEqual(mill_ind.hygiene.context_ids, ("base", "industrial"))
                self.assertIn("jsa", query_terms("jsa lockout", mill_base.hygiene))
                self.assertNotIn("jsa", query_terms("jsa lockout", mill_ind.hygiene))

                errors: list[BaseException] = []
                found: dict[str, list] = {}

                def run_mill(name: str, mill: Mill, expect_bay: bool) -> None:
                    try:
                        mill.ingest()
                        candidates, _path = mill.needles_discover(
                            min_df=1, max_df_fraction=1.0
                        )
                        found[name] = candidates
                        mill.needles_apply()
                        hits = mill.retrieve("Bay 4")
                        result = mill.query("Bay 4 jsa", write_run=False)
                        self.assertTrue(hits)
                        self.assertTrue(result.span_ids)
                        needle_hit = any(hit.get("needle") for hit in hits)
                        self.assertEqual(needle_hit, expect_bay)
                        self.assertEqual(
                            any(c.key == "bay 4" for c in candidates),
                            expect_bay,
                        )
                    except BaseException as exc:  # noqa: BLE001
                        errors.append(exc)

                threads = [
                    threading.Thread(target=run_mill, args=("base", mill_base, False)),
                    threading.Thread(target=run_mill, args=("ind", mill_ind, True)),
                ]
                for thread in threads:
                    thread.start()
                for thread in threads:
                    thread.join()
                self.assertEqual(errors, [])
                self.assertFalse(any(c.key == "bay 4" for c in found["base"]))
                self.assertTrue(any(c.key == "bay 4" for c in found["ind"]))
            finally:
                mill_base.close()
                mill_ind.close()


class OfflineModelLoadTests(unittest.TestCase):
    """Models load from the verified store by path, never from a cache or a download."""

    def _loaders(self):
        from grain.embeddings import load_embedding_model
        from grain.rerank import load_reranker_model

        return (
            ("sentence_transformers.SentenceTransformer", load_embedding_model),
            ("sentence_transformers.CrossEncoder", load_reranker_model),
        )

    def _pinned(self):
        return patch("grain.embeddings.model_path", return_value=Path("/store/model"))

    def test_refresh_refused_whatever_the_setting(self):
        for target, load in self._loaders():
            for allow in (False, True):
                with (
                    self.subTest(target=target, allow=allow),
                    self._online_hub()[0],
                    self._pinned(),
                    patch(target) as model_cls,
                ):
                    with self.assertRaisesRegex(RuntimeError, "aleo-mill models install"):
                        load("org/model", allow_external_calls=allow, refresh=True)
                    model_cls.assert_not_called()

    def test_missing_set_raises_whatever_the_setting(self):
        from mill.config import DEFAULT_EMBEDDING_MODEL, DEFAULT_RERANKER_MODEL

        names = (DEFAULT_EMBEDDING_MODEL, DEFAULT_RERANKER_MODEL)
        with tempfile.TemporaryDirectory() as tmp:
            for (target, load), name in zip(self._loaders(), names):
                for allow in (False, True):
                    with (
                        self.subTest(target=target, allow=allow),
                        self._online_hub()[0],
                        patch("mill.models.default_store_root", return_value=Path(tmp) / "none"),
                        patch(target) as model_cls,
                    ):
                        with self.assertRaisesRegex(RuntimeError, "aleo-mill models install"):
                            load(name, allow_external_calls=allow, refresh=False)
                        model_cls.assert_not_called()

    def test_unpinned_model_is_refused(self):
        for target, load in self._loaders():
            with self.subTest(target=target), self._online_hub()[0], patch(target) as model_cls:
                with self.assertRaisesRegex(RuntimeError, "not a pinned"):
                    load("org/model", allow_external_calls=True, refresh=False)
                model_cls.assert_not_called()

    def test_loads_by_local_path_only(self):
        for target, load in self._loaders():
            for allow in (False, True):
                with (
                    self.subTest(target=target, allow=allow),
                    self._online_hub()[0],
                    self._pinned(),
                    patch(target) as model_cls,
                ):
                    load("org/model", allow_external_calls=allow, refresh=False)
                    model_cls.assert_called_once_with("/store/model", local_files_only=True)

    def _online_hub(self):
        import os
        from contextlib import ExitStack

        import huggingface_hub.constants as hub_constants

        cleared = {
            k: v
            for k, v in os.environ.items()
            if not k.endswith("_OFFLINE") and k != "HF_HUB_DISABLE_TELEMETRY"
        }
        stack = ExitStack()
        stack.enter_context(patch.dict(os.environ, cleared, clear=True))
        stack.enter_context(patch.object(hub_constants, "HF_HUB_OFFLINE", False))
        stack.enter_context(patch.object(hub_constants, "HF_HUB_DISABLE_TELEMETRY", False))
        return stack, hub_constants

    def test_loaders_force_offline_and_telemetry_off_when_downloads_disallowed(self):
        import os

        for target, load in self._loaders():
            with self.subTest(target=target):
                stack, hub_constants = self._online_hub()
                with stack, self._pinned(), patch(target):
                    load("org/model", allow_external_calls=False, refresh=False)
                    self.assertEqual(os.environ.get("HF_HUB_OFFLINE"), "1")
                    self.assertEqual(os.environ.get("HF_HUB_DISABLE_TELEMETRY"), "1")
                    self.assertTrue(hub_constants.is_offline_mode())
                    self.assertTrue(hub_constants.HF_HUB_DISABLE_TELEMETRY)

    def test_loaders_leave_hub_online_when_downloads_allowed(self):
        import os

        for target, load in self._loaders():
            with self.subTest(target=target):
                stack, hub_constants = self._online_hub()
                with stack, self._pinned(), patch(target):
                    load("org/model", allow_external_calls=True, refresh=False)
                    self.assertNotIn("HF_HUB_OFFLINE", os.environ)
                    self.assertFalse(hub_constants.is_offline_mode())

    def test_local_models_force_offline_env_when_calls_disabled(self):
        import os

        from grain.embeddings import LocalEmbeddings
        from grain.rerank import LocalReranker

        with tempfile.TemporaryDirectory() as tmp:
            settings = replace(_settings(Path(tmp)), reranker_model="org/rerank")
        for build, target in (
            (LocalEmbeddings, "sentence_transformers.SentenceTransformer"),
            (LocalReranker, "sentence_transformers.CrossEncoder"),
        ):
            with self.subTest(build=build.__name__):
                stack, hub_constants = self._online_hub()
                with stack, self._pinned(), patch(target):
                    build(settings)
                    self.assertEqual(os.environ.get("HF_HUB_OFFLINE"), "1")
                    self.assertTrue(hub_constants.is_offline_mode())
                    self.assertTrue(hub_constants.HF_HUB_DISABLE_TELEMETRY)

    def test_mill_forces_offline_on_construct_and_apply_settings(self):
        import os

        with tempfile.TemporaryDirectory() as tmp:
            offline = _settings(Path(tmp))
            online = replace(offline, allow_external_calls=True)
            stack, hub_constants = self._online_hub()
            with stack:
                Mill(offline)
                self.assertEqual(os.environ.get("HF_HUB_OFFLINE"), "1")
                self.assertTrue(hub_constants.is_offline_mode())
            stack, hub_constants = self._online_hub()
            with stack:
                mill = Mill(online)
                self.assertNotIn("HF_HUB_OFFLINE", os.environ)
                self.assertFalse(hub_constants.is_offline_mode())
                mill.apply_settings(offline)
                self.assertEqual(os.environ.get("HF_HUB_OFFLINE"), "1")
                self.assertTrue(hub_constants.is_offline_mode())

    def test_close_releases_store_and_chat_client(self):
        with tempfile.TemporaryDirectory() as tmp:
            mill = Mill(_settings(Path(tmp)))
            store = MagicMock()
            client = MagicMock()
            mill._store = store
            mill._llm = client
            mill._chat_probed = True
            mill._embeddings = object()
            mill.close()
            store.close.assert_called_once()
            client.close.assert_called_once()
            self.assertIsNone(mill._store)
            self.assertFalse(mill.chat_ready)
            self.assertFalse(mill.embeddings_ready)


if __name__ == "__main__":
    unittest.main()
