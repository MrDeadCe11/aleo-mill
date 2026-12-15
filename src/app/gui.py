"""Aleo Mill — Config & Corpus Workbench (no chatbot).

Start with `uv run aleo-mill gui` or `uv run python -m app`.

Tabs:
  1. Corpus & Flour: coverage, Ingest / Rebuild corpus, run a Mill query,
     inspect ranked SpanRefs and resolve full text on click.
  2. Config: edit `.env` settings (paths, embedder, reranker, thresholds,
     opt-in LLM stages) and reload Mill live.
"""

from __future__ import annotations

import os
import threading
import tkinter as tk
from tkinter import messagebox, scrolledtext, ttk

from app.lifecycle import open_mill
from grain.ingest import corpus_coverage_for, format_coverage
from mill.config import load_settings, probe_chat, save_env_values
from mill.pipeline import QueryResult
from mill.runtime import Mill, WarmupReport


def main() -> None:
    root = tk.Tk()
    root.title("Aleo Mill — Workbench")
    root.geometry("860x640")

    notebook = ttk.Notebook(root)
    notebook.pack(fill="both", expand=True, padx=8, pady=(8, 4))

    status_var = tk.StringVar(value="Starting Mill…")
    ttk.Label(root, textvariable=status_var, anchor="w").pack(
        fill="x", padx=10, pady=(0, 6)
    )

    mill_ref: dict[str, Mill | None] = {"mill": None}
    busy = False

    # --- Tab 1: Corpus & Flour ---
    flour_tab = ttk.Frame(notebook, padding=8)
    notebook.add(flour_tab, text="Corpus & Flour")

    corpus_bar = ttk.Frame(flour_tab)
    corpus_bar.pack(fill="x", pady=(0, 8))
    coverage_var = tk.StringVar(value="Index: loading…")
    ttk.Label(corpus_bar, textvariable=coverage_var).pack(side="left")
    rebuild_btn = ttk.Button(corpus_bar, text="Rebuild corpus", state="disabled")
    rebuild_btn.pack(side="right", padx=(6, 0))
    ingest_btn = ttk.Button(corpus_bar, text="Ingest new", state="disabled")
    ingest_btn.pack(side="right", padx=(6, 0))

    query_bar = ttk.Frame(flour_tab)
    query_bar.pack(fill="x", pady=(0, 8))
    query_entry = ttk.Entry(query_bar, state="disabled")
    query_entry.pack(side="left", fill="x", expand=True)
    search_btn = ttk.Button(query_bar, text="Query", state="disabled")
    search_btn.pack(side="left", padx=(8, 0))

    paned = ttk.PanedWindow(flour_tab, orient="vertical")
    paned.pack(fill="both", expand=True)

    tree_frame = ttk.Frame(paned)
    columns = ("score", "source", "page", "id")
    tree = ttk.Treeview(tree_frame, columns=columns, show="headings", height=8)
    tree.heading("score", text="Score")
    tree.heading("source", text="Source")
    tree.heading("page", text="Page")
    tree.heading("id", text="Span ID")
    tree.column("score", width=80, anchor="e")
    tree.column("source", width=360, anchor="w")
    tree.column("page", width=60, anchor="e")
    tree.column("id", width=160, anchor="w")
    tree_scroll = ttk.Scrollbar(tree_frame, orient="vertical", command=tree.yview)
    tree.configure(yscrollcommand=tree_scroll.set)
    tree.pack(side="left", fill="both", expand=True)
    tree_scroll.pack(side="right", fill="y")
    paned.add(tree_frame, weight=1)

    inspector = scrolledtext.ScrolledText(paned, wrap="word", state="disabled", height=12)
    paned.add(inspector, weight=2)

    # --- Tab 2: Config ---
    config_tab = ttk.Frame(notebook, padding=10)
    notebook.add(config_tab, text="Config")

    fields: dict[str, tk.StringVar] = {}
    field_specs = [
        ("RAW_DOCS_DIR", "Raw docs dir"),
        ("STORE_BACKEND", "Store backend"),
        ("LANCE_DIR", "LanceDB dir"),
        ("COLLECTION_NAME", "Collection"),
        ("EMBEDDING_MODEL", "Embedding model"),
        ("RERANKER_MODEL", "Reranker model ('none' disables)"),
        ("TOP_K", "TOP_K (recall pool)"),
        ("MIN_COSINE", "MIN_COSINE"),
        ("RERANKER_TOP_N", "Reranker top N"),
        ("RERANKER_MIN_SCORE", "Reranker min score"),
        ("CHUNK_SIZE", "Chunk size"),
        ("CHUNK_OVERLAP", "Chunk overlap"),
        ("OPENAI_BASE_URL", "Optional LLM URL"),
        ("LLM_MODEL", "Optional LLM model"),
    ]
    form = ttk.Frame(config_tab)
    form.pack(fill="x")
    for row_idx, (env_key, label) in enumerate(field_specs):
        ttk.Label(form, text=label, width=30, anchor="w").grid(
            row=row_idx, column=0, sticky="w", pady=2
        )
        var = tk.StringVar()
        fields[env_key] = var
        ttk.Entry(form, textvariable=var, width=56).grid(
            row=row_idx, column=1, sticky="ew", padx=(8, 0), pady=2
        )
    form.columnconfigure(1, weight=1)

    stage_frame = ttk.LabelFrame(config_tab, text="Opt-in LLM stages (off by default)", padding=8)
    stage_frame.pack(fill="x", pady=(10, 8))
    rewrite_var = tk.BooleanVar(value=False)
    assess_var = tk.BooleanVar(value=False)
    ttk.Checkbutton(
        stage_frame,
        text="rewrite — expand acronyms/shorthand on 0 hits",
        variable=rewrite_var,
    ).pack(anchor="w")
    ttk.Checkbutton(
        stage_frame,
        text="assess — LLM applicability filter over reranked spans",
        variable=assess_var,
    ).pack(anchor="w")

    cfg_btns = ttk.Frame(config_tab)
    cfg_btns.pack(fill="x", pady=(6, 0))
    save_btn = ttk.Button(cfg_btns, text="Save & Reload Mill")
    save_btn.pack(side="left")
    test_llm_btn = ttk.Button(cfg_btns, text="Test LLM endpoint")
    test_llm_btn.pack(side="left", padx=(8, 0))

    # --- Helpers ---
    def set_inspector(text: str) -> None:
        inspector.configure(state="normal")
        inspector.delete("1.0", "end")
        inspector.insert("end", text)
        inspector.configure(state="disabled")

    def set_controls(enabled: bool) -> None:
        state = "normal" if enabled else "disabled"
        query_entry.configure(state=state)
        search_btn.configure(state=state)
        ingest_btn.configure(state=state)
        rebuild_btn.configure(state=state)
        save_btn.configure(state=state)

    def populate_config_form(settings) -> None:
        fields["RAW_DOCS_DIR"].set(str(settings.raw_docs_dir))
        fields["STORE_BACKEND"].set(settings.store_backend)
        fields["LANCE_DIR"].set(str(settings.lance_dir))
        fields["COLLECTION_NAME"].set(settings.collection_name)
        fields["EMBEDDING_MODEL"].set(settings.embedding_model)
        fields["RERANKER_MODEL"].set(settings.reranker_model or "none")
        fields["TOP_K"].set(str(settings.top_k))
        fields["MIN_COSINE"].set(str(settings.min_cosine))
        fields["RERANKER_TOP_N"].set(str(settings.reranker_top_n))
        fields["RERANKER_MIN_SCORE"].set(str(settings.reranker_min_score))
        fields["CHUNK_SIZE"].set(str(settings.chunk_size))
        fields["CHUNK_OVERLAP"].set(str(settings.chunk_overlap))
        fields["OPENAI_BASE_URL"].set(settings.openai_base_url)
        fields["LLM_MODEL"].set(settings.llm_model)
        rewrite_var.set("rewrite" in settings.llm_stages)
        assess_var.set("assess" in settings.llm_stages)

    def refresh_coverage_text(mill: Mill) -> str:
        cov = corpus_coverage_for(mill.settings, store=mill.store)
        chunks = mill.store.count() if mill.index_ready else 0
        extras = []
        if cov.failed:
            extras.append(f"{len(cov.failed)} failed")
        if cov.duplicates:
            extras.append(f"{len(cov.duplicates)} dup")
        suffix = f" · {', '.join(extras)}" if extras else ""
        return (
            f"{len(cov.ingested)}/{len(cov.corpus)} files indexed · "
            f"{chunks} chunks ({mill.settings.store_backend}){suffix}"
        )

    def boot() -> None:
        nonlocal busy
        busy = True
        root.after(0, lambda: set_controls(False))

        def on_status(msg: str) -> None:
            root.after(0, status_var.set, msg)

        try:
            settings = load_settings()
            root.after(0, populate_config_form, settings)
            mill, report = open_mill(settings, warmup=True, on_status=on_status)
            assert report is not None
            cov_line = refresh_coverage_text(mill)
        except Exception as exc:
            def _fail() -> None:
                nonlocal busy
                busy = False
                status_var.set(f"Setup failed: {exc}")
                save_btn.configure(state="normal")
            root.after(0, _fail)
            return

        def _done() -> None:
            nonlocal busy
            busy = False
            mill_ref["mill"] = mill
            coverage_var.set(cov_line)
            if report.ok:
                stages = (
                    ", ".join(mill.settings.llm_stages)
                    if mill.settings.llm_stages
                    else "LLM-free"
                )
                status_var.set(f"Ready · {stages}")
                set_controls(True)
                query_entry.focus_set()
            else:
                status_var.set("Warmup warnings: " + "; ".join(report.errors))
                set_controls(report.embeddings_ok and report.index_ok)
                save_btn.configure(state="normal")

        root.after(0, _done)

    def on_select_row(_event: object | None = None) -> None:
        mill = mill_ref["mill"]
        if mill is None:
            return
        sel = tree.selection()
        if not sel:
            return
        values = tree.item(sel[0], "values")
        if len(values) < 4:
            return
        span_id = str(values[3])
        hit = mill.resolve_one(span_id)
        if hit is None:
            set_inspector(f"Span {span_id} not found in index.")
            return
        meta = hit.get("metadata") or {}
        header = f"id={span_id}  source={meta.get('source', '?')}  p.{meta.get('page', '?')}\n{'─' * 60}\n"
        set_inspector(header + (hit.get("text") or ""))

    def run_query_submit(_event: object | None = None) -> None:
        nonlocal busy
        mill = mill_ref["mill"]
        if busy or mill is None:
            return
        q = query_entry.get().strip()
        if not q:
            return
        busy = True
        set_controls(False)
        for item in tree.get_children():
            tree.delete(item)
        set_inspector("Searching…")

        def _worker() -> None:
            try:
                res: QueryResult = mill.query(
                    q,
                    on_status=lambda m: root.after(0, status_var.set, m),
                )
            except Exception as exc:
                def _err() -> None:
                    nonlocal busy
                    busy = False
                    set_controls(True)
                    status_var.set(f"Query error: {exc}")
                    set_inspector(f"Error: {exc}")
                root.after(0, _err)
                return

            def _show() -> None:
                nonlocal busy
                busy = False
                set_controls(True)
                for span in res.spans:
                    tree.insert(
                        "",
                        "end",
                        values=(
                            span.get("score", ""),
                            span.get("source", "?"),
                            span.get("page", ""),
                            span.get("id", ""),
                        ),
                    )
                trace = " → ".join(res.trace)
                status_var.set(
                    f"{len(res.spans)} spans · query={res.effective_query!r} · {trace}"
                )
                if res.spans:
                    first = tree.get_children()[0]
                    tree.selection_set(first)
                    on_select_row()
                else:
                    set_inspector("No viable passages cleared the threshold.")

            root.after(0, _show)

        threading.Thread(target=_worker, daemon=True).start()

    def run_ingest(rebuild: bool) -> None:
        nonlocal busy
        mill = mill_ref["mill"]
        if busy or mill is None:
            return
        if rebuild and not messagebox.askyesno(
            "Rebuild corpus",
            "Delete the current index and re-embed every PDF under raw_docs_dir?",
            parent=root,
        ):
            return
        busy = True
        set_controls(False)
        set_inspector("Rebuilding corpus…" if rebuild else "Ingesting new PDFs…")

        def _worker() -> None:
            try:
                written = mill.ingest(
                    rebuild=rebuild,
                    on_status=lambda m: root.after(0, status_var.set, m),
                )
                cov = corpus_coverage_for(mill.settings, store=mill.store)
                cov_line = refresh_coverage_text(mill)
                summary = f"Wrote {written} chunks.\n\n{format_coverage(cov)}"
            except Exception as exc:
                def _err() -> None:
                    nonlocal busy
                    busy = False
                    set_controls(True)
                    status_var.set(f"Ingest error: {exc}")
                    set_inspector(f"Error: {exc}")
                root.after(0, _err)
                return

            def _done() -> None:
                nonlocal busy
                busy = False
                set_controls(True)
                coverage_var.set(cov_line)
                status_var.set(f"Ingest done ({written} chunks).")
                set_inspector(summary)

            root.after(0, _done)

        threading.Thread(target=_worker, daemon=True).start()

    def save_and_reload() -> None:
        if busy:
            return
        stages = []
        if rewrite_var.get():
            stages.append("rewrite")
        if assess_var.get():
            stages.append("assess")
        updates = {key: var.get().strip() for key, var in fields.items()}
        updates["MILL_LLM_STAGES"] = ",".join(stages) if stages else "none"
        save_env_values(updates)
        for key, val in updates.items():
            os.environ[key] = val
        status_var.set("Saved .env — reloading Mill…")
        threading.Thread(target=boot, daemon=True).start()

    def test_llm() -> None:
        url = fields["OPENAI_BASE_URL"].get().strip()
        model = fields["LLM_MODEL"].get().strip() or "auto"
        status_var.set(f"Probing {url}…")

        def _worker() -> None:
            s = load_settings()
            from dataclasses import replace

            probe = probe_chat(replace(s, openai_base_url=url, llm_model=model))
            msg = (
                f"LLM OK: {probe.base_url} · model={probe.served_model}"
                if probe.ok
                else f"LLM FAIL: {probe.error}"
            )
            root.after(0, status_var.set, msg)

        threading.Thread(target=_worker, daemon=True).start()

    tree.bind("<<TreeviewSelect>>", on_select_row)
    search_btn.configure(command=run_query_submit)
    query_entry.bind("<Return>", run_query_submit)
    ingest_btn.configure(command=lambda: run_ingest(False))
    rebuild_btn.configure(command=lambda: run_ingest(True))
    save_btn.configure(command=save_and_reload)
    test_llm_btn.configure(command=test_llm)

    threading.Thread(target=boot, daemon=True).start()
    root.mainloop()


if __name__ == "__main__":
    main()
