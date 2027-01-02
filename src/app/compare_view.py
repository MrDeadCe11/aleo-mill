"""Workbench Compare & Human Review Viewer (Step 4, Phase 4).

Displays flagged files/pages from a `*-reader-diff.jsonl` report alongside:
  - Rendered source PDF pages (`pymupdf` + `PIL.ImageTk`) with page nav + zoom
  - Full Mill sidecar outputs per reader (tabbed + 2-pane side-by-side)
  - Human review picker saving `prefer`, `tags`, and `notes` to the corpus `state.db`
"""

from __future__ import annotations

import io
import tkinter as tk
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from tkinter import filedialog, scrolledtext, ttk
from typing import Any

from grain.compare import flagged_rows, load_diff_rows
from grain.readers import MillDocument, list_readers
from grain.readers.review import (
    KNOWN_REVIEW_TAGS,
    PENDING_REVIEW_TAG,
    ReaderReview,
    ReaderSuggestion,
    ReviewDecision,
    SidecarView,
    clear_review,
    decision_for_row,
    effective_status_for_row,
    file_review_for,
    load_review,
    load_sidecar_document,
    load_sidecar_view,
    load_suggestions,
    pdf_page_count,
    queue_stats,
    render_pdf_page_png,
    save_review,
    set_file_review,
    set_page_review,
    suggestion_for_row,
)
from app.open_doc import corpus_doc_path
from mill.config import Settings
from grain.compare import latest_diff_report

try:
    from PIL import Image, ImageTk

    _HAS_PIL = True
except ImportError:  # pragma: no cover
    Image = None  # type: ignore[assignment]
    ImageTk = None  # type: ignore[assignment]
    _HAS_PIL = False

_ZOOM_STEPS = (75, 100, 130, 165, 200, 250)
# Letter at 140 dpi is about 1.8e6 pixels. Larger pages scale down to this budget.
PREVIEW_MAX_PIXELS = 4_000_000


def preview_fit_size(
    img_w: int,
    img_h: int,
    canvas_w: int,
    *,
    max_pixels: int = PREVIEW_MAX_PIXELS,
) -> tuple[int, int]:
    """Scale a preview to the canvas width without exceeding `max_pixels`."""
    new_w = max(100, int(img_w * (canvas_w / img_w))) if img_w > 0 else img_w
    new_h = max(100, int(img_h * (canvas_w / img_w))) if img_w > 0 else img_h
    pixels = new_w * new_h
    if max_pixels > 0 and pixels > max_pixels:
        shrink = (max_pixels / pixels) ** 0.5
        new_w = max(1, int(new_w * shrink))
        new_h = max(1, int(new_h * shrink))
    return new_w, new_h


def preview_render_dpi(
    path: Path,
    page: int,
    requested_dpi: int,
    *,
    max_pixels: int = PREVIEW_MAX_PIXELS,
) -> int:
    """Choose a DPI that keeps the rendered page within `max_pixels`."""
    dpi = max(1, int(requested_dpi))
    if max_pixels <= 0:
        return dpi
    try:
        import pymupdf  # type: ignore

        with pymupdf.open(str(path)) as doc:
            if len(doc) == 0:
                return dpi
            idx = max(0, min(len(doc) - 1, int(page) - 1))
            rect = doc[idx].rect
            pixels = (float(rect.width) * dpi / 72.0) * (float(rect.height) * dpi / 72.0)
    except Exception:
        return dpi
    if pixels <= max_pixels or pixels <= 0:
        return dpi
    scale = (max_pixels / pixels) ** 0.5
    return max(1, int(dpi * scale))


def _display_source(
    source: str,
    raw_docs_dir: Path | None,
    roots: dict[str, Path] | None = None,
) -> str:
    if ":" in source and not Path(source).is_absolute():
        root_id, _sep, rel = source.partition(":")
        if root_id and rel:
            return rel if root_id == "default" else source
    if roots:
        try:
            from grain.store.corpus import path_to_source_key, source_key_review_label

            return source_key_review_label(path_to_source_key(source, roots))
        except Exception:
            pass
    if raw_docs_dir is not None:
        try:
            return Path(source).resolve().relative_to(raw_docs_dir.resolve()).as_posix()
        except ValueError:
            pass
    return Path(source).name or source


def preview_corpus_path(source: str, settings: Settings) -> Path:
    """Resolve a report source through corpus roots and contain it under the raw root."""
    return corpus_doc_path(source, settings.raw_docs_dir, settings=settings)


def _pick_default_pair(
    reader_ids: list[str],
    views: dict[str, SidecarView],
) -> tuple[str, str]:
    if not reader_ids:
        return "", ""
    if len(reader_ids) == 1:
        return reader_ids[0], reader_ids[0]
    # Pick the two readers with the largest char-count spread so divergence is immediately visible.
    ordered = sorted(reader_ids, key=lambda r: views[r].chars if r in views else 0)
    low, high = ordered[0], ordered[-1]
    if low == high:
        return reader_ids[0], reader_ids[1]
    return high, low


def _insert_styled_sidecar(widget: scrolledtext.ScrolledText, text: str) -> None:
    widget.configure(state="normal")
    widget.delete("1.0", "end")
    for line in (text or "(empty)").splitlines(keepends=True):
        if line.startswith("[HEADING]"):
            widget.insert("end", line, "heading")
        elif line.startswith("[TABLE]"):
            widget.insert("end", line, "table")
        elif line.startswith("[FIGURE]") or line.startswith("[LIST]") or line.startswith("[FOOTNOTE]"):
            widget.insert("end", line, "tag")
        elif line.startswith("» "):
            widget.insert("end", line, "crumb")
        elif line.startswith("ERROR:"):
            widget.insert("end", line, "error")
        else:
            widget.insert("end", line)
    widget.configure(state="disabled")


def _configure_text_tags(widget: scrolledtext.ScrolledText) -> None:
    widget.tag_configure("heading", font=("TkDefaultFont", 10, "bold"), foreground="#1d4ed8")
    widget.tag_configure("table", font=("TkDefaultFont", 9, "bold"), foreground="#047857")
    widget.tag_configure("tag", font=("TkDefaultFont", 9, "bold"), foreground="#7c3aed")
    widget.tag_configure("crumb", foreground="#6b7280")
    widget.tag_configure("error", font=("TkDefaultFont", 10, "bold"), foreground="#b91c1c")


class CompareReviewPane:
    """Interactive Compare & Human Review tab controller."""

    def __init__(
        self,
        parent: ttk.Frame,
        *,
        get_settings: Callable[[], Settings],
        on_review_changed: Callable[[], None] | None = None,
        on_shortlist: Callable[[], None] | None = None,
        on_compare: Callable[[], None] | None = None,
        llm_var: tk.BooleanVar | None = None,
    ) -> None:
        self._parent = parent
        self._get_settings = get_settings
        self._on_review_changed = on_review_changed
        self._on_shortlist = on_shortlist
        self._on_compare = on_compare
        self._llm_var = llm_var

        self._report_path: Path | None = None
        self._all_rows: list[dict[str, Any]] = []
        self._flagged: list[dict[str, Any]] = []
        self._metrics_by_source: dict[str, dict[str, dict[str, Any]]] = {}
        self._review: ReaderReview = ReaderReview()
        self._suggestions: dict[tuple[str, int | None], ReaderSuggestion] = {}
        self._tree_rows: dict[str, dict[str, Any]] = {}
        self._current_row: dict[str, Any] | None = None
        self._current_views: dict[str, SidecarView] = {}
        self._current_readers: list[str] = []

        # PDF viewer state
        self._pdf_page: int = 1
        self._pdf_total_pages: int = 0
        self._pdf_dpi: int = 130
        self._pdf_fit_width: bool = True
        self._pdf_photo: Any = None
        self._png_cache: OrderedDict[tuple[str, int, int], tuple[bytes, int, int]] = OrderedDict()

        # Reader tabs inside the right-hand notebook
        self._reader_tabs: dict[str, scrolledtext.ScrolledText] = {}
        self._sidecar_docs: OrderedDict[tuple[str, str], MillDocument | None] = OrderedDict()
        self._resize_job: str | None = None

        self._build_ui()

    def _pdf_reader_ids(self) -> list[str]:
        return [r.id for r in list_readers() if ".pdf" in r.extensions]

    def _build_ui(self) -> None:
        # --- Top toolbar ---
        top_bar = ttk.Frame(self._parent)
        top_bar.pack(fill="x")
        self._status_var = tk.StringVar(value="No reader-diff report yet.")
        ttk.Label(top_bar, textvariable=self._status_var, anchor="w").pack(
            side="left", fill="x", expand=True
        )
        ttk.Button(top_bar, text="Open report…", command=self._open_report_dialog).pack(
            side="right", padx=(6, 0)
        )
        ttk.Button(top_bar, text="Reload", command=self.reload_current).pack(
            side="right"
        )
        self._shortlist_btn = ttk.Button(
            top_bar,
            text="Shortlist report",
            command=self._run_shortlist,
            state="disabled",
        )
        self._shortlist_btn.pack(side="right", padx=(6, 0))
        self._compare_btn = ttk.Button(
            top_bar,
            text="Compare readers",
            command=self._run_compare,
            state="disabled",
        )
        self._compare_btn.pack(side="right", padx=(6, 0))
        self._compare_mode_var = tk.StringVar(value=self._compare_mode_label())
        ttk.Label(top_bar, textvariable=self._compare_mode_var).pack(
            side="right", padx=(6, 0)
        )
        if self._llm_var is not None:
            self._llm_chk = ttk.Checkbutton(
                top_bar,
                text="LLM shortlist",
                variable=self._llm_var,
            )
            self._llm_chk.pack(side="right", padx=(6, 0))
        else:
            self._llm_chk = None

        # --- Filter & navigation bar ---
        filter_bar = ttk.Frame(self._parent)
        filter_bar.pack(fill="x", pady=(6, 0))

        ttk.Label(filter_bar, text="Queue:").pack(side="left")
        self._queue_filter = tk.StringVar(value="Pending")
        queue_box = ttk.Combobox(
            filter_bar,
            textvariable=self._queue_filter,
            values=("Pending", "All", "Reviewed"),
            state="readonly",
            width=10,
        )
        queue_box.pack(side="left", padx=(4, 10))
        queue_box.bind("<<ComboboxSelected>>", lambda _e: self._rebuild_tree())

        ttk.Label(filter_bar, text="Kind:").pack(side="left")
        self._kind_filter = tk.StringVar(value="All")
        kind_box = ttk.Combobox(
            filter_bar,
            textvariable=self._kind_filter,
            values=("All", "Files", "Pages"),
            state="readonly",
            width=8,
        )
        kind_box.pack(side="left", padx=(4, 10))
        kind_box.bind("<<ComboboxSelected>>", lambda _e: self._rebuild_tree())

        ttk.Label(filter_bar, text="File:").pack(side="left")
        self._file_filter = tk.StringVar(value="All files")
        self._file_filter_box = ttk.Combobox(
            filter_bar,
            textvariable=self._file_filter,
            values=("All files",),
            state="readonly",
            width=36,
        )
        self._file_filter_box.pack(side="left", padx=(4, 10))
        self._file_filter_box.bind("<<ComboboxSelected>>", lambda _e: self._rebuild_tree())

        ttk.Button(filter_bar, text="Next Pending ⏭", command=self._select_next_pending).pack(
            side="right"
        )
        ttk.Button(filter_bar, text="Next ▶", command=lambda: self._step_selection(1)).pack(
            side="right", padx=(0, 4)
        )
        ttk.Button(filter_bar, text="◀ Prev", command=lambda: self._step_selection(-1)).pack(
            side="right", padx=(0, 4)
        )

        # --- Main vertical split: Queue (top) + Visual/Sidecar Inspector (bottom) ---
        v_paned = ttk.PanedWindow(self._parent, orient="vertical")
        v_paned.pack(fill="both", expand=True, pady=(6, 0))

        # Queue Treeview
        tree_frame = ttk.Frame(v_paned)
        cols = ("status", "kind", "source", "page", "reasons", "llm")
        self._tree = ttk.Treeview(tree_frame, columns=cols, show="headings", height=7)
        self._tree.heading("status", text="Review")
        self._tree.heading("kind", text="Kind")
        self._tree.heading("source", text="File")
        self._tree.heading("page", text="Page")
        self._tree.heading("reasons", text="Reasons")
        self._tree.heading("llm", text="LLM")
        self._tree.column("status", width=130, anchor="w")
        self._tree.column("kind", width=75, anchor="w")
        self._tree.column("source", width=300, anchor="w")
        self._tree.column("page", width=55, anchor="e")
        self._tree.column("reasons", width=220, anchor="w")
        self._tree.column("llm", width=120, anchor="w")
        tree_scroll = ttk.Scrollbar(tree_frame, orient="vertical", command=self._tree.yview)
        self._tree.configure(yscrollcommand=tree_scroll.set)
        self._tree.pack(side="left", fill="both", expand=True)
        tree_scroll.pack(side="right", fill="y")
        self._tree.bind("<<TreeviewSelect>>", self._on_select_tree)
        v_paned.add(tree_frame, weight=1)

        # Bottom horizontal split: PDF Page (left) + Sidecars & Picker (right)
        h_paned = ttk.PanedWindow(v_paned, orient="horizontal")
        v_paned.add(h_paned, weight=3)

        # --- Left: PDF Page Renderer ---
        pdf_frame = ttk.Frame(h_paned, padding=(0, 0, 4, 0))
        h_paned.add(pdf_frame, weight=2)

        pdf_nav = ttk.Frame(pdf_frame)
        pdf_nav.pack(fill="x", pady=(0, 4))
        self._pdf_prev_btn = ttk.Button(
            pdf_nav, text="◀", width=3, command=lambda: self._step_pdf_page(-1)
        )
        self._pdf_prev_btn.pack(side="left")
        self._pdf_page_var = tk.StringVar(value="Page —")
        ttk.Label(pdf_nav, textvariable=self._pdf_page_var, width=14, anchor="center").pack(
            side="left", padx=4
        )
        self._pdf_next_btn = ttk.Button(
            pdf_nav, text="▶", width=3, command=lambda: self._step_pdf_page(1)
        )
        self._pdf_next_btn.pack(side="left")

        ttk.Button(pdf_nav, text="Fit", width=4, command=self._toggle_fit_width).pack(
            side="right"
        )
        ttk.Button(pdf_nav, text="+", width=3, command=lambda: self._step_zoom(1)).pack(
            side="right", padx=(0, 2)
        )
        self._zoom_var = tk.StringVar(value="Fit")
        ttk.Label(pdf_nav, textvariable=self._zoom_var, width=7, anchor="center").pack(
            side="right"
        )
        ttk.Button(pdf_nav, text="−", width=3, command=lambda: self._step_zoom(-1)).pack(
            side="right", padx=(0, 2)
        )

        canvas_box = ttk.Frame(pdf_frame)
        canvas_box.pack(fill="both", expand=True)
        self._pdf_canvas = tk.Canvas(canvas_box, bg="#1e1e1e", highlightthickness=1)
        pdf_vscroll = ttk.Scrollbar(
            canvas_box, orient="vertical", command=self._pdf_canvas.yview
        )
        pdf_hscroll = ttk.Scrollbar(
            canvas_box, orient="horizontal", command=self._pdf_canvas.xview
        )
        self._pdf_canvas.configure(
            yscrollcommand=pdf_vscroll.set, xscrollcommand=pdf_hscroll.set
        )
        pdf_vscroll.pack(side="right", fill="y")
        pdf_hscroll.pack(side="bottom", fill="x")
        self._pdf_canvas.pack(side="left", fill="both", expand=True)
        self._pdf_canvas.bind("<Configure>", self._on_pdf_canvas_resize)
        self._pdf_canvas.bind("<MouseWheel>", self._on_pdf_wheel)
        self._pdf_canvas.bind("<Button-4>", self._on_pdf_wheel)
        self._pdf_canvas.bind("<Button-5>", self._on_pdf_wheel)

        # --- Right: Reader Summary + Sidecar Tabs + Human Picker ---
        right_frame = ttk.Frame(h_paned, padding=(4, 0, 0, 0))
        h_paned.add(right_frame, weight=3)

        # Reader summary table (double-click to prefer)
        summary_frame = ttk.Frame(right_frame)
        summary_frame.pack(fill="x", pady=(0, 4))
        s_cols = ("reader", "chars", "headings", "tables", "figures", "info")
        self._summary_tree = ttk.Treeview(
            summary_frame, columns=s_cols, show="headings", height=6
        )
        self._summary_tree.heading("reader", text="Reader (dbl-click = prefer)")
        self._summary_tree.heading("chars", text="Chars")
        self._summary_tree.heading("headings", text="H")
        self._summary_tree.heading("tables", text="T")
        self._summary_tree.heading("figures", text="F")
        self._summary_tree.heading("info", text="Status")
        self._summary_tree.column("reader", width=155, anchor="w")
        self._summary_tree.column("chars", width=75, anchor="e")
        self._summary_tree.column("headings", width=45, anchor="e")
        self._summary_tree.column("tables", width=45, anchor="e")
        self._summary_tree.column("figures", width=45, anchor="e")
        self._summary_tree.column("info", width=140, anchor="w")
        self._summary_tree.pack(fill="x", expand=True)
        self._summary_tree.bind("<<TreeviewSelect>>", self._on_select_summary_reader)
        self._summary_tree.bind("<Double-1>", self._on_double_click_summary_reader)

        # Sidecar output notebook (Compare 2 side-by-side + 1 tab per reader)
        self._reader_nb = ttk.Notebook(right_frame)
        self._reader_nb.pack(fill="both", expand=True)

        compare2_tab = ttk.Frame(self._reader_nb, padding=4)
        self._reader_nb.add(compare2_tab, text="Side-by-side (2)")
        pair_bar = ttk.Frame(compare2_tab)
        pair_bar.pack(fill="x", pady=(0, 4))
        ttk.Label(pair_bar, text="Left:").pack(side="left")
        self._left_reader_var = tk.StringVar(value="")
        self._left_reader_box = ttk.Combobox(
            pair_bar, textvariable=self._left_reader_var, state="readonly", width=14
        )
        self._left_reader_box.pack(side="left", padx=(4, 12))
        self._left_reader_box.bind("<<ComboboxSelected>>", lambda _e: self._refresh_pair_panes())

        ttk.Label(pair_bar, text="Right:").pack(side="left")
        self._right_reader_var = tk.StringVar(value="")
        self._right_reader_box = ttk.Combobox(
            pair_bar, textvariable=self._right_reader_var, state="readonly", width=14
        )
        self._right_reader_box.pack(side="left", padx=(4, 0))
        self._right_reader_box.bind("<<ComboboxSelected>>", lambda _e: self._refresh_pair_panes())

        pair_paned = ttk.PanedWindow(compare2_tab, orient="horizontal")
        pair_paned.pack(fill="both", expand=True)
        self._left_text = scrolledtext.ScrolledText(
            pair_paned, wrap="word", state="disabled", height=10
        )
        self._right_text = scrolledtext.ScrolledText(
            pair_paned, wrap="word", state="disabled", height=10
        )
        _configure_text_tags(self._left_text)
        _configure_text_tags(self._right_text)
        pair_paned.add(self._left_text, weight=1)
        pair_paned.add(self._right_text, weight=1)

        # --- Human Review Form ---
        form = ttk.LabelFrame(
            right_frame,
            text="Human review (corpus state.db)",
            padding=6,
        )
        form.pack(fill="x", pady=(6, 0))

        self._scope_var = tk.StringVar(value="Select a flagged file or page.")
        ttk.Label(form, textvariable=self._scope_var, anchor="w").pack(fill="x")

        row1 = ttk.Frame(form)
        row1.pack(fill="x", pady=(4, 0))
        ttk.Label(row1, text="Prefer reader:").pack(side="left")
        self._prefer_var = tk.StringVar(value="(none)")
        self._prefer_box = ttk.Combobox(
            row1,
            textvariable=self._prefer_var,
            values=("(none)", *self._pdf_reader_ids()),
            state="readonly",
            width=16,
        )
        self._prefer_box.pack(side="left", padx=(6, 8))
        self._accept_llm_btn = ttk.Button(
            row1,
            text="Accept LLM",
            state="disabled",
            command=self._accept_llm_suggestion,
        )
        self._accept_llm_btn.pack(side="left", padx=(0, 6))
        self._apply_file_btn = ttk.Button(
            row1,
            text="Apply prefer to whole file",
            state="disabled",
            command=self._apply_prefer_to_file,
        )
        self._apply_file_btn.pack(side="left")

        row2 = ttk.Frame(form)
        row2.pack(fill="x", pady=(4, 0))
        ttk.Label(row2, text="Tags:").pack(side="left")
        self._tag_vars: dict[str, tk.BooleanVar] = {}
        for tag in KNOWN_REVIEW_TAGS:
            if tag == PENDING_REVIEW_TAG:
                continue
            var = tk.BooleanVar(value=False)
            self._tag_vars[tag] = var
            ttk.Checkbutton(row2, text=tag, variable=var).pack(side="left", padx=(6, 0))
        ttk.Label(row2, text="Custom:").pack(side="left", padx=(8, 2))
        self._custom_tags_var = tk.StringVar(value="")
        ttk.Entry(row2, textvariable=self._custom_tags_var, width=14).pack(
            side="left", fill="x", expand=True
        )

        row3 = ttk.Frame(form)
        row3.pack(fill="x", pady=(4, 0))
        ttk.Label(row3, text="Notes:").pack(side="left")
        self._notes_var = tk.StringVar(value="")
        ttk.Entry(row3, textvariable=self._notes_var).pack(
            side="left", fill="x", expand=True, padx=(6, 0)
        )

        row4 = ttk.Frame(form)
        row4.pack(fill="x", pady=(6, 0))
        ttk.Button(
            row4, text="Save & Next Pending", command=lambda: self._save_current(advance=True)
        ).pack(side="left")
        ttk.Button(
            row4, text="Save", command=lambda: self._save_current(advance=False)
        ).pack(side="left", padx=(6, 0))
        ttk.Button(row4, text="Clear", command=self._clear_current).pack(
            side="left", padx=(6, 0)
        )
        self._save_msg_var = tk.StringVar(value="")
        ttk.Label(row4, textvariable=self._save_msg_var, anchor="e").pack(
            side="right", fill="x", expand=True
        )

    # --- Public API ---

    def refresh_mode_label(self) -> None:
        self._compare_mode_var.set(self._compare_mode_label())

    def show_report(self, path: Path) -> None:
        settings = self._get_settings()
        self.refresh_mode_label()
        self._report_path = path
        self._all_rows = load_diff_rows(path)
        self._flagged = flagged_rows(self._all_rows)
        self._metrics_by_source = {}
        for row in self._all_rows:
            if row.get("kind") == "metrics":
                src = str(row.get("source") or "")
                rid = str(row.get("reader_id") or "")
                if src and rid:
                    self._metrics_by_source.setdefault(src, {})[rid] = row
        self._review = load_review(settings)
        self._suggestions = load_suggestions(settings)
        self._sidecar_docs.clear()

        # Populate file filter dropdown
        counts: dict[str, int] = {}
        for row in self._flagged:
            label = _display_source(
                str(row.get("source") or ""),
                settings.raw_docs_dir,
                self._review_roots(settings),
            )
            counts[label] = counts.get(label, 0) + 1
        file_values = ["All files"] + [
            f"{label} ({counts[label]})" for label in sorted(counts)
        ]
        self._file_filter_box.configure(values=file_values)
        if self._file_filter.get() not in file_values:
            self._file_filter.set("All files")

        self._rebuild_tree()

    def reload_current(self) -> None:
        if self._report_path is not None and self._report_path.is_file():
            self.show_report(self._report_path)

    def set_controls_enabled(self, enabled: bool) -> None:
        state = "normal" if enabled else "disabled"
        self._shortlist_btn.configure(state=state)
        self._compare_btn.configure(state=state)
        if self._llm_chk is not None:
            self._llm_chk.configure(state=state)

    def _run_shortlist(self) -> None:
        if self._on_shortlist is not None:
            self._on_shortlist()

    def _compare_mode_label(self) -> str:
        settings = self._get_settings()
        if bool(getattr(settings, "compare_all_readers", False)):
            return "All readers"
        return "Tiered compare"

    def _run_compare(self) -> None:
        self._compare_mode_var.set(self._compare_mode_label())
        if self._on_compare is not None:
            self._on_compare()

    def set_busy_message(self, message: str) -> None:
        self._status_var.set(message)

    # --- Queue filtering & selection ---

    def _open_report_dialog(self) -> None:
        settings = self._get_settings()
        latest = latest_diff_report(settings=settings)
        initial = str(latest.parent) if latest is not None else "."
        chosen = filedialog.askopenfilename(
            title="Select reader-diff JSONL report",
            initialdir=initial,
            filetypes=[("Diff JSONL", "*-reader-diff.jsonl"), ("JSONL", "*.jsonl"), ("All", "*")],
        )
        if chosen:
            self.show_report(Path(chosen))

    def _review_roots(self, settings: Settings) -> dict[str, Path]:
        from grain.store.corpus import configured_roots

        return configured_roots(settings)

    def _row_matches_filters(self, row: dict[str, Any], raw_docs_dir: Path | None) -> bool:
        q_mode = self._queue_filter.get()
        settings = self._get_settings()
        is_rev, _ = effective_status_for_row(
            self._review,
            row,
            raw_docs_dir=raw_docs_dir,
            roots=self._review_roots(settings),
        )
        if q_mode == "Pending" and is_rev:
            return False
        if q_mode == "Reviewed" and not is_rev:
            return False

        k_mode = self._kind_filter.get()
        if k_mode == "Files" and row.get("kind") != "file_flag":
            return False
        if k_mode == "Pages" and row.get("kind") != "page_flag":
            return False

        f_choice = self._file_filter.get()
        if f_choice and f_choice != "All files":
            wanted = f_choice.rsplit(" (", 1)[0]
            if (
                _display_source(
                    str(row.get("source") or ""),
                    raw_docs_dir,
                    self._review_roots(self._get_settings()),
                )
                != wanted
            ):
                return False
        return True

    def _update_status_line(self) -> None:
        settings = self._get_settings()
        stats = queue_stats(
            self._flagged,
            self._review,
            raw_docs_dir=settings.raw_docs_dir,
            roots=self._review_roots(settings),
        )
        name = self._report_path.name if self._report_path is not None else "(no report)"
        extras: list[str] = []
        if stats.preferred_files:
            extras.append(f"{stats.preferred_files} prefer")
        if stats.skipped_files:
            extras.append(f"{stats.skipped_files} skip_index")
        extra_str = f" · {', '.join(extras)}" if extras else ""
        self._status_var.set(
            f"{name} · {stats.pending} pending ({stats.pending_files} files, "
            f"{stats.pending_pages} pages) · {stats.reviewed}/{stats.total_flagged} reviewed{extra_str}"
        )

    def _rebuild_tree(self, *, select_key: tuple[str, str, int | None] | None = None) -> None:
        settings = self._get_settings()
        raw_dir = settings.raw_docs_dir
        self._update_status_line()

        self._tree_rows.clear()
        for iid in self._tree.get_children():
            self._tree.delete(iid)

        select_iid: str | None = None
        for row in self._flagged:
            if not self._row_matches_filters(row, raw_dir):
                continue
            _, status_label = effective_status_for_row(
                self._review,
                row,
                raw_docs_dir=raw_dir,
                roots=self._review_roots(settings),
            )
            sug = suggestion_for_row(
                self._suggestions,
                row,
                raw_docs_dir=raw_dir,
                roots=self._review_roots(settings),
            )
            llm_label = sug.label() if sug is not None else "—"
            kind_short = "file" if row.get("kind") == "file_flag" else "page"
            disp_src = _display_source(
                str(row.get("source") or ""),
                raw_dir,
                self._review_roots(settings),
            )
            page_val = row.get("page")
            iid = self._tree.insert(
                "",
                "end",
                values=(
                    status_label,
                    kind_short,
                    disp_src,
                    page_val if page_val is not None else "",
                    ", ".join(row.get("reasons") or []),
                    llm_label,
                ),
            )
            self._tree_rows[iid] = row
            if select_key is not None and (
                str(row.get("kind")),
                str(row.get("source")),
                None if page_val is None else int(page_val),
            ) == select_key:
                select_iid = iid

        children = self._tree.get_children()
        if select_iid is not None:
            self._tree.selection_set(select_iid)
            self._tree.see(select_iid)
            self._on_select_tree()
        elif children:
            self._tree.selection_set(children[0])
            self._tree.see(children[0])
            self._on_select_tree()
        else:
            self._current_row = None
            self._clear_viewer()

    def _step_selection(self, delta: int) -> None:
        children = list(self._tree.get_children())
        if not children:
            return
        sel = self._tree.selection()
        idx = children.index(sel[0]) if sel and sel[0] in children else 0
        nxt = max(0, min(len(children) - 1, idx + delta))
        self._tree.selection_set(children[nxt])
        self._tree.see(children[nxt])
        self._on_select_tree()

    def _select_next_pending(
        self,
        *,
        after_key: tuple[str, str, int | None] | None = None,
    ) -> bool:
        settings = self._get_settings()
        raw_dir = settings.raw_docs_dir
        flagged = list(self._flagged)
        if not flagged:
            self._save_msg_var.set("No more pending rows in current filter.")
            return False
        start = 0
        if after_key is not None:
            for index, row in enumerate(flagged):
                if self._row_key(row) == after_key:
                    start = index + 1
                    break
        else:
            sel = self._tree.selection()
            current = self._tree_rows.get(sel[0]) if sel else None
            if current is not None:
                current_key = self._row_key(current)
                for index, row in enumerate(flagged):
                    if self._row_key(row) == current_key:
                        start = index + 1
                        break
        order = flagged[start:] + flagged[:start]
        iid_by_key = {self._row_key(row): iid for iid, row in self._tree_rows.items()}
        for row in order:
            is_rev, _ = effective_status_for_row(
                self._review,
                row,
                raw_docs_dir=raw_dir,
                roots=self._review_roots(settings),
            )
            if is_rev:
                continue
            iid = iid_by_key.get(self._row_key(row))
            if iid is None:
                continue
            self._tree.selection_set(iid)
            self._tree.see(iid)
            self._on_select_tree()
            return True
        self._save_msg_var.set("No more pending rows in current filter.")
        return False

    def _drop_reviewed_from_work_queue(self) -> None:
        """Keep the working review list on pending rows after a save."""
        if self._queue_filter.get() != "Reviewed":
            self._queue_filter.set("Pending")

    def _clear_viewer(self) -> None:
        self._pdf_canvas.delete("all")
        settings = self._get_settings()
        stats = queue_stats(
            self._flagged,
            self._review,
            raw_docs_dir=settings.raw_docs_dir,
            roots=self._review_roots(settings),
        )
        if self._queue_filter.get() == "Pending" and stats.pending == 0 and stats.total_flagged > 0:
            empty_text = "Review queue clear."
        else:
            empty_text = "No rows match current filter."
        self._pdf_canvas.create_text(
            20, 20, anchor="nw", fill="#cccccc", text=empty_text
        )
        self._pdf_page_var.set("Page —")
        for iid in self._summary_tree.get_children():
            self._summary_tree.delete(iid)
        _insert_styled_sidecar(self._left_text, "(no selection)")
        _insert_styled_sidecar(self._right_text, "(no selection)")
        self._scope_var.set("No row selected.")

    # --- Row loading: PDF + Sidecars + Review Form ---

    def _row_key(self, row: dict[str, Any]) -> tuple[str, str, int | None]:
        page = row.get("page")
        return (
            str(row.get("kind")),
            str(row.get("source") or ""),
            None if page is None else int(page),
        )

    def _on_select_tree(self, event: object | None = None) -> None:
        sel = self._tree.selection()
        if not sel:
            return
        row = self._tree_rows.get(sel[0])
        if row is None:
            return
        prev_source = str((self._current_row or {}).get("source") or "")
        self._current_row = row
        if event is not None:
            self._save_msg_var.set("")

        source = str(row.get("source") or "")
        if prev_source != source:
            self._sidecar_docs.clear()
        try:
            preview = preview_corpus_path(source, self._get_settings())
        except FileNotFoundError:
            preview = None
        self._pdf_total_pages = pdf_page_count(preview) if preview is not None else 0
        if row.get("page") is not None:
            self._pdf_page = int(row["page"])
        else:
            self._pdf_page = 1

        self._render_current_pdf_page()
        self._load_sidecars_for_current_page()
        self._populate_review_form(row)

    def _step_pdf_page(self, delta: int) -> None:
        if self._current_row is None or self._pdf_total_pages <= 0:
            return
        nxt = max(1, min(self._pdf_total_pages, self._pdf_page + delta))
        if nxt == self._pdf_page:
            return
        self._pdf_page = nxt
        self._render_current_pdf_page()
        # Keep reader sidecar views synchronized with the page being viewed!
        self._load_sidecars_for_current_page()

    def _step_zoom(self, delta: int) -> None:
        self._pdf_fit_width = False
        try:
            idx = _ZOOM_STEPS.index(self._pdf_dpi)
        except ValueError:
            idx = 2
        nxt = max(0, min(len(_ZOOM_STEPS) - 1, idx + delta))
        self._pdf_dpi = _ZOOM_STEPS[nxt]
        self._zoom_var.set(f"{self._pdf_dpi}dpi")
        self._render_current_pdf_page()

    def _toggle_fit_width(self) -> None:
        self._pdf_fit_width = True
        self._zoom_var.set("Fit")
        self._render_current_pdf_page()

    def _on_pdf_canvas_resize(self, _event: object | None = None) -> None:
        if not (self._pdf_fit_width and self._current_row is not None):
            return
        if self._resize_job is not None:
            try:
                self._pdf_canvas.after_cancel(self._resize_job)
            except tk.TclError:
                pass
        self._resize_job = self._pdf_canvas.after(80, self._render_resized_pdf)

    def _render_resized_pdf(self) -> None:
        self._resize_job = None
        if self._pdf_fit_width and self._current_row is not None:
            self._render_current_pdf_page()

    def _on_pdf_wheel(self, event: tk.Event) -> None:
        if getattr(event, "num", None) == 4 or getattr(event, "delta", 0) > 0:
            self._pdf_canvas.yview_scroll(-2, "units")
        else:
            self._pdf_canvas.yview_scroll(2, "units")

    def _render_current_pdf_page(self) -> None:
        self._pdf_canvas.delete("all")
        if self._current_row is None:
            return
        source = str(self._current_row.get("source") or "")
        total = self._pdf_total_pages
        if total <= 0:
            self._pdf_page_var.set("No PDF")
            self._pdf_canvas.create_text(
                16,
                16,
                anchor="nw",
                fill="#cccccc",
                text=f"PDF preview unavailable:\n{source}",
            )
            return

        try:
            preview = preview_corpus_path(source, self._get_settings())
        except FileNotFoundError:
            self._pdf_page_var.set("No PDF")
            self._pdf_canvas.create_text(
                16,
                16,
                anchor="nw",
                fill="#cccccc",
                text=f"PDF preview unavailable:\n{source}",
            )
            return

        page = max(1, min(total, self._pdf_page))
        self._pdf_page = page
        self._pdf_page_var.set(f"Page {page} / {total}")

        if not _HAS_PIL or Image is None or ImageTk is None:
            self._pdf_canvas.create_text(
                16,
                16,
                anchor="nw",
                fill="#cccccc",
                text="Install Pillow (PIL.ImageTk) for PDF page preview.",
            )
            return

        dpi = preview_render_dpi(
            preview, page, 140 if self._pdf_fit_width else self._pdf_dpi
        )
        cache_key = (str(preview), page, dpi)
        cached = self._png_cache.get(cache_key)
        if cached is None:
            try:
                cached = render_pdf_page_png(preview, page, dpi=dpi)
            except Exception as exc:
                self._pdf_canvas.create_text(
                    16,
                    16,
                    anchor="nw",
                    fill="#f87171",
                    text=f"Render error: {exc}",
                )
                return
            self._png_cache[cache_key] = cached
            while len(self._png_cache) > 24:
                self._png_cache.popitem(last=False)
        else:
            self._png_cache.move_to_end(cache_key)

        png_bytes, img_w, img_h = cached
        img = Image.open(io.BytesIO(png_bytes))
        if self._pdf_fit_width:
            canvas_w = max(240, self._pdf_canvas.winfo_width() - 12)
            if img_w > 0 and canvas_w > 40:
                new_w, new_h = preview_fit_size(img_w, img_h, canvas_w)
                img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
                img_w, img_h = new_w, new_h

        self._pdf_photo = ImageTk.PhotoImage(img)
        self._pdf_canvas.create_image(6, 6, anchor="nw", image=self._pdf_photo)
        self._pdf_canvas.configure(scrollregion=(0, 0, img_w + 12, img_h + 12))
        self._pdf_canvas.yview_moveto(0.0)

    def _ensure_reader_tabs(self, reader_ids: list[str]) -> None:
        # Add tabs for any reader not yet present in the notebook.
        for rid in reader_ids:
            if rid in self._reader_tabs:
                continue
            tab = ttk.Frame(self._reader_nb, padding=4)
            txt = scrolledtext.ScrolledText(tab, wrap="word", state="disabled", height=10)
            _configure_text_tags(txt)
            txt.pack(fill="both", expand=True)
            self._reader_nb.add(tab, text=rid)
            self._reader_tabs[rid] = txt

    def _load_sidecars_for_current_page(self) -> None:
        if self._current_row is None:
            return
        settings = self._get_settings()
        row = self._current_row
        source = str(row.get("source") or "")
        try:
            source = str(preview_corpus_path(source, settings))
        except FileNotFoundError:
            source = ""
        samples = row.get("samples") or {}
        src_metrics = self._metrics_by_source.get(str(row.get("source") or "")) or {}

        reader_ids: list[str] = []
        for rid in self._pdf_reader_ids():
            if rid in src_metrics or rid in samples:
                reader_ids.append(rid)
        for rid in list(samples) + list(src_metrics):
            if rid not in reader_ids:
                reader_ids.append(rid)
        if not reader_ids:
            reader_ids = self._pdf_reader_ids()

        self._current_readers = reader_ids
        self._ensure_reader_tabs(reader_ids)

        # For both page_flag and file_flag, show the currently displayed PDF page from sidecars
        # so the human can flip through pages right beside the rendered PDF image.
        view_page = self._pdf_page if self._pdf_total_pages > 0 else row.get("page")

        views: dict[str, SidecarView] = {}
        for rid in reader_ids:
            m = src_metrics.get(rid) or {}
            err = str(m.get("error") or "")
            fallback = str(samples.get(rid) or "")
            cache_key = (rid, source)
            if cache_key in self._sidecar_docs:
                self._sidecar_docs.move_to_end(cache_key)
            elif not source:
                self._sidecar_docs[cache_key] = None
            else:
                self._sidecar_docs[cache_key] = load_sidecar_document(
                    settings, rid, source
                )
                while len(self._sidecar_docs) > 24:
                    self._sidecar_docs.popitem(last=False)
            views[rid] = load_sidecar_view(
                settings,
                rid,
                source or str(row.get("source") or ""),
                page=int(view_page) if view_page is not None else None,
                fallback_sample=fallback,
                error=err,
                document=self._sidecar_docs[cache_key],
            )
        self._current_views = views

        # Populate reader summary table
        for iid in self._summary_tree.get_children():
            self._summary_tree.delete(iid)
        for rid in reader_ids:
            v = views[rid]
            m = src_metrics.get(rid) or {}
            if row.get("kind") == "file_flag" and m:
                info = f"file:{m.get('pages_with_text', 0)}p / {m.get('chars', 0):,}c ({m.get('wall_s', 0):.1f}s)"
            elif v.error:
                info = f"ERR: {v.error[:36]}"
            elif not v.exists:
                info = "sample only"
            else:
                info = f"p.{view_page}: {v.item_count} items"
            self._summary_tree.insert(
                "",
                "end",
                iid=rid,
                values=(rid, f"{v.chars:,}", v.headings, v.tables, v.figures, info),
            )

        # Populate individual reader tabs
        for rid, txt_widget in self._reader_tabs.items():
            v = views.get(rid)
            _insert_styled_sidecar(txt_widget, v.text if v is not None else "(not run)")

        # Populate Compare-2 comboboxes
        self._left_reader_box.configure(values=reader_ids)
        self._right_reader_box.configure(values=reader_ids)
        default_l, default_r = _pick_default_pair(reader_ids, views)
        if self._left_reader_var.get() not in reader_ids:
            self._left_reader_var.set(default_l)
        if self._right_reader_var.get() not in reader_ids:
            self._right_reader_var.set(default_r)
        self._refresh_pair_panes()

    def _refresh_pair_panes(self) -> None:
        l_id = self._left_reader_var.get()
        r_id = self._right_reader_var.get()
        lv = self._current_views.get(l_id)
        rv = self._current_views.get(r_id)
        _insert_styled_sidecar(self._left_text, lv.text if lv is not None else "(select reader)")
        _insert_styled_sidecar(self._right_text, rv.text if rv is not None else "(select reader)")

    def _on_select_summary_reader(self, _event: object | None = None) -> None:
        sel = self._summary_tree.selection()
        if not sel:
            return
        rid = sel[0]
        if rid in self._reader_tabs:
            # Switch to that reader's tab if user isn't on Compare-2, or update Left pane if on Compare-2.
            if self._reader_nb.index("current") == 0:
                self._left_reader_var.set(rid)
                self._refresh_pair_panes()
            else:
                for idx in range(self._reader_nb.index("end")):
                    if self._reader_nb.tab(idx, "text") == rid:
                        self._reader_nb.select(idx)
                        break

    def _on_double_click_summary_reader(self, _event: object | None = None) -> None:
        sel = self._summary_tree.selection()
        if not sel:
            return
        rid = sel[0]
        if rid in self._current_readers:
            self._prefer_var.set(rid)
            self._save_msg_var.set(f"Selected prefer:{rid} (click Save to write)")

    # --- Human review form ---

    def _populate_review_form(self, row: dict[str, Any]) -> None:
        settings = self._get_settings()
        source = str(row.get("source") or "")
        disp = _display_source(source, settings.raw_docs_dir, self._review_roots(settings))
        is_page = row.get("kind") == "page_flag" and row.get("page") is not None

        roots = self._review_roots(settings)
        dec = decision_for_row(
            self._review, row, raw_docs_dir=settings.raw_docs_dir, roots=roots
        )
        file_rev = file_review_for(
            self._review, source, raw_docs_dir=settings.raw_docs_dir, roots=roots
        )
        sug = suggestion_for_row(
            self._suggestions, row, raw_docs_dir=settings.raw_docs_dir, roots=roots
        )

        scope_bits = [f"{'Page ' + str(row['page']) + ' of ' if is_page else 'File: '}{disp}"]
        if is_page and file_rev is not None and file_rev.file_decision.is_set:
            scope_bits.append(f"(file override: {file_rev.file_decision.summary()})")
        if sug is not None:
            llm_bits = [f"LLM: {sug.label()}"]
            if sug.reason_codes:
                llm_bits.append(", ".join(sug.reason_codes))
            if sug.notes:
                llm_bits.append(sug.notes)
            scope_bits.append(" · ".join(llm_bits))
        self._scope_var.set("  ·  ".join(scope_bits))

        readers_list = ["(none)"] + list(
            dict.fromkeys(self._current_readers + self._pdf_reader_ids())
        )
        self._prefer_box.configure(values=readers_list)
        self._prefer_var.set(dec.prefer if dec.prefer else "(none)")

        known_set = set(KNOWN_REVIEW_TAGS)
        for tag, var in self._tag_vars.items():
            var.set(tag in dec.tags)
        custom = [t for t in dec.tags if t not in known_set]
        self._custom_tags_var.set(", ".join(custom))
        self._notes_var.set(dec.notes)

        self._accept_llm_btn.configure(
            state="normal" if (sug is not None and bool(sug.reader_id)) else "disabled"
        )
        self._apply_file_btn.configure(state="normal" if is_page else "disabled")

    def _collect_form_decision(self) -> tuple[str, list[str], str]:
        prefer = self._prefer_var.get().strip()
        if prefer == "(none)":
            prefer = ""
        tags = [tag for tag, var in self._tag_vars.items() if var.get()]
        for extra in self._custom_tags_var.get().split(","):
            t = extra.strip()
            if t and t not in tags:
                tags.append(t)
        tags = [tag for tag in tags if tag != PENDING_REVIEW_TAG]
        notes = self._notes_var.get().strip()
        return prefer, tags, notes

    def _accept_llm_suggestion(self) -> None:
        if self._current_row is None:
            return
        settings = self._get_settings()
        sug = suggestion_for_row(
            self._suggestions,
            self._current_row,
            raw_docs_dir=settings.raw_docs_dir,
            roots=self._review_roots(settings),
        )
        if sug is None or not sug.reader_id:
            return
        self._prefer_var.set(sug.reader_id)
        self._tag_vars["ok"].set(True)
        if sug.notes and not self._notes_var.get().strip():
            self._notes_var.set(sug.notes)
        self._save_current(advance=True)

    def _apply_prefer_to_file(self) -> None:
        if self._current_row is None:
            return
        settings = self._get_settings()
        prefer, tags, notes = self._collect_form_decision()
        if not prefer and not tags and not notes:
            self._save_msg_var.set("Pick a reader or tag first.")
            return
        source = str(self._current_row.get("source") or "")
        set_file_review(
            self._review,
            source,
            prefer=prefer,
            tags=tags,
            notes=notes,
            raw_docs_dir=settings.raw_docs_dir,
            roots=self._review_roots(settings),
        )
        save_review(self._review, settings)
        saved_msg = "Saved file-level override → state.db"
        self._save_msg_var.set(saved_msg)
        if self._on_review_changed is not None:
            self._on_review_changed()
        self._drop_reviewed_from_work_queue()
        self._rebuild_tree()
        if self._select_next_pending():
            self._save_msg_var.set(saved_msg)
        else:
            self._save_msg_var.set(f"{saved_msg} · no more pending")

    def _save_current(self, *, advance: bool) -> None:
        if self._current_row is None:
            self._save_msg_var.set("Select a flagged file or page first.")
            return
        settings = self._get_settings()
        row = self._current_row
        source = str(row.get("source") or "")
        prefer, tags, notes = self._collect_form_decision()
        if not prefer and not tags and not notes:
            self._save_msg_var.set("Pick a reader or tag first.")
            return
        is_page = row.get("kind") == "page_flag" and row.get("page") is not None

        if is_page:
            set_page_review(
                self._review,
                source,
                int(row["page"]),
                prefer=prefer,
                tags=tags,
                notes=notes,
                raw_docs_dir=settings.raw_docs_dir,
                roots=self._review_roots(settings),
            )
        else:
            set_file_review(
                self._review,
                source,
                prefer=prefer,
                tags=tags,
                notes=notes,
                raw_docs_dir=settings.raw_docs_dir,
                roots=self._review_roots(settings),
            )
        save_review(self._review, settings)
        saved_msg = "Saved → state.db"
        self._save_msg_var.set(saved_msg)
        if self._on_review_changed is not None:
            self._on_review_changed()

        cur_key = self._row_key(row)
        self._drop_reviewed_from_work_queue()
        self._rebuild_tree()
        moved = self._select_next_pending(after_key=cur_key)
        if moved:
            self._save_msg_var.set(saved_msg)
        elif advance:
            self._save_msg_var.set(f"{saved_msg} · no more pending")
        else:
            self._save_msg_var.set(f"{saved_msg} · removed from review list")

    def _clear_current(self) -> None:
        if self._current_row is None:
            return
        settings = self._get_settings()
        row = self._current_row
        source = str(row.get("source") or "")
        page = None if row.get("kind") != "page_flag" else int(row["page"])
        changed = clear_review(
            self._review,
            source,
            page=page,
            raw_docs_dir=settings.raw_docs_dir,
            roots=self._review_roots(settings),
        )
        if changed:
            save_review(self._review, settings)
            self._save_msg_var.set("Cleared → state.db")
            if self._on_review_changed is not None:
                self._on_review_changed()
        cur_key = (
            str(row.get("kind")),
            source,
            None if row.get("page") is None else int(row["page"]),
        )
        self._rebuild_tree(select_key=cur_key)

    def close(self) -> None:
        """Release Tk images, pending after jobs, and Variable refs before destroy."""
        if self._resize_job is not None:
            try:
                self._pdf_canvas.after_cancel(self._resize_job)
            except tk.TclError:
                pass
            self._resize_job = None
        self._pdf_photo = None
        self._png_cache.clear()
        self._sidecar_docs.clear()
        self._llm_var = None
        for name in (
            "_status_var",
            "_queue_filter",
            "_kind_filter",
            "_file_filter",
            "_pdf_page_var",
            "_zoom_var",
            "_left_reader_var",
            "_right_reader_var",
            "_scope_var",
            "_prefer_var",
            "_custom_tags_var",
            "_notes_var",
            "_save_msg_var",
        ):
            setattr(self, name, None)
        self._tag_vars.clear()
