"""Aleo Mill — Config & Corpus Workbench (no chatbot).

Start with `uv run aleo-mill gui` or `uv run python -m app`.

Tabs:
  1. Corpus & Flour: coverage, drop/browse folders to import + ingest,
     query Mill, inspect SpanRefs.
  2. Config: edit `.env` (paths, packs, embedder, reranker, thresholds,
     opt-in LLM stages) and reload Mill live.
"""

from __future__ import annotations

import hashlib
import os
import queue
import re
import shutil
import tempfile
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, simpledialog, ttk

from app.lifecycle import open_mill
from app.open_doc import open_corpus_doc
from grain.hygiene import is_hidden_or_lockfile, resolve_under_root
from grain.ingest import corpus_coverage_for, format_coverage
from grain.packs import available_contexts, available_languages
from grain.readers import (
    SUPPORTED_EXTENSIONS,
    configured_allow_disable,
    list_readers,
    reader_state,
)
from grain.store.corpus import apply_private_umask
from mill.config import (
    CONFIG_SPECS,
    GUI_SECTIONS,
    config_keys_changed,
    endpoint_test_settings,
    format_spec_value,
    load_settings,
    probe_chat,
    runtime_reload_needed,
    save_env_values,
    validate_saved_config_updates,
)
from mill.pipeline import QueryResult
from mill.progress import Progress
from mill.runtime import Mill


class ProgressGate:
    """Keep at most the latest progress event per stage until the UI drains it."""

    def __init__(self, schedule, apply) -> None:
        self._schedule = schedule
        self._apply = apply
        self._lock = threading.Lock()
        self._latest: dict[str, Progress] = {}
        self._pending = False

    def __call__(self, event: Progress) -> None:
        with self._lock:
            self._latest[event.stage or ""] = event
            if self._pending:
                return
            self._pending = True
        self._schedule(self.flush)

    def flush(self) -> None:
        with self._lock:
            events = list(self._latest.values())
            self._latest.clear()
            self._pending = False
        for event in events:
            self._apply(event)

try:
    from tkinterdnd2 import DND_FILES, TkinterDnD

    _HAS_DND = True
except ImportError:  # pragma: no cover - optional at runtime if dep missing
    DND_FILES = ""  # type: ignore[misc,assignment]
    TkinterDnD = None  # type: ignore[misc,assignment]
    _HAS_DND = False


def _parse_drop_paths(data: str) -> list[Path]:
    """Parse tkdnd / Windows brace-quoted path lists into Paths."""
    raw = (data or "").strip()
    if not raw:
        return []
    parts = re.findall(r"\{([^}]*)\}|(\S+)", raw)
    out: list[Path] = []
    for braced, bare in parts:
        text = (braced or bare).strip()
        if text.startswith("file://"):
            text = text[7:]
        if text:
            out.append(Path(text))
    return out


def _lexists(path: Path) -> bool:
    return os.path.lexists(path)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags)
    with os.fdopen(fd, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _copy_regular_file(src: Path, dest: Path) -> str:
    """Copy `src` to `dest` and return the SHA-256 of the bytes written."""
    if src.is_symlink() or not src.is_file():
        raise OSError("import source is not a regular file")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(src, flags)
    digest = hashlib.sha256()
    try:
        with os.fdopen(fd, "rb") as inf, dest.open("wb") as out:
            while True:
                chunk = inf.read(1024 * 1024)
                if not chunk:
                    break
                digest.update(chunk)
                out.write(chunk)
            out.flush()
            os.fsync(out.fileno())
    except Exception:
        try:
            dest.unlink()
        except FileNotFoundError:
            pass
        raise
    shutil.copystat(src, dest, follow_symlinks=False)
    return digest.hexdigest()


def _hidden_name(path: Path) -> bool:
    name = path.name
    if name.startswith("~$") or name.startswith("."):
        return True
    return name in {".DS_Store", "Thumbs.db", "desktop.ini"}


def _is_importable_file(path: Path, *, root: Path | None = None) -> bool:
    if path.is_symlink() or not path.is_file():
        return False
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        return False
    if root is None:
        return not _hidden_name(path)
    return not is_hidden_or_lockfile(path, root=root)


def _supported_files_under(path: Path, *, corpus_root: Path | None = None) -> list[Path]:
    if path.is_symlink():
        return []
    if path.is_file():
        return [path] if _is_importable_file(path, root=corpus_root) else []
    if not path.is_dir():
        return []
    found: list[Path] = []
    walk_root = corpus_root if corpus_root is not None else path
    for dirpath, dirnames, filenames in os.walk(path, followlinks=False):
        base = Path(dirpath)
        dirnames[:] = [
            name
            for name in dirnames
            if not name.startswith(".") and not (base / name).is_symlink()
        ]
        for name in filenames:
            child = base / name
            if resolve_under_root(child, walk_root) is None:
                continue
            if corpus_root is not None and resolve_under_root(child, corpus_root) is None:
                continue
            if _is_importable_file(child, root=walk_root):
                found.append(child)
    return sorted(found)


def _unique_dest(root: Path, name: str) -> Path:
    dest = root / name
    if not _lexists(dest):
        return dest
    n = 2
    while True:
        candidate = root / f"{name}-{n}"
        if not _lexists(candidate):
            return candidate
        n += 1


def _unique_file_dest(dest_dir: Path, name: str) -> Path:
    dest = dest_dir / name
    if not _lexists(dest):
        return dest
    stem = Path(name).stem
    suffix = Path(name).suffix
    n = 2
    while True:
        candidate = dest_dir / f"{stem}-{n}{suffix}"
        if not _lexists(candidate):
            return candidate
        n += 1


def _reject_symlink_parents(dest: Path, root: Path) -> None:
    current = dest.parent
    root_resolved = root.resolve()
    while True:
        if current.is_symlink():
            raise ValueError("import destination parent is a symlink")
        try:
            if current.resolve() == root_resolved:
                return
        except OSError as exc:
            raise ValueError("import destination is unavailable") from exc
        if current == current.parent:
            raise ValueError("import destination is outside the corpus")
        current = current.parent


def _contained_dest(dest: Path, root: Path) -> Path:
    _reject_symlink_parents(dest, root)
    if dest.is_symlink():
        raise ValueError("import destination is a symlink")
    resolved = resolve_under_root(dest, root)
    if resolved is None:
        raise ValueError("import destination is outside the corpus")
    return dest


def _ensure_contained_dir(path: Path, root: Path) -> Path:
    if path.is_symlink():
        raise ValueError("import destination parent is a symlink")
    if _lexists(path) and not path.is_dir():
        raise ValueError("import destination parent is not a directory")
    if not path.exists():
        _reject_symlink_parents(path, root)
        path.mkdir(parents=True, exist_ok=False)
    return _contained_dest(path, root)


def _lexical_under(path: Path, root: Path) -> bool:
    try:
        Path(os.path.abspath(path)).relative_to(root)
        return True
    except ValueError:
        return False


def _publish_staged(staged: Path, dest: Path) -> None:
    os.link(staged, dest)
    staged.unlink()


def _under_root(path: Path, root: Path) -> bool:
    try:
        return path.resolve().is_relative_to(root)
    except (OSError, ValueError):
        return False


def import_paths_into_corpus(raw_docs_dir: Path, sources: list[Path]) -> list[Path]:
    """Copy dropped files/folders into `raw_docs_dir`; return corpus file paths.

    Paths already under the corpus root are returned as-is (no copy). Hidden
    files, lockfiles, symlinks and unsupported types are skipped. Copies land
    in a staging directory, reuse a matching hash from this drop or the dest
    path, and publish without overwriting a different file.
    """
    root = raw_docs_dir.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    hashes: dict[str, Path] = {}
    imported: list[Path] = []
    pending: list[tuple[Path, Path]] = []

    for src in sources:
        src = src.expanduser()
        if src.is_symlink() or not src.exists():
            continue
        if _lexical_under(src, root):
            if not _under_root(src, root):
                continue
            imported.extend(path.resolve() for path in _supported_files_under(src, corpus_root=root))
            continue
        if src.is_dir():
            if _hidden_name(src):
                continue
            dest_root = _contained_dest(_unique_dest(root, src.name), root)
            for child in _supported_files_under(src, corpus_root=None):
                rel = child.relative_to(src)
                if _lexical_under(child, root):
                    continue
                pending.append((child, dest_root / rel))
        elif _is_importable_file(src):
            dest_dir = _ensure_contained_dir(root / "_dropped", root)
            dest = dest_dir / src.name
            if dest.is_symlink():
                dest = _unique_file_dest(dest_dir, src.name)
            dest = _contained_dest(dest, root)
            pending.append((src, dest))

    if pending:
        staging = Path(tempfile.mkdtemp(prefix=".import-", dir=root))
        published: list[Path] = []
        try:
            os.chmod(staging, 0o700)
            staged_files: list[tuple[Path, Path, str]] = []
            for index, (src, dest) in enumerate(pending):
                staged = staging / f"{index}-{src.name}"
                digest = _copy_regular_file(src, staged)
                if digest in hashes:
                    staged.unlink()
                    continue
                hashes[digest] = staged
                staged_files.append((staged, dest, digest))
            for staged, dest, digest in staged_files:
                publish = dest
                if _lexists(publish):
                    if (
                        publish.is_file()
                        and not publish.is_symlink()
                        and _file_sha256(publish) == digest
                    ):
                        hashes[digest] = publish.resolve()
                        imported.append(publish.resolve())
                        continue
                    publish = _unique_file_dest(publish.parent, publish.name)
                _ensure_contained_dir(publish.parent, root)
                _contained_dest(publish, root)
                try:
                    _publish_staged(staged, publish)
                except FileExistsError:
                    publish = _contained_dest(
                        _unique_file_dest(publish.parent, publish.name), root
                    )
                    _publish_staged(staged, publish)
                resolved = publish.resolve()
                hashes[digest] = resolved
                imported.append(resolved)
                published.append(resolved)
        except Exception:
            for path in published:
                try:
                    path.unlink()
                except OSError:
                    pass
            raise
        finally:
            shutil.rmtree(staging, ignore_errors=True)

    seen: set[Path] = set()
    out: list[Path] = []
    for path in imported:
        key = path.resolve()
        if key in seen:
            continue
        seen.add(key)
        out.append(key)
    return out


def confirm_clear_run_archive(settings, ask) -> dict | None:
    """Return the archived days the operator agreed to delete, or None."""
    from mill.runs import archived_days

    days = archived_days(settings)
    if not days:
        return {}
    rows = sum(count for count, _sha in days.values())
    ordered = sorted(days)
    message = (
        f"Permanently delete {rows} archived runs over {len(days)} days "
        f"({ordered[0]} to {ordered[-1]})?\n\n"
        "This cannot be undone. Live runs are kept."
    )
    return days if ask("Clear run archive", message) else None


def main() -> None:
    apply_private_umask()
    root: tk.Tk
    if _HAS_DND and TkinterDnD is not None:
        root = TkinterDnD.Tk()
    else:
        root = tk.Tk()
    root.title("Aleo Mill — Workbench")
    root.geometry("1240x820")

    ui_q: queue.Queue = queue.Queue()

    def ui(fn: object, *args: object) -> None:
        ui_q.put((fn, args))

    def pump() -> None:
        try:
            while True:
                fn, args = ui_q.get_nowait()
                try:
                    fn(*args)  # type: ignore[operator]
                except Exception as callback_exc:
                    try:
                        status_var.set(f"UI error: {callback_exc}")
                    except Exception:
                        pass
        except queue.Empty:
            pass
        try:
            root.after(40, pump)
        except tk.TclError:
            return

    notebook = ttk.Notebook(root)
    notebook.pack(fill="both", expand=True, padx=8, pady=(8, 4))

    status_var = tk.StringVar(value="Starting Mill…")
    ttk.Label(root, textvariable=status_var, anchor="w").pack(
        fill="x", padx=10, pady=(0, 2)
    )
    progress_bar = ttk.Progressbar(root, mode="determinate", maximum=100, value=0)
    progress_bar.pack(fill="x", padx=10, pady=(0, 6))
    progress_bar.pack_forget()

    mill_ref: dict[str, Mill | None] = {"mill": None}
    # Values saved here must win over the launching shell's environment for this session.
    session_overrides: dict[str, str] = {}

    def load_session_settings():
        return load_settings(overrides=session_overrides)

    busy = False
    ingest_after_boot = False
    boot_notice = {"text": ""}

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
    compare_btn = ttk.Button(corpus_bar, text="Compare readers", state="disabled")
    compare_btn.pack(side="right", padx=(6, 0))
    llm_shortlist_var = tk.BooleanVar(value=False)

    drop_frame = ttk.LabelFrame(flour_tab, text="Import grain", padding=8)
    drop_frame.pack(fill="x", pady=(0, 8))
    drop_hint = (
        "Drop folders or documents here to copy into RAW_DOCS_DIR and ingest."
        if _HAS_DND
        else "Drag-and-drop unavailable (install tkinterdnd2). Use Browse to import."
    )
    # Plain tk.Label — ttk often ignores tkdnd drop targets.
    drop_label = tk.Label(
        drop_frame,
        text=drop_hint,
        anchor="center",
        pady=16,
        bd=1,
        relief="groove",
    )
    drop_label.pack(fill="x")
    drop_btns = ttk.Frame(drop_frame)
    drop_btns.pack(fill="x", pady=(6, 0))
    browse_import_btn = ttk.Button(drop_btns, text="Browse folder to import…", state="disabled")
    browse_import_btn.pack(side="left")
    use_root_btn = ttk.Button(drop_btns, text="Use folder as corpus root…", state="disabled")
    use_root_btn.pack(side="left", padx=(8, 0))

    query_bar = ttk.Frame(flour_tab)
    query_bar.pack(fill="x", pady=(0, 8))
    query_entry = ttk.Entry(query_bar, state="disabled")
    query_entry.pack(side="left", fill="x", expand=True)
    search_btn = ttk.Button(query_bar, text="Query", state="disabled")
    search_btn.pack(side="left", padx=(8, 0))
    no_log_var = tk.BooleanVar(value=False)
    no_log_check = ttk.Checkbutton(
        query_bar, text="Don't log", variable=no_log_var, state="disabled"
    )
    no_log_check.pack(side="left", padx=(8, 0))

    paned = ttk.PanedWindow(flour_tab, orient="vertical")
    paned.pack(fill="both", expand=True)

    tree_frame = ttk.Frame(paned)
    columns = ("score", "source", "page", "id", "path")
    tree = ttk.Treeview(
        tree_frame,
        columns=columns,
        displaycolumns=("score", "source", "page", "id"),
        show="headings",
        height=8,
    )
    tree.heading("score", text="Score")
    tree.heading("source", text="Source")
    tree.heading("page", text="Page")
    tree.heading("id", text="Span ID")
    tree.column("score", width=80, anchor="e")
    tree.column("source", width=360, anchor="w")
    tree.column("page", width=60, anchor="e")
    tree.column("id", width=160, anchor="w")
    tree.column("path", width=0, stretch=False)
    tree_scroll = ttk.Scrollbar(tree_frame, orient="vertical", command=tree.yview)
    tree.configure(yscrollcommand=tree_scroll.set)
    tree.pack(side="left", fill="both", expand=True)
    tree_scroll.pack(side="right", fill="y")
    paned.add(tree_frame, weight=1)

    inspector_frame = ttk.Frame(paned)
    open_bar = ttk.Frame(inspector_frame)
    open_bar.pack(fill="x", pady=(0, 4))
    open_btn = ttk.Button(open_bar, text="Open document", state="disabled")
    open_btn.pack(side="left")
    open_hint = ttk.Label(open_bar, text="Click a source to open the cited page.")
    open_hint.pack(side="left", padx=(8, 0))
    inspector = scrolledtext.ScrolledText(
        inspector_frame, wrap="word", state="disabled", height=12
    )
    inspector.pack(fill="both", expand=True)
    paned.add(inspector_frame, weight=2)

    # --- Tab: Compare ---
    from app.compare_view import CompareReviewPane

    compare_tab = ttk.Frame(notebook, padding=8)
    notebook.add(compare_tab, text="Compare")

    def _current_settings():
        mill = mill_ref["mill"]
        return mill.settings if mill is not None else load_session_settings()

    def _on_review_changed() -> None:
        mill = mill_ref["mill"]
        if mill is not None:
            coverage_var.set(refresh_coverage_text(mill))

    compare_pane = CompareReviewPane(
        compare_tab,
        get_settings=_current_settings,
        on_review_changed=_on_review_changed,
        on_shortlist=lambda: run_shortlist(),
        on_compare=lambda: run_compare(),
        llm_var=llm_shortlist_var,
    )

    def show_compare_report(path) -> None:
        compare_pane.show_report(path)
        _on_review_changed()

    # --- Tab 2: Config ---
    config_tab = ttk.Frame(notebook, padding=10)
    notebook.add(config_tab, text="Config")

    cfg_btns = ttk.Frame(config_tab)
    cfg_btns.pack(side="bottom", fill="x", pady=(6, 0))
    save_btn = ttk.Button(cfg_btns, text="Save & Reload Mill")
    save_btn.pack(side="left")
    reset_btn = ttk.Button(cfg_btns, text="Reset tuning defaults")
    reset_btn.pack(side="left", padx=(8, 0))
    clear_runs_btn = ttk.Button(cfg_btns, text="Clear run archive…", state="disabled")
    clear_runs_btn.pack(side="right")
    test_llm_btn = ttk.Button(cfg_btns, text="Test LLM endpoint")
    test_llm_btn.pack(side="left", padx=(8, 0))

    config_canvas = tk.Canvas(config_tab, highlightthickness=0)
    config_scroll = ttk.Scrollbar(config_tab, orient="vertical", command=config_canvas.yview)
    config_canvas.configure(yscrollcommand=config_scroll.set)
    config_scroll.pack(side="right", fill="y")
    config_canvas.pack(side="left", fill="both", expand=True)
    config_body = ttk.Frame(config_canvas)
    config_body_id = config_canvas.create_window((0, 0), window=config_body, anchor="nw")

    def _sync_config_scroll(_event: object | None = None) -> None:
        config_canvas.configure(scrollregion=config_canvas.bbox("all"))
        config_canvas.itemconfigure(config_body_id, width=config_canvas.winfo_width())

    config_body.bind("<Configure>", _sync_config_scroll)
    config_canvas.bind("<Configure>", _sync_config_scroll)

    def _on_config_wheel(event: tk.Event) -> None:
        if getattr(event, "num", None) == 4 or getattr(event, "delta", 0) > 0:
            config_canvas.yview_scroll(-1, "units")
        else:
            config_canvas.yview_scroll(1, "units")

    def _bind_config_wheel(_event: object | None = None) -> None:
        config_canvas.bind_all("<MouseWheel>", _on_config_wheel)
        config_canvas.bind_all("<Button-4>", _on_config_wheel)
        config_canvas.bind_all("<Button-5>", _on_config_wheel)

    def _unbind_config_wheel(_event: object | None = None) -> None:
        config_canvas.unbind_all("<MouseWheel>")
        config_canvas.unbind_all("<Button-4>")
        config_canvas.unbind_all("<Button-5>")

    config_canvas.bind("<Enter>", _bind_config_wheel)
    config_canvas.bind("<Leave>", _unbind_config_wheel)

    fields: dict[str, tk.StringVar] = {}
    bool_fields: dict[str, tk.BooleanVar] = {}
    lang_hint = ", ".join(available_languages()) or "en"
    ctx_hint = ", ".join(available_contexts()) or "base"
    section_frames: dict[str, ttk.LabelFrame] = {}
    for section_id, title in GUI_SECTIONS:
        if section_id == "readers":
            continue
        frame = ttk.LabelFrame(config_body, text=title, padding=8)
        frame.pack(fill="x", pady=(0, 8))
        section_frames[section_id] = frame
        row_idx = 0
        for spec in CONFIG_SPECS:
            if spec.gui_section != section_id:
                continue
            if spec.gui_widget in {"hidden", "readers", "stages"}:
                continue
            label = spec.label
            if spec.env_key == "LANGUAGE_PACKS":
                label = f"{label} ({lang_hint})"
            elif spec.env_key == "CONTEXT_PACKS":
                label = f"{label} ({ctx_hint})"
            if spec.requires_rebuild:
                label = f"{label} [rebuild]"
            if spec.gui_widget == "checkbox":
                var_b = tk.BooleanVar(value=spec.default.lower() in {"1", "true", "yes", "on"})
                bool_fields[spec.env_key] = var_b
                ttk.Checkbutton(frame, text=label, variable=var_b).grid(
                    row=row_idx, column=0, columnspan=2, sticky="w", pady=2
                )
            else:
                ttk.Label(frame, text=label, width=42, anchor="w").grid(
                    row=row_idx, column=0, sticky="w", pady=2
                )
                var = tk.StringVar()
                fields[spec.env_key] = var
                ttk.Entry(frame, textvariable=var, width=56).grid(
                    row=row_idx, column=1, sticky="ew", padx=(8, 0), pady=2
                )
            row_idx += 1
        frame.columnconfigure(1, weight=1)

    roots_frame = ttk.LabelFrame(config_body, text="Corpus roots", padding=8)
    roots_frame.pack(fill="x", pady=(0, 8))
    roots_list = tk.Listbox(roots_frame, height=4)
    roots_list.pack(fill="x")
    roots_btns = ttk.Frame(roots_frame)
    roots_btns.pack(fill="x", pady=(6, 0))

    def refresh_roots_list() -> None:
        roots_list.delete(0, "end")
        settings = load_settings()
        try:
            from grain.store.corpus import bound_corpus_roots

            roots = bound_corpus_roots(settings)
        except Exception:
            roots = {"default": settings.raw_docs_dir}
        health = {}
        try:
            from grain.watch import probe_root_health

            health = probe_root_health(settings)
        except Exception:
            health = {}
        for root_id, path in roots.items():
            row = health.get(root_id) or {}
            status = str(row.get("status") or "")
            uncertainty = str(row.get("uncertainty") or "")
            extra = f"  {status}" if status else ""
            if uncertainty:
                extra = f"{extra} ({uncertainty})"
            roots_list.insert("end", f"{root_id}  {path}{extra}")

    def gui_add_root() -> None:
        root_id = simpledialog.askstring("Add root", "Root id:", parent=root)
        if not root_id:
            return
        chosen = filedialog.askdirectory(title="Root folder", parent=root)
        if not chosen:
            return
        mill, _report = open_mill(
            warmup=False, chat=False, embeddings=False, reranker=False, index=False
        )
        try:
            mill.add_root(root_id, chosen)
            save_env_values({"CORPUS_ROOTS": mill.settings.corpus_roots})
        except Exception as exc:
            messagebox.showerror("Add root", str(exc), parent=root)
        finally:
            mill.close()
        refresh_roots_list()

    def gui_relocate_root() -> None:
        selection = roots_list.curselection()
        if not selection:
            return
        root_id = roots_list.get(selection[0]).split()[0]
        chosen = filedialog.askdirectory(title="Relocate root", parent=root)
        if not chosen:
            return
        mill, _report = open_mill(
            warmup=False, chat=False, embeddings=False, reranker=False, index=False
        )
        try:
            mill.relocate_root(chosen, root_id=root_id)
            updates: dict[str, str] = {}
            if mill.settings.corpus_roots:
                updates["CORPUS_ROOTS"] = mill.settings.corpus_roots
            if root_id == "default":
                updates["RAW_DOCS_DIR"] = str(Path(mill.settings.raw_docs_dir).resolve())
            if updates:
                save_env_values(updates)
        except Exception as exc:
            messagebox.showerror("Relocate root", str(exc), parent=root)
        finally:
            mill.close()
        refresh_roots_list()

    def gui_remove_root() -> None:
        selection = roots_list.curselection()
        if not selection:
            return
        root_id = roots_list.get(selection[0]).split()[0]
        prune = messagebox.askyesnocancel(
            "Remove root",
            f"Remove {root_id}?\n\nYes: prune its indexed documents.\n"
            "No: unbind only if the root has no indexed documents.",
            parent=root,
        )
        if prune is None:
            return
        mill, _report = open_mill(
            warmup=False, chat=False, embeddings=False, reranker=False, index=False
        )
        try:
            mill.remove_root(root_id, prune=bool(prune))
            save_env_values({"CORPUS_ROOTS": mill.settings.corpus_roots})
        except Exception as exc:
            messagebox.showerror("Remove root", str(exc), parent=root)
        finally:
            mill.close()
        refresh_roots_list()

    ttk.Button(roots_btns, text="Add…", command=gui_add_root).pack(side="left")
    ttk.Button(roots_btns, text="Relocate…", command=gui_relocate_root).pack(
        side="left", padx=(8, 0)
    )
    ttk.Button(roots_btns, text="Remove…", command=gui_remove_root).pack(
        side="left", padx=(8, 0)
    )
    refresh_roots_list()

    stage_frame = ttk.LabelFrame(
        section_frames["llm"], text="Opt-in LLM stages (off by default)", padding=8
    )
    stage_frame.grid(row=99, column=0, columnspan=2, sticky="ew", pady=(8, 0))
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

    readers_frame = ttk.LabelFrame(
        config_body, text="Readers (active / disabled / unavailable)", padding=8
    )
    readers_frame.pack(fill="x", pady=(0, 8))
    reader_vars: dict[str, tk.BooleanVar] = {}
    reader_checks: dict[str, ttk.Checkbutton] = {}
    reader_snapshot: dict[str, bool] = {}

    def refresh_reader_toggles(settings=None) -> None:
        for child in readers_frame.winfo_children():
            child.destroy()
        reader_vars.clear()
        reader_checks.clear()
        allow, disabled = configured_allow_disable(
            ",".join(getattr(settings, "readers", ()) or ()) if settings else None,
            ",".join(getattr(settings, "readers_disable", ()) or ())
            if settings
            else None,
        )
        allow_set = set(allow) if allow is not None else None
        pdf_readers = []
        builtin_readers = []
        for reader in list_readers():
            if reader.extensions == frozenset({".pdf"}):
                pdf_readers.append(reader)
            else:
                builtin_readers.append(reader)
        from grain.readers import current_pdf_reader_preference
        from mill.config import parse_pdf_reader_preference

        raw_pref = (
            ",".join(getattr(settings, "pdf_reader_preference", ()) or ())
            if settings is not None
            else ""
        )
        pref = {
            name: index
            for index, name in enumerate(
                parse_pdf_reader_preference(raw_pref)
                if raw_pref
                else current_pdf_reader_preference()
            )
        }
        pdf_readers.sort(key=lambda reader: pref.get(reader.id, 100))

        def _add_group(title: str, readers) -> None:
            ttk.Label(readers_frame, text=title).pack(anchor="w", pady=(4, 2))
            for reader in readers:
                state = reader_state(
                    reader, disabled=set(disabled), allow=allow_set,
                    allow_external_calls=settings.allow_external_calls if settings else None,
                )
                var = tk.BooleanVar(value=state == "active")
                reader_vars[reader.id] = var
                label = f"{reader.id}  [{state}]  {', '.join(sorted(reader.extensions))}"
                chk = ttk.Checkbutton(readers_frame, text=label, variable=var)
                if state in {"unavailable", "unavailable_offline"}:
                    chk.state(["disabled"])
                    var.set(False)
                chk.pack(anchor="w")
                reader_checks[reader.id] = chk

        _add_group("PDF", pdf_readers)
        _add_group("Builtin (non-PDF)", builtin_readers)
        reader_snapshot.clear()
        reader_snapshot.update({rid: bool(var.get()) for rid, var in reader_vars.items()})

    refresh_reader_toggles()

    # --- Helpers ---
    def show_progress_bar() -> None:
        if not progress_bar.winfo_ismapped():
            progress_bar.pack(fill="x", padx=10, pady=(0, 6))

    def hide_progress_bar() -> None:
        progress_bar.stop()
        progress_bar.configure(mode="determinate", value=0)
        progress_bar.pack_forget()

    def apply_progress(event: Progress) -> None:
        show_progress_bar()
        progress_bar.stop()
        total = max(event.total, 1)
        progress_bar.configure(mode="determinate", maximum=total, value=min(event.current, total))
        status_var.set(event.label())

    progress_gate = ProgressGate(ui, apply_progress)
    busy_gate = ProgressGate(
        ui, lambda event: compare_pane.set_busy_message(event.label())
    )

    def detach_mill() -> None:
        previous = mill_ref["mill"]
        mill_ref["mill"] = None
        if previous is None:
            return
        closer = getattr(previous, "close", None)
        if callable(closer):
            try:
                closer()
            except Exception:
                pass

    def start_progress(message: str) -> None:
        show_progress_bar()
        progress_bar.configure(mode="indeterminate", maximum=100, value=0)
        progress_bar.start(12)
        status_var.set(message)

    def set_inspector(text: str) -> None:
        inspector.configure(state="normal")
        inspector.delete("1.0", "end")
        inspector.insert("end", text)
        inspector.configure(state="disabled")

    def set_controls(enabled: bool) -> None:
        state = "normal" if enabled else "disabled"
        query_entry.configure(state=state)
        search_btn.configure(state=state)
        no_log_check.configure(state=state)
        ingest_btn.configure(state=state)
        if not enabled:
            open_btn.configure(state="disabled")
        compare_btn.configure(state=state)
        compare_pane.set_controls_enabled(enabled)
        rebuild_btn.configure(state=state)
        browse_import_btn.configure(state=state)
        use_root_btn.configure(state=state)
        save_btn.configure(state=state)
        reset_btn.configure(state=state)
        clear_runs_btn.configure(state=state)

    def populate_config_form(settings) -> None:
        for spec in CONFIG_SPECS:
            if spec.env_key in fields:
                fields[spec.env_key].set(format_spec_value(settings, spec))
            elif spec.env_key in bool_fields:
                bool_fields[spec.env_key].set(bool(getattr(settings, spec.attr)))
        refresh_reader_toggles(settings)
        compare_pane.refresh_mode_label()
        rewrite_var.set("rewrite" in settings.llm_stages)
        assess_var.set("assess" in settings.llm_stages)

    def reset_tuning_defaults() -> None:
        for spec in CONFIG_SPECS:
            if not spec.reset_tuning:
                continue
            if spec.env_key in fields:
                fields[spec.env_key].set(spec.default)
            elif spec.env_key in bool_fields:
                bool_fields[spec.env_key].set(
                    spec.default.lower() in {"1", "true", "yes", "on"}
                )
        status_var.set("Query/scoring fields reset to defaults — Save to apply.")

    def refresh_coverage_text(mill: Mill) -> str:
        from grain.compare import latest_diff_report, load_diff_rows
        from grain.readers.review import load_review, queue_stats

        from grain.structure import ok_sidecar_coverage

        if not mill.index_ready:
            return "Index is not open. Ingest to create a corpus."
        cov = corpus_coverage_for(mill.settings, store=mill.store)
        chunks = mill.store.count()
        extras = []
        if cov.skipped:
            extras.append(f"{len(cov.skipped)} skip_index")
        if cov.failed:
            extras.append(f"{len(cov.failed)} failed")
        if cov.stale:
            extras.append(f"{len(cov.stale)} stale")
        if cov.duplicates:
            extras.append(f"{len(cov.duplicates)} dup")
        _present, missing_sidecars = ok_sidecar_coverage(mill.settings, mill.store)
        if missing_sidecars:
            extras.append(f"{len(missing_sidecars)} missing sidecars")
        latest = latest_diff_report(settings=mill.settings)
        if latest is not None:
            review = load_review(mill.settings)
            stats = queue_stats(
                load_diff_rows(latest),
                review,
                raw_docs_dir=mill.settings.raw_docs_dir,
            )
            if stats.pending:
                extras.append(f"{stats.pending} review pending")
        suffix = f" · {', '.join(extras)}" if extras else ""
        watch_line = ""
        try:
            from grain.watch import format_monitor_status

            watch_line = " · " + format_monitor_status(mill.settings)
        except Exception:
            watch_line = ""
        return (
            f"{len(cov.ingested)}/{len(cov.corpus)} files indexed · "
            f"{chunks} chunks ({mill.settings.store_backend}){suffix}{watch_line}"
        )

    def boot() -> None:
        ui(set_controls, False)

        def on_status(msg: str) -> None:
            ui(status_var.set, msg)

        def on_progress(event: Progress) -> None:
            progress_gate(event)

        ui(start_progress, "Starting Mill…")
        try:
            settings = load_session_settings()
            ui(populate_config_form, settings)
            mill, report = open_mill(
                settings, warmup=True, on_status=on_status, on_progress=on_progress
            )
            assert report is not None
            cov_line = refresh_coverage_text(mill)
        except Exception as boot_exc:
            err_msg = str(boot_exc)

            def _fail() -> None:
                nonlocal busy
                busy = False
                hide_progress_bar()
                notice = boot_notice["text"]
                boot_notice["text"] = ""
                status_var.set(f"Setup failed: {err_msg}{notice}")
                save_btn.configure(state="normal")
                reset_btn.configure(state="normal")
            ui(_fail)
            return

        def _done() -> None:
            nonlocal busy
            busy = False
            mill_ref["mill"] = mill
            coverage_var.set(cov_line)
            hide_progress_bar()
            nonlocal ingest_after_boot
            should_ingest = ingest_after_boot
            ingest_after_boot = False
            notice = boot_notice["text"]
            boot_notice["text"] = ""
            if report.ok:
                stages = (
                    ", ".join(mill.settings.llm_stages)
                    if mill.settings.llm_stages
                    else "LLM-free"
                )
                packs = ",".join(mill.settings.language_packs + mill.settings.context_packs)
                status_var.set(f"Ready · {stages} · packs={packs}{notice}")
                set_controls(True)
                query_entry.focus_set()
                from grain.compare import latest_diff_report

                latest = latest_diff_report(settings=mill.settings)
                if latest is not None:
                    show_compare_report(latest)
                if should_ingest:
                    run_ingest(False)
            else:
                status_var.set("Warmup warnings: " + "; ".join(report.errors) + notice)
                set_controls(report.embeddings_ok and report.index_ok)
                if report.embeddings_ok:
                    ingest_btn.configure(state="normal")
                    rebuild_btn.configure(state="normal")
                    browse_import_btn.configure(state="normal")
                save_btn.configure(state="normal")
                reset_btn.configure(state="normal")

        ui(_done)

    def _selected_citation() -> tuple[str, str, int | None] | None:
        sel = tree.selection()
        if not sel:
            return None
        values = tree.item(sel[0], "values")
        if len(values) < 4:
            return None
        span_id = str(values[3])
        path = str(values[4]) if len(values) > 4 else ""
        page_raw = str(values[2]).strip()
        page = int(page_raw) if page_raw.isdigit() else None
        return span_id, path, page

    last_open_at = {"t": 0.0}

    def open_selected_doc(_event: object | None = None) -> None:
        mill = mill_ref["mill"]
        citation = _selected_citation()
        if mill is None or citation is None:
            return
        now = time.monotonic()
        if now - last_open_at["t"] < 0.4:
            return
        last_open_at["t"] = now
        _span_id, path, page = citation
        if not path:
            hit = mill.resolve_one(_span_id, include_bbox=False)
            meta = (hit or {}).get("metadata") or {}
            path = str(meta.get("source") or "")
            if page is None and meta.get("page") is not None:
                page = int(meta["page"])
        try:
            opened = open_corpus_doc(path, mill.settings.raw_docs_dir, page)
        except Exception as exc:
            status_var.set(f"Could not open document: {exc}")
            return
        loc = f" p.{page}" if page is not None else ""
        status_var.set(f"Opened {opened.name}{loc}")

    def on_select_row(_event: object | None = None) -> None:
        mill = mill_ref["mill"]
        if mill is None:
            return
        citation = _selected_citation()
        if citation is None:
            open_btn.configure(state="disabled")
            return
        span_id, path, _page = citation
        open_btn.configure(state="normal" if path else "disabled")
        hit = mill.resolve_one(span_id, include_bbox=False)
        if hit is None:
            set_inspector(f"Span {span_id} not found in index.")
            return
        meta = hit.get("metadata") or {}
        header = f"id={span_id}  source={meta.get('source', '?')}  p.{meta.get('page', '?')}\n{'─' * 60}\n"
        set_inspector(header + (hit.get("text") or ""))

    def on_tree_click(event: tk.Event) -> None:
        row = tree.identify_row(event.y)
        col = tree.identify_column(event.x)
        if not row:
            return
        tree.selection_set(row)
        on_select_row()
        if col == "#2":
            open_selected_doc()

    def on_tree_motion(event: tk.Event) -> None:
        col = tree.identify_column(event.x)
        row = tree.identify_row(event.y)
        tree.configure(cursor="hand2" if row and col == "#2" else "")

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
        open_btn.configure(state="disabled")
        start_progress("Searching…")
        write_run = not no_log_var.get()

        def _worker() -> None:
            try:
                res: QueryResult = mill.query(
                    q,
                    write_run=write_run,
                    on_status=lambda m: ui(status_var.set, m),
                    on_progress=progress_gate,
                )
            except Exception as query_exc:
                err_msg = str(query_exc)

                def _err() -> None:
                    nonlocal busy
                    busy = False
                    set_controls(True)
                    hide_progress_bar()
                    status_var.set(f"Query error: {err_msg}")
                    set_inspector(f"Error: {err_msg}")
                ui(_err)
                return

            def _show() -> None:
                nonlocal busy
                busy = False
                set_controls(True)
                hide_progress_bar()
                for span in res.spans:
                    tree.insert(
                        "",
                        "end",
                        values=(
                            span.get("score", ""),
                            span.get("source", "?"),
                            span.get("page", ""),
                            span.get("id", ""),
                            span.get("path", ""),
                        ),
                    )
                open_btn.configure(state="disabled")
                trace = " → ".join(res.trace)
                unlogged = "" if res.logged else " · not logged"
                status_var.set(
                    f"{len(res.spans)} spans · query={res.effective_query!r} · {trace}{unlogged}"
                )
                if res.spans:
                    first = tree.get_children()[0]
                    tree.selection_set(first)
                    on_select_row()
                else:
                    set_inspector("No viable passages cleared the threshold.")

            ui(_show)

        threading.Thread(target=_worker, daemon=True).start()

    def clear_runs() -> None:
        nonlocal busy
        from mill.runs import clear_run_archive

        mill = mill_ref["mill"]
        if busy or mill is None:
            return
        settings = mill.settings
        try:
            days = confirm_clear_run_archive(
                settings,
                lambda title, text: messagebox.askyesno(
                    title, text, icon="warning", default="no", parent=root
                ),
            )
        except Exception as exc:
            status_var.set(f"Clear run archive failed: {exc}")
            return
        if days is None:
            return
        if not days:
            status_var.set("No archived runs to clear.")
            return
        busy = True
        set_controls(False)
        start_progress("Clearing run archive…")

        def _worker() -> None:
            try:
                report = clear_run_archive(settings, expected=days, reason="explicit clear (GUI)")
                message = f"Cleared {report.rows} archived runs over {len(report.days)} days."
                if report.kept:
                    message += f" {len(report.kept)} days had changed and were skipped."
            except Exception as exc:
                message = f"Clear run archive failed: {exc}"

            def _done() -> None:
                nonlocal busy
                busy = False
                set_controls(True)
                hide_progress_bar()
                status_var.set(message)

            ui(_done)

        threading.Thread(target=_worker, daemon=True).start()

    def run_compare() -> None:
        nonlocal busy
        mill = mill_ref["mill"]
        if busy or mill is None:
            return
        busy = True
        set_controls(False)
        use_llm = bool(llm_shortlist_var.get())
        status_var.set("Comparing readers…")
        start_progress("Comparing readers…")
        compare_pane.set_busy_message(
            "Sequential compare running…"
            + (" LLM shortlist after flags." if use_llm else "")
        )

        def _worker() -> None:
            from grain.compare import compare_readers

            def _progress(event: Progress) -> None:
                progress_gate(event)
                busy_gate(event)

            try:
                result = compare_readers(
                    mill.settings,
                    on_status=lambda m: ui(status_var.set, m),
                    on_progress=_progress,
                    llm=use_llm,
                )
            except Exception as compare_exc:
                err_msg = str(compare_exc)

                def _err() -> None:
                    nonlocal busy
                    busy = False
                    set_controls(True)
                    hide_progress_bar()
                    status_var.set(f"Compare error: {err_msg}")
                    compare_pane.set_busy_message(f"Error: {err_msg}")

                ui(_err)
                return

            def _done() -> None:
                nonlocal busy
                busy = False
                set_controls(True)
                hide_progress_bar()
                show_compare_report(result.report_path)
                notebook.select(compare_tab)
                extra = ""
                if use_llm and result.rows:
                    header = result.rows[0]
                    extra = (
                        f" · LLM {header.get('llm_suggested', 0)} suggested"
                        f" / {header.get('llm_pending', 0)} pending"
                    )
                status_var.set(
                    f"Compare done · {result.flagged_files} files · "
                    f"{result.flagged_pages} pages flagged{extra}"
                )

            ui(_done)

        threading.Thread(target=_worker, daemon=True).start()

    def run_shortlist() -> None:
        nonlocal busy
        mill = mill_ref["mill"]
        if busy or mill is None:
            return
        from grain.compare import latest_diff_report, load_diff_rows
        from grain.readers.shortlist import shortlist_readers, stamp_compare_report

        report_path = latest_diff_report(settings=mill.settings)
        if report_path is None:
            status_var.set("No reader-diff report. Compare readers first.")
            return
        busy = True
        set_controls(False)
        status_var.set("LLM shortlist…")
        start_progress("LLM shortlist…")
        compare_pane.set_busy_message("LLM shortlist running…")

        def _worker() -> None:
            def _progress(event: Progress) -> None:
                progress_gate(event)
                busy_gate(event)

            try:
                result = shortlist_readers(
                    mill.settings,
                    load_diff_rows(report_path),
                    report_path=report_path,
                    on_status=lambda m: ui(status_var.set, m),
                    on_progress=_progress,
                )
                stamp_compare_report(report_path, result)
            except Exception as shortlist_exc:
                err_msg = str(shortlist_exc)

                def _err() -> None:
                    nonlocal busy
                    busy = False
                    set_controls(True)
                    hide_progress_bar()
                    status_var.set(f"Shortlist error: {err_msg}")
                    compare_pane.set_busy_message(f"Error: {err_msg}")

                ui(_err)
                return

            def _done() -> None:
                nonlocal busy
                busy = False
                set_controls(True)
                hide_progress_bar()
                show_compare_report(report_path)
                notebook.select(compare_tab)
                status_var.set(
                    f"LLM shortlist · {result.suggested} suggested · "
                    f"{result.pending_llm} pending · {result.failed} failed"
                )

            ui(_done)

        threading.Thread(target=_worker, daemon=True).start()

    def run_ingest(rebuild: bool, paths: list[Path] | None = None) -> None:
        nonlocal busy
        mill = mill_ref["mill"]
        if busy or mill is None:
            return
        if rebuild and not messagebox.askyesno(
            "Rebuild corpus",
            "Delete the current index, run all enabled PDF readers, then re-embed reviewed/default flour?",
            parent=root,
        ):
            return
        busy = True
        set_controls(False)
        if rebuild:
            msg = "Rebuilding corpus…"
        elif paths:
            msg = f"Ingesting {len(paths)} file(s)…"
        else:
            msg = "Ingesting new documents…"
        set_inspector(msg)
        start_progress(msg)

        def _worker() -> None:
            try:
                written = mill.ingest(
                    rebuild=rebuild,
                    paths=paths,
                    on_status=lambda m: ui(status_var.set, m),
                    on_progress=progress_gate,
                )
                cov = corpus_coverage_for(mill.settings, store=mill.store)
                cov_line = refresh_coverage_text(mill)
                summary = f"Wrote {written} chunks.\n\n{format_coverage(cov)}"
                done = f"Ingest done ({written} chunks)."
                if cov.stale:
                    done += f" {len(cov.stale)} file(s) failed to update."
            except Exception as ingest_exc:
                err_msg = str(ingest_exc)

                def _err() -> None:
                    nonlocal busy
                    busy = False
                    set_controls(True)
                    hide_progress_bar()
                    status_var.set(f"Ingest error: {err_msg}")
                    set_inspector(f"Error: {err_msg}")
                ui(_err)
                return

            def _done() -> None:
                nonlocal busy
                busy = False
                set_controls(True)
                hide_progress_bar()
                coverage_var.set(cov_line)
                status_var.set(done)
                set_inspector(summary)

            ui(_done)

        threading.Thread(target=_worker, daemon=True).start()

    def consume_sources(sources: list[Path]) -> None:
        mill = mill_ref["mill"]
        if busy or mill is None or not sources:
            return
        try:
            imported = import_paths_into_corpus(mill.settings.raw_docs_dir, sources)
        except (OSError, ValueError) as exc:
            messagebox.showerror("Import failed", str(exc), parent=root)
            return
        if not imported:
            messagebox.showinfo(
                "Nothing to ingest",
                "No supported documents found in the dropped/selected paths.",
                parent=root,
            )
            return
        status_var.set(f"Imported {len(imported)} file(s) — ingesting…")
        run_ingest(False, paths=imported)

    def on_drop(event: object) -> None:
        data = getattr(event, "data", "") or ""
        paths = _parse_drop_paths(str(data))
        if paths:
            consume_sources(paths)

    def browse_import() -> None:
        chosen = filedialog.askdirectory(title="Folder to import into corpus", parent=root)
        if chosen:
            consume_sources([Path(chosen)])

    def use_as_corpus_root() -> None:
        nonlocal ingest_after_boot
        if busy:
            return
        chosen = filedialog.askdirectory(title="Use folder as RAW_DOCS_DIR", parent=root)
        if not chosen:
            return
        fields["RAW_DOCS_DIR"].set(chosen)
        if not messagebox.askyesno(
            "Set corpus root",
            f"Set RAW_DOCS_DIR to:\n{chosen}\n\nSave .env, reload Mill, then ingest?",
            parent=root,
        ):
            return
        ingest_after_boot = True
        save_and_reload()

    def save_and_reload() -> None:
        nonlocal busy
        if busy:
            return
        stages = []
        if rewrite_var.get():
            stages.append("rewrite")
        if assess_var.get():
            stages.append("assess")
        updates = {key: var.get().strip() for key, var in fields.items()}
        for key, var in bool_fields.items():
            updates[key] = "true" if var.get() else "false"
        updates["MILL_LLM_STAGES"] = ",".join(stages) if stages else "none"
        readers_changed = any(
            bool(var.get()) != reader_snapshot.get(reader_id, bool(var.get()))
            for reader_id, var in reader_vars.items()
        )
        if readers_changed:
            disabled_ids = [
                reader_id
                for reader_id, var in reader_vars.items()
                if not var.get()
                and reader_id in reader_checks
                and not reader_checks[reader_id].instate(["disabled"])
            ]
            updates["READERS"] = ""
            updates["READERS_DISABLE"] = ",".join(disabled_ids)
        try:
            configured = load_session_settings()
        except (TypeError, ValueError):
            configured = None
        try:
            normalized, rebuild_keys = validate_saved_config_updates(updates)
        except ValueError as exc:
            status_var.set(f"Config error: {exc}")
            messagebox.showerror("Invalid config", str(exc), parent=root)
            return
        changed = (
            list(normalized)
            if configured is None
            else config_keys_changed(configured, normalized)
        )
        try:
            save_env_values(normalized)
        except ValueError as exc:
            status_var.set(f"Config error: {exc}")
            messagebox.showerror("Invalid config", str(exc), parent=root)
            return
        session_overrides.update(
            {key: val for key, val in normalized.items() if key in os.environ}
        )
        mill = mill_ref["mill"]
        notice = ""
        if rebuild_keys:
            notice = " Rebuild corpus required for: " + ", ".join(rebuild_keys) + "."
        if mill is not None and not runtime_reload_needed(changed):
            try:
                fresh = load_session_settings()
            except (TypeError, ValueError) as exc:
                status_var.set(f"Saved .env, but reload failed: {exc}")
                messagebox.showerror("Invalid config", str(exc), parent=root)
                return
            mill.apply_settings(fresh)
            populate_config_form(fresh)
            status_var.set("Saved .env — query settings updated." + notice)
            return
        boot_notice["text"] = notice
        status_var.set("Saved .env — reloading Mill…" + notice)
        busy = True
        set_controls(False)
        detach_mill()
        threading.Thread(target=boot, daemon=True).start()

    def test_llm() -> None:
        url = fields["OPENAI_BASE_URL"].get().strip()
        model = fields["LLM_MODEL"].get().strip() or "auto"
        allow_remote = bool(bool_fields["LLM_ALLOW_REMOTE"].get())
        status_var.set(f"Probing {url}…")

        def _worker() -> None:
            probe_settings, key_withheld = endpoint_test_settings(
                load_session_settings(), url, model, allow_remote=allow_remote
            )
            probe = probe_chat(probe_settings)
            msg = (
                f"LLM OK: {probe.base_url} · model={probe.served_model}"
                if probe.ok
                else f"LLM FAIL: {probe.error}"
            )
            if key_withheld and probe.reachable:
                msg += " (unsaved URL: no API key sent; save .env to test auth)"
            ui(status_var.set, msg)

        threading.Thread(target=_worker, daemon=True).start()

    tree.bind("<<TreeviewSelect>>", on_select_row)
    tree.bind("<ButtonRelease-1>", on_tree_click)
    tree.bind("<Double-1>", lambda _e: open_selected_doc())
    tree.bind("<Motion>", on_tree_motion)
    open_btn.configure(command=open_selected_doc)
    search_btn.configure(command=run_query_submit)
    query_entry.bind("<Return>", run_query_submit)
    ingest_btn.configure(command=lambda: run_ingest(False))
    compare_btn.configure(command=run_compare)
    rebuild_btn.configure(command=lambda: run_ingest(True))
    browse_import_btn.configure(command=browse_import)
    use_root_btn.configure(command=use_as_corpus_root)
    save_btn.configure(command=save_and_reload)
    reset_btn.configure(command=reset_tuning_defaults)
    clear_runs_btn.configure(command=clear_runs)
    test_llm_btn.configure(command=test_llm)

    if _HAS_DND:
        for widget in (drop_frame, drop_label):
            widget.drop_target_register(DND_FILES)
            widget.dnd_bind("<<Drop>>", on_drop)

    def start_boot() -> None:
        nonlocal busy
        busy = True
        set_controls(False)
        threading.Thread(target=boot, daemon=True).start()

    def on_close() -> None:
        detach_mill()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_close)
    pump()
    start_boot()
    root.mainloop()


if __name__ == "__main__":
    main()
