"""Opt-in local LLM shortlist for flagged PDF reader diffs (Step 4, Phase 3).

Advisory only. Writes suggestions to the corpus `state.db`. Never mutates
the live index or human review decisions.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from grain.compare import flagged_rows
from grain.readers.review import review_key, save_suggestions
from grain.store.corpus import configured_roots
from mill.config import (
    ChatProbe,
    EndpointPolicyError,
    Settings,
    check_llm_endpoint,
    llm_http_client,
    probe_chat,
    sdk_api_key,
)
from mill.llm import complete_result
from mill.progress import ProgressFn, notify
from openai import OpenAI
from mill.prompts import READER_SELECT_SYSTEM

CompleteFn = Callable[..., Any]
ProbeFn = Callable[..., Any]

READER_SELECT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "reader_id": {"type": "string"},
        "confidence": {"type": "number"},
        "reason_codes": {"type": "array", "items": {"type": "string"}},
        "notes": {"type": "string"},
    },
    "required": ["reader_id", "confidence", "reason_codes", "notes"],
    "additionalProperties": False,
}

_EXCERPT_CHARS = 900
_EN_WORD_RE = re.compile(r"[A-Za-z]{3,}")


@dataclass
class ShortlistResult:
    path: Path
    llm_model: str = ""
    llm_ok: bool = False
    error: str = ""
    suggested: int = 0
    pending_llm: int = 0
    failed: int = 0
    rows: list[dict[str, Any]] = field(default_factory=list)


def _extract_json(text: str) -> dict[str, Any] | None:
    text = (text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        val = json.loads(text)
        return val if isinstance(val, dict) else None
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        val = json.loads(match.group(0))
        return val if isinstance(val, dict) else None
    except json.JSONDecodeError:
        return None


def _clip(text: str, limit: int = _EXCERPT_CHARS) -> str:
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    return text[: limit - 1] + "…"


def excerpt_quality(text: str) -> str:
    """Classify a Mill excerpt as empty, garbled, or readable."""
    cleaned = (text or "").strip()
    if not cleaned:
        return "empty"
    weird = sum(ord(ch) > 127 for ch in cleaned)
    words = _EN_WORD_RE.findall(cleaned)
    if len(cleaned) >= 40 and (weird / len(cleaned)) >= 0.20:
        return "garbled"
    if len(cleaned) >= 80 and len(words) < 8:
        return "garbled"
    return "readable"


def _readable_candidates(row: dict[str, Any]) -> list[str]:
    samples = row.get("samples") or {}
    if not isinstance(samples, dict):
        return []
    scored: list[tuple[int, str]] = []
    for reader_id, text in samples.items():
        body = str(text or "")
        if excerpt_quality(body) != "readable":
            continue
        scored.append((len(_EN_WORD_RE.findall(body)), str(reader_id).strip().lower()))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [reader_id for _, reader_id in scored]


def _candidate_readers(row: dict[str, Any]) -> list[str]:
    samples = row.get("samples") or {}
    ids: list[str] = []
    if isinstance(samples, dict):
        ids.extend(str(k) for k in samples if str(k).strip())
    for rid in row.get("readers") or []:
        name = str(rid).strip()
        if name and name not in ids:
            ids.append(name)
    return ids


def _metrics_for_source(
    rows: Sequence[dict[str, Any]],
    source: str,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in rows:
        if row.get("kind") != "metrics":
            continue
        if str(row.get("source") or "") != source:
            continue
        out.append(
            {
                "reader_id": row.get("reader_id"),
                "state": row.get("state"),
                "pages_with_text": row.get("pages_with_text"),
                "chars": row.get("chars"),
                "headings": row.get("headings"),
                "tables": row.get("tables"),
                "figures": row.get("figures"),
                "error": row.get("error") or "",
            }
        )
    return out


def _prompt_for_row(
    row: dict[str, Any],
    *,
    metrics: Sequence[dict[str, Any]],
    raw_docs_dir: Path | None,
    roots: dict[str, Path] | None = None,
) -> str:
    source = str(row.get("source") or "")
    key = review_key(source, raw_docs_dir=raw_docs_dir, roots=roots)
    samples = row.get("samples") or {}
    excerpts: list[str] = []
    qualities: list[str] = []
    if isinstance(samples, dict):
        for reader_id, text in samples.items():
            body = str(text or "")
            qualities.append(f"{reader_id}={excerpt_quality(body)}")
            excerpts.append(f"=== {reader_id} ===\n{_clip(body) or '(empty)'}")
    page = row.get("page")
    lines = [
        f"kind: {row.get('kind')}",
        f"source: {key}",
        f"page: {page if page is not None else '(file)'}",
        f"reasons: {', '.join(row.get('reasons') or []) or '(none)'}",
        f"candidates: {', '.join(_candidate_readers(row)) or '(none)'}",
        f"excerpt_quality: {', '.join(qualities) or '(none)'}",
        "",
        "metrics:",
        json.dumps(list(metrics), ensure_ascii=False),
        "",
        "Mill excerpts:",
        "\n\n".join(excerpts) if excerpts else "(no Mill samples)",
    ]
    return "\n".join(lines)


def _pending_row(
    row: dict[str, Any],
    *,
    raw_docs_dir: Path | None,
    state: str,
    notes: str,
    roots: dict[str, Path] | None = None,
) -> dict[str, Any]:
    source = str(row.get("source") or "")
    return {
        "source": review_key(source, raw_docs_dir=raw_docs_dir, roots=roots),
        "page": None if row.get("page") is None else int(row["page"]),
        "reader_id": "",
        "confidence": None,
        "reason_codes": [],
        "notes": notes,
        "state": state,
    }


def _parse_suggestion(
    raw: dict[str, Any],
    *,
    allowed: Sequence[str],
) -> tuple[str, float, tuple[str, ...], str] | None:
    reader_id = str(raw.get("reader_id") or "").strip().lower()
    allowed_ids = {item.strip().lower() for item in allowed if str(item).strip()}
    if not reader_id or reader_id not in allowed_ids:
        return None
    try:
        confidence = float(raw.get("confidence"))
    except (TypeError, ValueError):
        return None
    if confidence < 0.0 or confidence > 1.0:
        return None
    codes_raw = raw.get("reason_codes") or []
    if not isinstance(codes_raw, list):
        return None
    codes = tuple(str(c).strip() for c in codes_raw if str(c).strip())
    notes = str(raw.get("notes") or "").strip()
    return reader_id, confidence, codes, notes


def _policy_probe(settings: Settings, url: str) -> ChatProbe | None:
    """A failed probe when `url` breaks the endpoint policy, else None."""
    try:
        check_llm_endpoint(url, settings)
    except EndpointPolicyError as exc:
        return ChatProbe(
            ok=False,
            base_url=url,
            reachable=False,
            auth_ok=False,
            served_model=None,
            settings=None,
            error=str(exc),
        )
    return None


def shortlist_readers(
    settings: Settings,
    rows: Sequence[dict[str, Any]],
    *,
    report_path: Path | None = None,
    client: Any = None,
    complete_fn: CompleteFn | None = None,
    probe_fn: ProbeFn | None = None,
    on_status: Callable[[str], None] | None = None,
    on_progress: ProgressFn | None = None,
) -> ShortlistResult:
    """Call the local chat endpoint for each flagged diff and write suggestions.

    Fail closed: if the local server is down, every flagged item is `pending_llm`.
    Invalid or unknown picks become `error`. Human review YAML is not read or written.
    """
    flagged = flagged_rows(rows)
    roots = configured_roots(settings)
    probe = _policy_probe(settings, settings.openai_base_url)
    if probe is None:
        probe = (probe_fn or probe_chat)(settings)
    llm_model = ""
    resolved = settings
    if getattr(probe, "ok", False) and getattr(probe, "settings", None) is not None:
        rejected = _policy_probe(settings, probe.settings.openai_base_url)
        if rejected is not None:
            probe = rejected
        else:
            resolved = replace(probe.settings, llm_allow_remote=settings.llm_allow_remote)
            llm_model = str(resolved.llm_model or getattr(probe, "served_model", "") or "")
    elif getattr(probe, "served_model", None):
        llm_model = str(probe.served_model)

    suggestions: list[dict[str, Any]] = []
    suggested = 0
    pending = 0
    failed = 0

    if not getattr(probe, "ok", False):
        error = str(getattr(probe, "error", None) or "local chat endpoint unavailable")
        for row in flagged:
            suggestions.append(
                _pending_row(
                    row,
                    raw_docs_dir=settings.raw_docs_dir,
                    state="pending_llm",
                    notes=error,
                    roots=roots,
                )
            )
            pending += 1
        path = save_suggestions(
            settings,
            suggestions,
            llm_model=llm_model,
            report_path=report_path,
            error=error,
        )
        notify(
            on_status,
            on_progress,
            current=max(len(flagged), 1),
            total=max(len(flagged), 1),
            message=error,
            stage="Shortlist",
        )
        return ShortlistResult(
            path=path,
            llm_model=llm_model,
            llm_ok=False,
            error=error,
            suggested=0,
            pending_llm=pending,
            failed=0,
            rows=suggestions,
        )

    completer = complete_fn or complete_result
    owned: OpenAI | None = None
    if client is None and complete_fn is None and flagged:
        base_url = check_llm_endpoint(resolved.openai_base_url, resolved)
        owned = OpenAI(
            base_url=base_url,
            api_key=sdk_api_key(resolved.openai_api_key),
            http_client=llm_http_client(),
        )
        client = owned
    try:
        return _shortlist_flagged(
            settings,
            rows,
            flagged,
            report_path=report_path,
            client=client,
            completer=completer,
            resolved=resolved,
            llm_model=llm_model,
            on_status=on_status,
            on_progress=on_progress,
        )
    finally:
        if owned is not None:
            closer = getattr(owned, "close", None)
            if callable(closer):
                closer()


def _shortlist_flagged(
    settings: Settings,
    rows: Sequence[dict[str, Any]],
    flagged: Sequence[dict[str, Any]],
    *,
    report_path: Path | None,
    client: Any,
    completer: CompleteFn,
    resolved: Settings,
    llm_model: str,
    on_status: Callable[[str], None] | None,
    on_progress: ProgressFn | None,
) -> ShortlistResult:
    suggestions: list[dict[str, Any]] = []
    suggested = 0
    pending = 0
    failed = 0
    total = len(flagged)
    roots = configured_roots(settings)
    for index, row in enumerate(flagged, 1):
        key = review_key(
            str(row.get("source") or ""),
            raw_docs_dir=settings.raw_docs_dir,
            roots=roots,
        )
        page = row.get("page")
        label = f"{key} p.{page}" if page is not None else key
        notify(
            on_status,
            on_progress,
            current=index,
            total=max(total, 1),
            message=f"LLM shortlist {index} of {total}: {label}",
            stage="Shortlist",
        )
        allowed = _candidate_readers(row)
        user = _prompt_for_row(
            row,
            metrics=_metrics_for_source(rows, str(row.get("source") or "")),
            raw_docs_dir=settings.raw_docs_dir,
            roots=roots,
        )
        try:
            result = completer(
                resolved,
                READER_SELECT_SYSTEM,
                user,
                client=client,
                json_schema=READER_SELECT_SCHEMA,
                schema_name="reader_select",
            )
            content = str(getattr(result, "content", "") or "")
            parsed = _extract_json(content)
            picked = _parse_suggestion(parsed, allowed=allowed) if parsed else None
        except Exception as exc:
            suggestions.append(
                _pending_row(
                    row,
                    raw_docs_dir=settings.raw_docs_dir,
                    state="pending_llm",
                    notes=str(exc),
                    roots=roots,
                )
            )
            pending += 1
            continue
        if picked is None:
            suggestions.append(
                _pending_row(
                    row,
                    raw_docs_dir=settings.raw_docs_dir,
                    state="error",
                    notes="invalid LLM JSON or unknown reader_id",
                    roots=roots,
                )
            )
            failed += 1
            continue
        reader_id, confidence, codes, notes = picked
        samples = row.get("samples") or {}
        chosen_text = ""
        if isinstance(samples, dict):
            for key, text in samples.items():
                if str(key).strip().lower() == reader_id:
                    chosen_text = str(text or "")
                    break
        quality = excerpt_quality(chosen_text)
        readable = _readable_candidates(row)
        if quality != "readable" and readable:
            replacement = readable[0]
            notes = (
                f"{reader_id} excerpt is {quality}; "
                f"{replacement} is the readable extract."
            )
            codes = tuple([*codes, "readability_guard"])
            reader_id = replacement
        suggestions.append(
            {
                "source": review_key(
                    str(row.get("source") or ""),
                    raw_docs_dir=settings.raw_docs_dir,
                    roots=roots,
                ),
                "page": None if row.get("page") is None else int(row["page"]),
                "reader_id": reader_id,
                "confidence": confidence,
                "reason_codes": list(codes),
                "notes": notes,
                "state": "suggested",
            }
        )
        suggested += 1

    path = save_suggestions(
        settings,
        suggestions,
        llm_model=llm_model,
        report_path=report_path,
    )
    return ShortlistResult(
        path=path,
        llm_model=llm_model,
        llm_ok=True,
        error="",
        suggested=suggested,
        pending_llm=pending,
        failed=failed,
        rows=suggestions,
    )


def shortlist_ran(shortlist: ShortlistResult) -> bool:
    """True when the shortlist finished every flagged row without pending LLM work."""
    return bool(shortlist.llm_ok) and int(shortlist.pending_llm or 0) == 0


def stamp_compare_report(report_path: Path, shortlist: ShortlistResult) -> None:
    """Write LLM shortlist stamp onto the compare report header."""
    if not report_path.is_file():
        return
    raw = report_path.read_bytes()
    newline = raw.find(b"\n")
    first = raw if newline < 0 else raw[:newline]
    rest = b"" if newline < 0 else raw[newline + 1 :]
    header = json.loads(first.decode("utf-8"))
    if not isinstance(header, dict):
        return
    header["llm_shortlist"] = shortlist_ran(shortlist)
    header["llm_model"] = shortlist.llm_model
    header["llm_ok"] = shortlist.llm_ok
    header["llm_error"] = shortlist.error
    header["llm_suggested"] = shortlist.suggested
    header["llm_pending"] = shortlist.pending_llm
    header["llm_failed"] = shortlist.failed
    stamped = json.dumps(header, ensure_ascii=False, default=str).encode("utf-8")
    report_path.write_bytes(stamped + b"\n" + rest)
