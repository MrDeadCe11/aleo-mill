"""Chat window.

Start with `uv run python gui.py`, `uv run python -m app`, or `uv run aleo-mill gui`.

Lifecycle: open window → warm Mill in background → Session.ask per turn.
"""

from __future__ import annotations

import threading
import tkinter as tk
from tkinter import scrolledtext

from app.lifecycle import open_session
from mill.runtime import WarmupReport
from mill.session import Session

# One box, turning through its four corners.
SPINNER = ("▖", "▘", "▝", "▗")


def main() -> None:
    root = tk.Tk()
    root.title("Aleo Mill")
    root.geometry("720x560")

    transcript = scrolledtext.ScrolledText(root, wrap="word", state="disabled")
    transcript.pack(fill="both", expand=True, padx=8, pady=(8, 4))

    status = tk.StringVar(value="Starting…")
    tk.Label(root, textvariable=status, anchor="w", height=1).pack(fill="x", padx=8)

    row = tk.Frame(root)
    row.pack(fill="x", padx=8, pady=(0, 8))
    entry = tk.Entry(row)
    entry.pack(side="left", fill="x", expand=True)
    send = tk.Button(row, text="Send")
    send.pack(side="left", padx=(8, 0))

    # Disabled until warmup finishes.
    send.configure(state="disabled")
    entry.configure(state="disabled")

    session: Session | None = None
    ready = False
    ready_label = "Ready"
    busy = False
    phase = ""
    spin_i = 0
    spin_job: str | None = None

    def write(speaker: str, text: str) -> None:
        transcript.configure(state="normal")
        transcript.insert("end", f"{speaker}: {text}\n\n")
        transcript.configure(state="disabled")
        transcript.see("end")

    def paint() -> None:
        status.set(f"{SPINNER[spin_i]}  {phase}".rstrip())

    def spin_line() -> str:
        return transcript.index("end-1c linestart")

    def start_spin() -> None:
        nonlocal spin_i, spin_job
        spin_i = 0
        transcript.configure(state="normal")
        transcript.insert("end-1c", SPINNER[0])
        transcript.configure(state="disabled")
        transcript.see("end")
        paint()
        spin_job = root.after(140, tick)

    def tick() -> None:
        nonlocal spin_i, spin_job
        if not busy:
            return
        spin_i = (spin_i + 1) % len(SPINNER)
        transcript.configure(state="normal")
        start = spin_line()
        transcript.delete(start, f"{start} lineend")
        transcript.insert(start, SPINNER[spin_i])
        transcript.configure(state="disabled")
        paint()
        spin_job = root.after(140, tick)

    def note(text: str) -> None:
        nonlocal phase
        phase = text
        transcript.configure(state="normal")
        transcript.insert(spin_line(), f"  {text}\n")
        transcript.configure(state="disabled")
        transcript.see("end")
        paint()

    def clear_spin() -> None:
        nonlocal spin_job, phase
        if spin_job is not None:
            root.after_cancel(spin_job)
            spin_job = None
        phase = ""
        transcript.configure(state="normal")
        start = spin_line()
        if transcript.get(start, f"{start} lineend") in SPINNER:
            transcript.delete(start, f"{start} lineend")
        transcript.configure(state="disabled")

    def show_idle_status() -> None:
        if session is not None and session.pending is not None:
            status.set("Waiting for clarification…")
        else:
            status.set(ready_label)

    def finish(text: str) -> None:
        nonlocal busy
        busy = False
        clear_spin()
        if ready and session is not None:
            send.configure(state="normal")
            entry.configure(state="normal")
            show_idle_status()
        write("Assistant", text)
        entry.focus_set()

    def report(text: str) -> None:
        root.after(0, note, text)

    def worker(question: str) -> None:
        assert session is not None
        try:
            text = session.ask(question, on_status=report).answer
        except Exception as exc:
            text = f"Error: {exc}"
        root.after(0, finish, text)

    def submit(_event: object | None = None) -> None:
        nonlocal busy
        if not ready or session is None or busy:
            return
        question = entry.get().strip()
        if not question:
            return
        busy = True
        entry.delete(0, "end")
        send.configure(state="disabled")
        entry.configure(state="disabled")
        write("You", question)
        start_spin()
        threading.Thread(target=worker, args=(question,), daemon=True).start()

    def on_boot_done(boot_session: Session, report: WarmupReport) -> None:
        nonlocal session, ready, ready_label
        session = boot_session
        if report.chat_ok and report.embeddings_ok:
            ready = True
            model = boot_session.settings.llm_model
            chunks = report.index_count if report.index_count is not None else "?"
            ready_label = f"Ready · {model} · {chunks} chunks"
            status.set(ready_label)
            send.configure(state="normal")
            entry.configure(state="normal")
            entry.focus_set()
            if report.errors:
                write("System", "Warmed with warnings:\n" + "\n".join(report.errors))
        else:
            ready = False
            status.set("Setup failed")
            detail = "\n".join(report.errors) or "Warmup failed."
            write(
                "System",
                f"{detail}\n\nStart the local chat server, check .env, then relaunch.",
            )

    def boot() -> None:
        def on_status(text: str) -> None:
            root.after(0, status.set, text)

        try:
            boot_session, report = open_session(on_status=on_status)
            assert report is not None
        except Exception as exc:
            msg = f"{exc}\n\nFix settings and relaunch."

            def fail() -> None:
                status.set("Setup failed")
                write("System", msg)

            root.after(0, fail)
            return
        root.after(0, on_boot_done, boot_session, report)

    send.configure(command=submit)
    entry.bind("<Return>", submit)
    threading.Thread(target=boot, daemon=True).start()
    root.mainloop()


if __name__ == "__main__":
    main()
