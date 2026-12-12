"""Chat window.

Start with `uv run python gui.py`, `uv run python -m aleo_mill`, or `uv run aleo-mill gui`.
"""

from __future__ import annotations

import threading
import tkinter as tk
from tkinter import scrolledtext

from aleo_mill.config import load_settings
from aleo_mill.query import ask

# One box, turning through its four corners.
SPINNER = ("▖", "▘", "▝", "▗")


def main() -> None:
    settings = load_settings()
    root = tk.Tk()
    root.title("Aleo Mill")
    root.geometry("720x560")

    transcript = scrolledtext.ScrolledText(root, wrap="word", state="disabled")
    transcript.pack(fill="both", expand=True, padx=8, pady=(8, 4))

    status = tk.StringVar(value="")
    tk.Label(root, textvariable=status, anchor="w", height=1).pack(fill="x", padx=8)

    row = tk.Frame(root)
    row.pack(fill="x", padx=8, pady=(0, 8))
    entry = tk.Entry(row)
    entry.pack(side="left", fill="x", expand=True)
    send = tk.Button(row, text="Send")
    send.pack(side="left", padx=(8, 0))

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
        status.set("")
        transcript.configure(state="normal")
        start = spin_line()
        if transcript.get(start, f"{start} lineend") in SPINNER:
            transcript.delete(start, f"{start} lineend")
        transcript.configure(state="disabled")

    def finish(text: str) -> None:
        nonlocal busy
        busy = False
        clear_spin()
        send.configure(state="normal")
        entry.configure(state="normal")
        write("Assistant", text)
        entry.focus_set()

    def report(text: str) -> None:
        root.after(0, note, text)

    def worker(question: str) -> None:
        try:
            text = ask(settings, question, on_status=report).answer
        except Exception as exc:
            text = f"Error: {exc}"
        root.after(0, finish, text)

    def submit(_event: object | None = None) -> None:
        nonlocal busy
        question = entry.get().strip()
        if busy or not question:
            return
        busy = True
        entry.delete(0, "end")
        send.configure(state="disabled")
        entry.configure(state="disabled")
        write("You", question)
        start_spin()
        threading.Thread(target=worker, args=(question,), daemon=True).start()

    send.configure(command=submit)
    entry.bind("<Return>", submit)
    entry.focus_set()
    root.mainloop()


if __name__ == "__main__":
    main()
