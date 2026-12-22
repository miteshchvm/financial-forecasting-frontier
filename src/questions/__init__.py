"""Question-by-question answers to the five official Module 7 question documents.

Each ``partN`` module holds one function per official question. A function is
registered with :func:`question`, which stores the official wording and a short
note on the approach. :func:`run_part` executes the functions in order, captures
exactly what they print, and writes the text to ``artifacts/questions/partN/``.
``scripts/build_parts.py`` later places the *same* source code and the *same*
captured output in the five Word documents, so both always agree.
"""
from __future__ import annotations

import contextlib
import inspect
import io
import json
import time
from datetime import datetime
from pathlib import Path

from config import ARTIFACT_DIR

QUESTION_DIR = ARTIFACT_DIR / "questions"
REGISTRY: dict[int, list[dict]] = {}


def question(part: int, qid: str, section: str, text: str, approach: str, images: tuple[str, ...] = ()):
    """Register a function as the answer to one official question."""

    def wrap(func):
        REGISTRY.setdefault(part, []).append({
            "id": qid, "section": section, "question": text, "approach": approach,
            "images": list(images), "func": func,
        })
        return func

    return wrap


def source_of(func) -> str:
    """Source of an answer function without its decorator (used in the documents)."""
    lines = inspect.getsource(func).splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("def "))
    return "\n".join(lines[start:])


class _Tee(io.StringIO):
    """Capture printed text and echo it to the real console."""

    def __init__(self, stream):
        super().__init__()
        self.stream = stream

    def write(self, text):
        self.stream.write(text)
        return super().write(text)


def run_part(part: int, ctx: dict) -> list[dict]:
    """Run every registered question of one part and save its printed output."""
    import sys

    out_dir = QUESTION_DIR / f"part{part}"
    out_dir.mkdir(parents=True, exist_ok=True)
    ctx["out_dir"] = out_dir
    index = []
    for item in REGISTRY[part]:
        print(f"\n=== {item['id']}  {item['question'][:90]}")
        tee = _Tee(sys.stdout)
        t0 = time.perf_counter()
        with contextlib.redirect_stdout(tee):
            item["func"](ctx)
        seconds = round(time.perf_counter() - t0, 2)
        name = item["id"].replace(".", "_") + ".txt"
        (out_dir / name).write_text(tee.getvalue().rstrip() + "\n", encoding="utf-8")
        index.append({k: item[k] for k in ("id", "section", "question", "approach", "images")}
                     | {"function": item["func"].__name__, "output": name, "seconds": seconds})
    payload = {"part": part, "run_at": datetime.now().isoformat(timespec="seconds"),
               "spark": ctx["spark"].version, "master": ctx["spark"].sparkContext.master,
               "questions": index}
    (out_dir / "index.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return index
