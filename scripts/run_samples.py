"""Generate the two required sample runs into samples/ (needs real API keys in .env).

    python scripts/run_samples.py
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

from scout.runner import build_graph, new_thread_config, open_store, resume, save_outputs, start  # noqa: E402
from scout.schemas import HiringRequest  # noqa: E402


def answer(question: str) -> str:
    """Scripted human for the ambiguous run: answer by what the question is about."""
    q = question.lower()
    if any(w in q for w in ("kind", "type", "which engineer", "discipline", "software", "civil")):
        return "Software engineer"
    if any(w in q for w in ("city", "texas", "location", "where", "area", "state")):
        return "Austin"
    if "senior" in q or "level" in q or "experience" in q:
        return "Mid-level"
    return "No preference"


RUNS = [
    ("01-clear-data-analyst-bangalore", HiringRequest(role="Data Analyst", location="Bangalore")),
    ("02-ambiguous-engineer-texas", HiringRequest(role="Engineer", location="Texas")),
]


def main():
    graph = build_graph(store=open_store(str(ROOT / "data" / "samples-memory.sqlite")))
    for name, req in RUNS:
        cfg = new_thread_config()
        transcript = []
        print(f"\n=== {name}: {req.role}, {req.location}")
        pending = start(graph, cfg, req, user_id=f"sample-{name}")
        while pending:
            answers = [answer(q) for q in pending["questions"]]
            for q, a in zip(pending["questions"], answers):
                print(f"  Q: {q}\n  A: {a}")
            transcript += [{"question": q, "answer": a} for q, a in zip(pending["questions"], answers)]
            pending = resume(graph, cfg, answers)
        out = save_outputs(graph, cfg, ROOT / "outputs", transcript)
        dest = ROOT / "samples" / name
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(out, dest)
        print(f"  -> {dest}")


if __name__ == "__main__":
    main()
