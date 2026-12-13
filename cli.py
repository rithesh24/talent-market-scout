"""Command-line runner.

    python cli.py "Data Analyst" "Bangalore"
    python cli.py "Engineer" "Texas" --review-plan
    python cli.py "Engineer" "Texas" --answers '["Software engineer", "Austin"]'   # non-interactive
"""
from __future__ import annotations

import argparse
import json
import logging
import sys

from dotenv import load_dotenv

load_dotenv()

from scout.runner import STEP_LABELS, missing_keys, build_graph, new_thread_config, open_store, resume, save_outputs, start  # noqa: E402
from scout.schemas import HiringRequest  # noqa: E402


def ask_clarify(payload: dict, scripted: list | None) -> list[str]:
    print(f"\n🤔 I need a bit more detail ({payload.get('reason', '')})")
    answers = []
    opts_all = payload.get("options") or []
    for i, q in enumerate(payload["questions"]):
        opts = opts_all[i] if i < len(opts_all) else []
        print(f"  ? {q}")
        for n, o in enumerate(opts, 1):
            print(f"      {n}. {o}")
        if scripted:
            a = scripted.pop(0)
            print(f"  > {a}")
        else:
            hint = " (number(s) like 1 or 1,3, or type your own)" if opts else ""
            a = input(f"  >{hint} ").strip()
        # "1,3" -> the chosen suggestions; anything else is used as typed
        if opts and a and all(x.strip().isdigit() and 1 <= int(x) <= len(opts) for x in a.split(",")):
            a = ", ".join(opts[int(x) - 1] for x in a.split(","))
        answers.append(a)
    return answers


def ask_plan(payload: dict, scripted_plan: str | None):
    print("\n📋 Proposed search plan:\n" + json.dumps(payload["plan"], indent=2))
    if scripted_plan is not None:
        raw = scripted_plan
    else:
        raw = input("Press Enter to approve, or paste JSON with fields to change "
                    '(e.g. {"location": "Austin"}): ').strip()
    if not raw:
        return "approve"
    try:
        return {"action": "edit", "plan": json.loads(raw)}
    except json.JSONDecodeError:
        print("Not valid JSON; approving the plan as is.")
        return "approve"




def show_step(node: str) -> None:
    label = STEP_LABELS.get(node)
    if label:
        print(f"  … {label}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Talent Market Scout Agent")
    ap.add_argument("role")
    ap.add_argument("location")
    ap.add_argument("--seniority")
    ap.add_argument("--work-mode", choices=["remote", "hybrid", "onsite", "any"])
    ap.add_argument("--currency", help="ISO code, e.g. INR, USD (remembered for next time)")
    ap.add_argument("--notes")
    ap.add_argument("--user", default="default", help="user id for remembered preferences")
    ap.add_argument("--review-plan", action="store_true", help="pause to approve/edit the search plan")
    ap.add_argument("--answers", help="JSON list of answers to clarifying questions (non-interactive)")
    ap.add_argument("--plan-edit", help="JSON plan edit for --review-plan (non-interactive; '' approves)")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(message)s")

    missing = missing_keys()
    if missing:
        print("❌ Missing in .env (or empty): " + ", ".join(missing))
        print("   Create it with:  copy .env.example .env   then add your keys. "
              "Run this from the folder that contains cli.py.")
        return 2

    req = HiringRequest(role=args.role, location=args.location, seniority=args.seniority,
                        work_mode=args.work_mode, currency=args.currency.upper() if args.currency else None,
                        notes=args.notes)
    scripted = json.loads(args.answers) if args.answers else None
    graph = build_graph(store=open_store())
    config = new_thread_config()
    transcript: list[dict] = []

    print(f"🔎 Scouting the market for '{req.role}' in '{req.location}' ...")
    print("   (Free-tier rate limits space out the AI calls, so a run takes 1-4 minutes. "
          "Please don't press Ctrl+C while it works.)")
    pending = start(graph, config, req, user_id=args.user, review_plan=args.review_plan, on_step=show_step)
    while pending:
        if pending["type"] == "clarify":
            answers = ask_clarify(pending, scripted)
            transcript += [{"question": q, "answer": a} for q, a in zip(pending["questions"], answers)]
            pending = resume(graph, config, answers, on_step=show_step)
        elif pending["type"] == "plan_review":
            decision = ask_plan(pending, args.plan_edit)
            transcript.append({"plan_review": pending["plan"], "decision": decision})
            pending = resume(graph, config, decision, on_step=show_step)
        else:
            print(f"Unknown pause: {pending}")
            return 1

    out = save_outputs(graph, config, args.out, transcript)
    print("\n" + graph.get_state(config).values["brief_markdown"])
    print(f"\n✅ Saved brief.json, brief.md, postings.json, questions.json to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
