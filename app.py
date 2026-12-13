"""Minimal web UI (Streamlit). Run:  streamlit run app.py

Handles both pauses: clarifying questions and (optionally) search-plan approval.
Each browser session gets its own LangGraph thread_id, so a paused run resumes on the same thread.
"""
from __future__ import annotations

import json
import os

import streamlit as st
from dotenv import load_dotenv

load_dotenv()
# On Streamlit Community Cloud keys live in st.secrets; copy them into the environment.
try:
    for k, v in st.secrets.items():
        if isinstance(v, str):
            os.environ.setdefault(k, v)
except Exception:  # noqa: BLE001 - no secrets file locally
    pass

from scout.runner import (STEP_LABELS, build_graph, missing_keys, new_thread_config,  # noqa: E402
                          open_store, resume, start)
from scout.schemas import HiringRequest  # noqa: E402
from scout.nodes import posting_verdict  # noqa: E402

st.set_page_config(page_title="Talent Market Scout", page_icon="🔎", layout="wide")


@st.cache_resource
def get_graph():
    # One compiled graph + checkpointer + store for the whole server process.
    return build_graph(store=open_store())


graph = get_graph()
ss = st.session_state
ss.setdefault("config", None)
ss.setdefault("pending", None)
ss.setdefault("transcript", [])
ss.setdefault("error", None)


def _run(fn, *args):
    """Run the graph until it finishes or pauses, showing each step live (free tiers make runs slow)."""
    try:
        with st.status("Agent working… free-tier rate limits make a run take 1–4 minutes",
                       expanded=True) as status:
            def on_step(node: str) -> None:
                label = STEP_LABELS.get(node)
                if label:
                    status.write(f"… {label}")
            ss.pending = fn(*args, on_step=on_step)
            status.update(label="Paused for your input" if ss.pending else "Done",
                          state="complete", expanded=False)
        ss.error = None
    except Exception as e:  # noqa: BLE001 - show, don't crash the UI
        ss.error = f"{e.__class__.__name__}: {e}"


st.title("🔎 Talent Market Scout")
st.caption("Turns a hiring request into an evidence-backed market brief from live job postings.")

_missing = missing_keys()  # names only, never values
if _missing:
    st.error("Missing in `.env` (or empty): " + ", ".join(f"`{m}`" for m in _missing)
             + ". Add them and restart the app.")
    st.stop()

with st.sidebar:
    st.header("Hiring request")
    with st.form("request"):
        role = st.text_input("Role *", placeholder="e.g. Data Analyst")
        location = st.text_input("Location *", placeholder="e.g. Bangalore")
        seniority = st.selectbox("Seniority", ["", "intern", "junior", "mid", "senior", "lead"])
        work_mode = st.selectbox("Work mode", ["", "any", "remote", "hybrid", "onsite"])
        currency = st.text_input("Currency (optional, remembered)", placeholder="INR / USD / GBP")
        user_id = st.text_input("User id (for remembered preferences)", value="default")
        review = st.checkbox("Let me approve the search plan before fetching")
        go = st.form_submit_button("Scout the market", type="primary")
    if go:
        if not role.strip() and not location.strip():
            st.error("Enter at least a role or a location.")
        else:
            ss.config = new_thread_config()
            ss.transcript = []
            req = HiringRequest(role=role.strip(), location=location.strip(), seniority=seniority or None,
                                work_mode=work_mode or None, currency=currency.strip().upper() or None)
            _run(start, graph, ss.config, req, user_id.strip() or "default", review)

if ss.error:
    st.error(f"The run failed: {ss.error}")

pending = ss.pending
if ss.config is None:
    st.info("Enter a role and a location in the sidebar. Try a vague one like **Engineer, Texas** "
            "to see the agent ask clarifying questions.")
elif pending and pending["type"] == "clarify":
    st.subheader("🤔 A couple of questions before I search")
    st.caption(pending.get("reason", ""))
    with st.form("clarify"):
        answers = []
        opts_all = pending.get("options") or []
        for i, q in enumerate(pending["questions"]):
            opts = opts_all[i] if i < len(opts_all) else []
            if opts:
                # suggested answers, first one pre-selected; pick several or add your own
                picked = st.multiselect(q, opts, default=opts[:1], key=f"m{i}-{q}")
                extra = st.text_input("Or add your own (optional)", key=f"a{i}-{q}",
                                      placeholder="e.g. a title or city not listed above")
                answers.append(", ".join(picked + ([extra.strip()] if extra.strip() else [])))
            else:
                answers.append(st.text_input(q, key=f"a{i}-{q}"))
        if st.form_submit_button("Continue", type="primary"):
            ss.transcript += [{"question": q, "answer": a} for q, a in zip(pending["questions"], answers)]
            _run(resume, graph, ss.config, answers)
            st.rerun()
elif pending and pending["type"] == "plan_review":
    st.subheader("📋 Review the search plan")
    plan = pending["plan"]
    with st.form("plan"):
        titles = st.text_area("Title variants (one per line)", "\n".join(plan["title_variants"]))
        c1, c2, c3, c4 = st.columns(4)
        loc = c1.text_input("Location ('' = whole country)", plan["location"])
        country = c2.text_input("Country code", plan["country_code"])
        days = c3.number_input("Max days old", 1, 180, int(plan["max_days_old"]))
        target = c4.number_input("Target postings", 10, 1000, int(plan["target_postings"]))
        st.caption(plan.get("rationale", ""))
        if st.form_submit_button("Approve and fetch", type="primary"):
            edit = {"title_variants": [t.strip() for t in titles.splitlines() if t.strip()][:5],
                    "location": loc.strip(), "country_code": country.strip().lower(),
                    "max_days_old": int(days), "target_postings": int(target)}
            changed = {k: v for k, v in edit.items() if v != plan.get(k)}
            decision = {"action": "edit", "plan": changed} if changed else "approve"
            ss.transcript.append({"plan_review": plan, "decision": decision})
            _run(resume, graph, ss.config, decision)
            st.rerun()
else:
    values = graph.get_state(ss.config).values
    brief = values.get("brief")
    if brief:
        rating = brief.hiring_outlook.rating
        colour = {"Favourable": "green", "Competitive": "orange", "Hard to fill": "red"}[rating]
        st.markdown(f"### Outlook: :{colour}[{rating}]")
        c1, c2 = st.columns(2)
        c1.download_button("Download brief.json", brief.model_dump_json(indent=2), "brief.json", "application/json")
        c2.download_button("Download brief.md", values["brief_markdown"], "brief.md", "text/markdown")
        st.markdown(values["brief_markdown"])
        with st.expander(f"All {len(values.get('postings') or [])} postings fetched, and how each was used"):
            st.dataframe([{"used": posting_verdict(values, p["id"]),
                           **{k: p.get(k) for k in ("title", "company", "location", "created", "salary_min",
                                                    "salary_max", "salary_is_predicted", "url")}}
                          for p in values.get("postings") or []])
        with st.expander("Questions asked / plan decisions"):
            st.code(json.dumps(ss.transcript, indent=2), language="json")
