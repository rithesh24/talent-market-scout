# Talent Market Scout: write-up
· Stack: LangGraph + LangChain,
Gemini Flash-Lite, JSearch (RapidAPI), Streamlit · Free tiers only

## Architecture

One LangGraph `StateGraph` (12 nodes) over a typed `ScoutState`. The core split is **who is
trusted with what**:

* **The LLM judges, labels and writes** (all via Pydantic structured output): is the request
  clear, which titles to search, which tool calls to make, each posting's relevance, skills and
  seniority, and the brief's narrative.
* **Python counts and decides.** Dedupe, pay annualisation, median/IQR, skill counts, recency,
  employer share, the seniority filter and every caveat are deterministic. Each insight must cite an
  `evidence_key`; code attaches the posting count and confidence and **rejects any number not in the
  computed facts**. Live, this caught the model claiming SQL had a "341% share".

Both decisions are conditional edges: `assess_request → clarify | plan_search`, and "enough
postings?" checked twice: cheaply after fetching (`collect`, title matches) and properly after
analysis (`merge_analysis`, postings the model judged relevant at the requested level), with at most
2 broadenings. Fetching is a tool-calling loop: `search_jobs` is a `@tool` bound to the model, whose
output is split into content (a short summary for the model) and artifact (the postings, kept in
state). Analysis fans out with `Send` in batches of 15, merged by an `operator.add` reducer. Quotas
are explicit: disk cache, per-run budget with requests reserved for broadening, monthly guard synced
to RapidAPI's own counter. Long-term memory is a LangGraph `Store` (SQLite) holding per-user country
and currency preferences. Postings are treated as hostile input: fenced as untrusted data, one
read-only schema-validated tool, PII and secrets scrubbed, and an 8-attack red-team suite (live
Gemini resisted all 8; the final numbers were never changed).

## Human-in-the-loop

**Pause 1, `clarify`:** `interrupt({"questions": …})` with suggested answers; the client resumes with
`Command(resume=answers)` on the same `thread_id` (MemorySaver checkpointer). The graph loops back to
`assess_request`, so a vague answer gets one more question; after 2 rounds it proceeds with its best
guess and records the assumption, instead of nagging. A deterministic guard asks whenever role or
location is missing, whatever the model says.

**Pause 2, `review_plan` (optional):** the user approves or edits the search plan before any API
request is spent; edits are re-validated with Pydantic.

Interrupt nodes contain no LLM calls, because LangGraph re-runs a node from the start on resume; a
test checks that resuming never repeats a paid call. The Streamlit UI and the CLI both handle both
pauses; the UI is deployed on Streamlit Community Cloud.

## Failure modes (seen in live runs, and what I did)

* **Model judgement varied run to run.** The same "Junior Civil Engineer, Pune" request gave 24
  relevant postings once and 54 the next, depending on how the model phrased the role. Fix: the model
  only labels each posting's level; code keeps the requested level ±1.
* **The API changed under me.** JSearch retired `/search` (HTTP 404). The agent produced an honest
  empty brief but first retried 11 times; a 404, bad key or exhausted quota is now fatal: one
  request, no broadening, a clear message.
* **The first attempt spent the whole budget**, so broadenings could not fetch. Fix: requests are
  reserved for each possible broadening.
* **A broadening silently changed the scope.** "Nagpur" became all of India while the heading still
  said Nagpur. Fix: the heading and summary now state the widened area and how many postings are
  actually local.
* **Pay is often not disclosed** (about 5–10% for tech roles, 25–70% for Indian entry-level and
  trade roles). With too few, the brief uses an external estimate, labelled "NOT from these
  postings" and never shown to the LLM.
* **Remaining limits:** demand only, no supply data, so "Hard to fill" is a demand-side judgement;
  skills come from the first 2,500 characters of each posting; pay-period inference and the lexical
  title filter are heuristics; reposted jobs can survive dedupe; free-tier quotas cap a run at 150
  analysed postings.

## What's next

1. An evaluation set of hand-labelled postings to measure extraction precision and recall, and tune
   prompts against it instead of by eye.
2. Supply and trend signals (posting counts over months, candidate data) to make the outlook a real
   supply/demand judgement.
3. Persistent production storage: `PostgresStore` and a Postgres checkpointer, so memory and paused
   runs survive restarts (the graph code does not change), plus authentication per user.
4. Richer dedupe (near-duplicate text) and fetching full descriptions for better skill coverage.
5. Multi-location comparison in one brief, and remembering more preferences (seniority, naming).
