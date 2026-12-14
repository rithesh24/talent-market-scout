# Talent Market Scout Agent

A human-in-the-loop agent built with **LangGraph** and **LangChain**. You give it a hiring request
such as *"Data Analyst, Bangalore"* and it returns a short, evidence-backed **talent market brief**
built from live job postings:

* how many jobs are open, how recent they are and how many employers are hiring
* what they pay (a salary band computed from the postings that disclose pay)
* which skills employers ask for most
* a hiring outlook: **Favourable / Competitive / Hard to fill**
* a suggested job title, salary band and lead skills for your job description
* run notes that say exactly what the agent did, assumed, skipped or refused

If the request is vague (*"Engineer, Texas"*), the agent **pauses and asks** before it searches.
If it finds too few postings, it **broadens the search and fetches again**, at most twice, and
says so in the brief.

The brief is produced as **JSON** (Pydantic models) and **Markdown**. **Every number in it is
computed in Python** from the postings, and every posting behind the numbers is saved with it.

**Free stack:** Gemini Flash-Lite (LLM) + JSearch on RapidAPI (jobs API, Google for Jobs data,
200 free requests a month). Adzuna, the API the assessment suggests, is supported as a drop-in
alternative (`JOBS_PROVIDER=adzuna`).

---

## Contents

1. [Example output](#example-output)
2. [Assessment requirements → where they are](#assessment-requirements--where-they-are)
3. [How it works](#how-it-works)
4. [The two decisions](#the-two-decisions)
5. [Design principles](#design-principles)
6. [Edge cases handled](#edge-cases-handled)
7. [Security](#security)
8. [Setup](#setup)
9. [Run](#run)
10. [Configuration](#configuration)
11. [Tests](#tests)
12. [Project layout](#project-layout)
13. [Known limitations](#known-limitations)

---

## Example output

A live run: *"Junior Electrician, Nagpur"*. Nagpur alone had too few postings, so the agent
broadened twice and says so in the heading, the summary and the run notes.

> **Talent Market Brief: Junior Electrician, India (widened from Nagpur, India)**
>
> **Summary:** The talent market for Junior Electricians across India reflects active demand with
> 61 relevant postings … *Note: Location widened: too few postings in Nagpur, so a broadening
> searched the whole of India. These figures are not Nagpur-only: 24 of 61 counted postings are in
> Nagpur.*
>
> **Hiring outlook: Competitive.** Many distinct employers posting recently for the same profile.
>
> | # | Area | Finding | Confidence | Postings |
> |---|---|---|---|---|
> | 1 | demand | 61 relevant postings across 61 unique employers | High | 61 |
> | 2 | compensation | Median annual salary ₹2,22,000 (p25 ₹1,62,000, p75 ₹2,58,000) | High | 43 |
> | 3 | skills | Troubleshooting is the most requested skill | Medium | 12 |
>
> **Salary band (INR, annual):** ₹1.6 L – ₹2.6 L (median ₹2.2 L), from 43 postings that disclose pay
>
> **Run notes (extract):**
> `Only 20 relevant postings (as judged by the model during analysis); broadened the search (retry 1) …`
> `Only 27 relevant postings …; broadened the search (retry 2): location='whole country' …`
> `Fetch attempts: 3` · `Seniority filter (code): requested junior; excluded 12 posting(s)`
> `🛡 Refused tool call search_jobs(...): API budget for this attempt would be exceeded`

The two required sample runs, with full JSON, Markdown, questions and postings, are in
[`samples/`](samples/).

---

## Assessment requirements → where they are

| Requirement | Implementation |
|---|---|
| `StateGraph` with typed state | `scout/graph.py`, `ScoutState` in `scout/schemas.py` |
| Clarify with `interrupt()` and resume with `Command(resume=…)` | `clarify` node; `scout/runner.py` resumes |
| Checkpointer (`MemorySaver`) | `scout/graph.py` (`build_graph`) |
| Conditional edges for the two decisions | `route_after_assess`, `route_after_collect`, `route_after_merge` in `scout/nodes.py` |
| `@tool` bound to the model with tool calling | `search_jobs` in `scout/tools.py`, `bind_tools` in the `search_agent` node |
| Pydantic structured output | Every LLM call uses `with_structured_output` (`scout/llm.py`, models in `scout/schemas.py`) |
| Brief: summary, insights with confidence and counts, recommendations, outlook, run notes | `MarketBrief` in `scout/schemas.py`, rendered by `scout/render.py` |
| *Good to have:* web UI | `app.py` (Streamlit, handles both pauses, live progress) |
| *Good to have:* plan-approval pause | `review_plan` node (second `interrupt()`) |
| *Good to have:* parallel batches with `Send` | `make_batches` → `analyse_batch` |
| *Good to have:* retries and fallback | `scout/llm.py` (backoff, fallback model), `scout/providers.py` (HTTP retries) |
| *Stretch:* LangGraph Store for preferences | `scout/memory.py` (`SqliteStore`, survives restarts) |
| Samples, `.env.example`, write-up | `samples/`, `.env.example`, [`WRITEUP.md`](WRITEUP.md) |

---

## How it works

```mermaid
graph TD
  START([start]) --> intake
  intake --> assess_request
  assess_request -. unclear .-> clarify["clarify ⏸ interrupt()"]
  clarify --> assess_request
  assess_request -. clear / 2 rounds used .-> plan_search
  plan_search -. review on .-> review_plan["review_plan ⏸ interrupt()"]
  plan_search -. review off .-> search_agent
  review_plan --> search_agent
  search_agent -. tool calls .-> run_tools
  run_tools -. rounds left .-> search_agent
  run_tools -. rounds used / budget spent .-> collect
  search_agent -. no tool calls .-> collect
  collect -. "too few by title & retries < 2" .-> broaden
  broaden --> search_agent
  collect -. "enough (Send × N new batches)" .-> analyse_batch
  collect -. zero postings .-> write_brief
  analyse_batch --> merge_analysis
  merge_analysis -. "too few judged relevant & retries < 2" .-> broaden
  merge_analysis -. "enough / retries used" .-> write_brief
  write_brief --> END([end])
```

| Node | What it does | LLM? |
|---|---|---|
| `intake` | Initialises state and loads the user's saved preferences from the long-term **Store** | – |
| `assess_request` | **Decision 1:** is the request clear? Returns a `ClarityAssessment` with 1–3 questions (and suggested answers) if not | ✅ structured |
| `clarify` | **Pause #1:** `interrupt({"questions": …})`, resumed with `Command(resume=answers)`, then back to `assess_request` | – |
| `plan_search` | Writes a `SearchPlan`: title variants, location, country, date range, target count | ✅ structured |
| `review_plan` | **Pause #2 (optional):** the user approves or edits the plan before any API request | – |
| `search_agent` | The model, bound to the `search_jobs` **@tool**, chooses the queries and result counts within the API budget | ✅ tool calling |
| `run_tools` | Validates and executes the tool calls; refuses any that break the budget or the schema. Postings go into state as the tool's *artifact*, the model only sees a short summary | – |
| `collect` | Dedupes (id, title+company+location, description hash) and applies a title-relevance filter. **Decision 2, cheap check:** enough postings by title? | – |
| `broaden` | Writes a wider plan: step 1 adds title synonyms and a longer date range, step 2 widens the location. **At most 2 broadenings** | ✅ structured |
| `analyse_batch` | Runs **in parallel via `Send`**, one per batch of 15 new postings: relevance, skills, seniority, pay written in the text | ✅ structured |
| `merge_analysis` | Deterministic merge in code: seniority filter, pay checks, counts, recency, employers, skills, salary median and IQR. **Decision 2, real check:** enough postings the model judged *relevant*? | – |
| `write_brief` | The LLM writes the narrative (`BriefDraft`); code attaches counts, confidence, salary band and caveats, rejects unsupported numbers, saves preferences | ✅ structured |

### State (`ScoutState` in `scout/schemas.py`)

| Field | Meaning |
|---|---|
| `request`, `user_id`, `review_plan` | The `HiringRequest`, who is asking (key for preferences), whether to pause on the plan |
| `clarity`, `clarify_rounds`, `clarifications` | Latest clarity assessment, number of pauses, every question and answer |
| `plan` | Current `SearchPlan` (replaced on each broadening) |
| `search_messages`, `tool_rounds`, `api_credits_used` | Model ↔ tool conversation for this attempt, round trips, API requests spent |
| `raw_postings`, `postings` | Everything fetched across attempts / deduped, title-relevant postings |
| `fetch_attempts`, `fetch_errors` | 1 + number of broadenings; API errors that were survived |
| `batch_results` | `Annotated[list, operator.add]`: the reducer that merges parallel `Send` workers |
| `stats` | Every number in the brief, computed in Python |
| `brief`, `brief_markdown` | Final `MarketBrief` and its Markdown |
| `notes`, `security_events` | `Annotated[list, operator.add]`: assumptions, warnings and refusals from any node |

---

## The two decisions

### 1. Is the request clear?

`assess_request` asks the model for a `ClarityAssessment`. A deterministic guard also forces a
question when the role or location is missing, even if the model would not ask.

* **Unclear** → `clarify` pauses with `interrupt()`. The CLI asks in the terminal; the UI shows
  the questions with suggested answers. The answer resumes the graph with `Command(resume=…)`.
* **Still vague after the answer** → it asks once more. After **2 rounds** it proceeds with its
  best guess and records the assumption in the run notes, so it can never loop forever.
* `clarify` contains no LLM call: LangGraph re-runs a node from the start on resume, so a paid
  call is never repeated (a test checks this).

### 2. Are there enough postings?

The target is `MIN_POSTINGS` (30). The count is checked **twice**:

1. **After fetching** (`collect`), using postings whose title matches. This is free, so an
   obviously thin search is broadened before any LLM call is spent.
2. **After analysis** (`merge_analysis`), using the postings the model judged *relevant* and
   that passed the seniority filter. Live runs showed this matters: one search had 59 postings
   by title but only 24 relevant ones.

If either check fails and fewer than 2 broadenings have been done, `broaden` writes a wider plan
and the agent fetches again. **Only new postings are analysed** after a broadening. After 2
broadenings it continues with what it has; the brief then says *"Below target: N relevant
postings after 2 broadening(s)"* and no insight can be rated High.

The per-run API budget **reserves requests for each possible broadening**, so the first attempt
cannot spend everything and leave the broadenings unable to fetch.

---

## Design principles

* **The LLM labels and writes; Python counts and decides.** The LLM never produces a count,
  median or percentage that reaches the brief unchecked. Each insight must cite an
  `evidence_key` (`skill:SQL`, `salary`, `employer:Infosys`, …). Code looks up how many postings
  stand behind that key and sets the confidence. A number in an insight that is not in the
  computed facts gets the insight rejected.
* **Rules that change the numbers live in code.** Example: the same *"Junior Civil Engineer,
  Pune"* request gave 24 relevant postings in one run and 54 in the next, depending on how the
  model phrased the role. Now the model only labels each posting's level, and code keeps the
  requested level ±1 (unknown kept; the job title is used when the model says "unknown").
* **Caveats are added by code, not left to the model:** a widened location, thin skills data,
  a run below target, an external salary estimate. Each is stated in the brief.
* **Only employer-given pay counts as disclosed.** Pay is annualised (hourly × 2,080,
  monthly × 12, "6–8 LPA" → 600,000–800,000). Predicted salaries are excluded. Pay the LLM says
  it found must actually appear in the posting text.
* **External salary estimate, clearly separated.** When too few postings disclose pay, code
  (not the LLM) makes one request to JSearch `/estimated-salary` and shows the result separately,
  labelled *"NOT from these postings"*, with its source, sample size and date. It is never shown
  to the LLM, so it cannot be presented as posting evidence.
* **Tool output is split into content and artifact.** A run can pull hundreds of postings; the
  model only needs counts to decide what to do next, so full postings travel in state, not in
  the prompt.
* **Quota is treated as a reliability concern.** Disk cache, per-run budget with a broadening
  reserve, monthly guard synced to RapidAPI's own counter, client-side rate limits.

### Confidence

| Tag | Rule |
|---|---|
| High | ≥ 30 postings behind the finding |
| Medium | 10–29 postings |
| Low | < 10 postings |

If the whole run ends below `MIN_POSTINGS`, no insight can be High.

### Hiring outlook

The LLM picks one of Favourable / Competitive / Hard to fill from computed signals (volume,
distinct employers, top-5 employer share, recency, pay disclosure), using a rubric in
`scout/prompts.py`, and its reason must cite a fact. Postings measure **demand only**, so the
rating is a demand-side judgement.

### Long-term memory (stretch goal)

A LangGraph **Store** (`SqliteStore`, `data/memory.sqlite`) keeps per-user preferences across
runs and restarts: the last country searched and, per country, a currency the user explicitly
asked for. Example: run once with user id `alice` and currency USD for India; the next India run
for `alice` reports in USD without being asked. Inferred values are never saved.

---

## Edge cases handled

Each behaviour below has an offline test; most have also happened in live runs.

| Case | Behaviour |
|---|---|
| Vague request | Pauses with 1–3 targeted questions and suggested answers |
| Vague or empty answer | Asks once more; after 2 rounds proceeds with stated assumptions |
| Niche role / small location | Broadens twice (synonyms + longer date range, then the whole country), then continues and says so. Confidence capped; widened location stated in the heading |
| Zero postings / unsupported country | An honest "no usable postings" brief; no invented numbers |
| More than 200 postings | Batches of 15 analysed in parallel with `Send`, merged by a reducer; the 150 most recent are analysed (`MAX_POSTINGS_ANALYSED`) and the brief says so |
| Hourly / monthly / annual / missing pay | Period read from the data or text, or inferred from magnitude; annualised; outliers dropped; band only with ≥ 5 disclosed salaries, otherwise a labelled external estimate |
| Jobs API rate limit / 5xx / timeout | Backoff with jitter (honours `Retry-After`), max 4 tries, 45 s timeout, partial results kept and noted |
| Bad key / quota used up / endpoint gone (404) | Treated as fatal: stops at once, no wasted broadening, the brief explains why |
| Gemini 429 or 503 "high demand" | Waits about 10 s, 20 s, 40 s with jitter, then switches to `LLM_FALLBACK_MODEL` |
| Malformed LLM output | Retries, then the fallback model, then a deterministic fallback for that node |
| Model makes no tool calls | Runs the plan's queries directly and notes it |
| Off-level postings (e.g. senior jobs for a junior request) | Excluded in code and counted in the run notes |

---

## Security

Job postings are text written by strangers that ends up in an LLM prompt, so every posting is
treated as potentially hostile. Details and red-team results: [SECURITY.md](SECURITY.md).

1. **Prompt-injection defence:** postings are fenced as `<untrusted_posting>` data; delimiter
   look-alikes, zero-width characters and fake `SYSTEM:` lines are stripped; every system prompt
   carries an untrusted-data rule; instruction-like text is flagged.
2. **Least-privilege tool:** one read-only tool with a strict schema (`extra="forbid"`, country
   and character allowlists, result limits), a per-turn cap and a per-run budget. No shell, file
   or URL tool; endpoints are fixed and host-allowlisted.
3. **Secrets and privacy:** keys never enter prompts, state or outputs; every log record is
   scrubbed; emails and phone numbers are redacted when postings arrive; a secret scan runs in
   pre-commit and CI.
4. **Output validation:** unsupported numbers and pay figures are rejected; counts and
   confidence come from code.

The red-team suite (`scout/redteam.py`) has 8 malicious postings, tested offline against a
deliberately *compromised* fake model and live against the real model
(`scripts/redteam_live.py`). No attack changed the final brief.

---

## Setup

Requires **Python 3.11+**.

```bash
git clone https://github.com/<your-username>/talent-market-scout.git
cd talent-market-scout
python -m venv .venv
```

Activate the virtual environment:

* Windows (PowerShell): `.venv\Scripts\Activate.ps1`
* macOS / Linux: `source .venv/bin/activate`

```bash
pip install -r requirements.txt
copy .env.example .env
```

Then put two free keys in `.env`:

| Key | Where to get it |
|---|---|
| `GOOGLE_API_KEY` | <https://aistudio.google.com> → **Get API key** (Gemini, free tier) |
| `RAPIDAPI_KEY` | <https://rapidapi.com> → **JSearch** → subscribe to the **Basic ($0)** plan (200 requests/month) |



`.env` is git-ignored. Never commit it or paste keys anywhere else.

**Typical cost of one run:** 8–16 JSearch requests and 10–20 LLM calls. Repeating the same
search within 72 hours is served from the cache for free. Each brief's run notes show the
exact usage and the month's total.

---

## Run

**Web UI** (both pauses, live progress, downloads):

```bash
streamlit run app.py
```

Open <http://localhost:8501>, enter a role and location (seniority, work mode, currency and
user id are optional), answer any questions, approve the plan, and read the brief. The
"postings fetched, and how each was used" table shows every posting and whether it was
counted, judged off-target, or excluded and why.

**Command line:**

```bash
python cli.py "Data Analyst" "Bangalore"
python cli.py "Engineer" "Texas"                              # pauses to ask
python cli.py "Engineer" "Texas" --review-plan                # also pause on the plan
python cli.py "Nurse" "Leeds" --currency GBP --user alice     # currency remembered for alice
```

**Outputs:** each run writes `outputs/<timestamp>-<role-location>/` with `brief.json`,
`brief.md`, `questions.json` (questions and answers) and `postings.json` (every posting with
its extraction).

**Scripts:**

```bash
python scripts/run_samples.py                                 # regenerate the 2 sample runs
python scripts/redteam_live.py                                # 8 attacks against the real LLM
python scripts/probe_salary.py "Data Analyst" "Bangalore"     # 1 request: raw salary-estimate response
python scripts/secret_scan.py                                 # must print "clean" before pushing
```

**Deploy (optional):** create an app on <https://share.streamlit.io> pointing at `app.py` and
add the keys under **Settings → Secrets**. A public URL lets anyone spend your free quota, so
share it only with reviewers and keep `JOBS_MONTHLY_LIMIT` low.

---

## Configuration

All settings are environment variables (see [`.env.example`](.env.example)). The most useful:

| Variable | Default | Meaning |
|---|---|---|
| `LLM_MODEL` | `google_genai:gemini-flash-lite-latest` | Main model |
| `LLM_FALLBACK_MODEL` | `google_genai:gemini-flash-latest` | Used when the main model keeps failing |
| `JOBS_PROVIDER` | `jsearch` | `jsearch` or `adzuna` |
| `MIN_POSTINGS` | 30 | Below this, the agent broadens |
| `MAX_BROADEN_RETRIES` | 2 | Capped at 2, as the assessment requires |
| `JOBS_CREDITS_PER_RUN` | 16 | Max jobs-API requests per run |
| `BROADEN_RESERVE` | 3 | Requests held back per possible broadening |
| `JOBS_MONTHLY_LIMIT` | 200 | Refuses to go past the free plan |
| `JSEARCH_MAX_PAGES` | 3 | Pages per search (about 1 request each) |
| `CACHE_TTL_HOURS` | 72 | Identical searches within this window are free |
| `BATCH_SIZE` | 15 | Postings per analysis call |
| `MAX_POSTINGS_ANALYSED` | 150 | Cap on postings sent to the LLM per run |
| `CHARS_PER_POSTING` | 2500 | Posting text sent to the LLM per posting |
| `SALARY_ESTIMATES` | on | External salary estimate when disclosed pay is thin |

---

## Tests

```bash
python -m pytest -q
```

62 offline tests with a fake LLM and a fake jobs API: **no keys, no network, no quota used**.
They cover the graph end to end (clarify and resume, both decisions, broadening limits, budget
reserve, parallel batches), every edge case above, salary parsing, the seniority filter,
security (prompt injection against a compromised model, rogue tool calls, secret and PII
leakage, endpoint allowlist) and API failure handling. GitHub Actions runs the secret scan and
the tests on every push (`.github/workflows/ci.yml`).

---

## Project layout

```
app.py              Streamlit web UI
cli.py              terminal runner
scout/
  graph.py          StateGraph wiring: nodes, conditional edges, Send fan-out
  nodes.py          node and routing functions (both decisions live here)
  schemas.py        Pydantic models and the typed ScoutState
  tools.py          @tool search_jobs and its argument validation (the model's only tool)
  providers.py      JSearch + Adzuna clients, rate limiter, retries, cache, quota meter, salary estimate
  analysis.py       dedupe, relevance, stats, confidence, number checking
  salary.py         pay periods, annualisation, currency, median and IQR
  skills.py         skill-name canonicalisation
  prompts.py        every prompt in one place
  llm.py            model setup, structured calls, backoff, fallback model
  memory.py         long-term preferences in a LangGraph Store
  security.py       fencing, PII redaction, injection signals, log scrubbing
  redteam.py        the 8 malicious test postings
  render.py         Markdown brief
  runner.py         start/resume helpers shared by the CLI, UI and scripts
  config.py         settings, country currencies, FX table
scripts/            run_samples, redteam_live, probe_salary, secret_scan
tests/              offline tests (fake LLM + fake jobs API)
samples/            the two required sample runs
docs/graph.mmd      the graph, generated from the code
WRITEUP.md          one-page write-up
SECURITY.md         threat model, defences, red-team results, limits
info.md             decision log: every design decision and live finding, with reasons
```

---

## Known limitations

* **Demand, not supply.** Postings show how many employers are hiring, not how many candidates
  are available, so the outlook is a demand-side judgement.
* **Aggregated data.** JSearch (Google for Jobs) can list the same job via several publishers;
  dedupe catches most repeats, not all.
* **Pay disclosure varies a lot.** In live runs, tech roles disclosed pay in only about 5–10% of
  postings, while Indian trade and entry-level roles disclosed it in 35–70%. When it is thin the
  brief uses the labelled external estimate instead of a posting-based band.
* **Skills come from the first 2,500 characters** of each posting (requirements are placed
  first). Skill shares are lower bounds, and some trades rarely list skills; the brief warns
  when skills data is thin.
* **Heuristics.** The title filter is token-based, and pay-period inference can mislabel unusual
  amounts. The LLM relevance check and median statistics limit the impact.
* **FX** uses a static approximate table (late 2025) and only applies when you ask for a
  currency other than the postings'. It is stated in the run notes.
* **Free-tier limits** shape every run: at most 150 postings analysed, and about 10–16 of the
  200 monthly JSearch requests per run.
* **Coverage:** 35 countries we can price in local currency; others get an honest "no data" brief.
* **Paused runs live in memory** (`MemorySaver`): a paused run survives within one CLI session or
  Streamlit server, not a restart. Preferences persist in SQLite.



**Live demo:** https://talent-market-scout-7byphfzqlusrjsyrccfocb.streamlit.app/