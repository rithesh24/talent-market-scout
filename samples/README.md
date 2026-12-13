# Sample runs

Generated with `python scripts/run_samples.py` against the live Adzuna API.

| Folder | Request | What it shows |
|---|---|---|
| `01-clear-data-analyst-bangalore/` | Data Analyst, Bangalore | Clear request, no pause, straight through |
| `02-ambiguous-engineer-texas/` | Engineer, Texas | Clarifying pause; answers recorded in `questions.json` and in the brief's run notes |

Each folder has `brief.json` (structured output), `brief.md` (readable brief),
`questions.json` (questions the agent asked + answers) and `postings.json`
(every posting behind the numbers, with the per-posting LLM extraction).
