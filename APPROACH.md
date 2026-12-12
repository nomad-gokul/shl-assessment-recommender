# Approach

A stateless FastAPI service that takes a hiring manager from a vague request to a shortlist of SHL Individual Test Solutions. Core rule: **the LLM decides what to do and which ids to pick; code guarantees everything that must hold** (schema, catalog-only items, user edits, time limits).

## Design

Each `POST /chat` runs (`app/agent.py`):

1. **Rebuild state.** Nothing is stored server-side. Every reply ends with a numbered shortlist including catalog URLs, so the previous shortlist is recovered from the latest assistant message that contains catalog URLs.
2. **Injection guard.** A regex refuses common injection phrasing before any model sees it.
3. **Planner LLM call.** Returns one action (`clarify | recommend | compare | refuse | end`) plus cumulative constraints: role, seniority, skills, test types wanted/removed, items to add/remove, search keywords, compare targets.
4. **Policy in code.** `clarify` becomes `recommend` from the 3rd user turn (the cap is 8 messages and the evaluator's user stops at the first shortlist); `end` with no shortlist becomes `recommend`.
5. **Act.** `refuse` / `clarify` → `[]` with fixed refusal text or the planner's single bundled question. `compare` → named products resolved to catalog rows; the LLM answers from those rows only; previous shortlist returned unchanged. `recommend` → candidate retrieval, then a **ranker LLM call** that returns ordered ids chosen only from the rows it was shown. `end` → previous shortlist with `end_of_conversation: true`.
6. **Validate.** Ids outside the candidate set are dropped; duplicates removed; explicit adds/removes enforced in code; OPQ32r added as default personality measure (≤ position 5) unless the user removed personality/OPQ; cap 10; non-catalog URLs stripped from the reply. Names, URLs and test types are always copied from the catalog, so recommendations cannot be hallucinated.

**Reliability.** Malformed bodies get 422; everything else returns the contract schema via one `build_response` function and a catch-all. Each LLM call has a deterministic fallback (heuristic planner, BM25 order, templated comparison). A 25 s budget bounds timeouts and retries; the lazy LLM client keeps `/health` independent of the gateway.

## Retrieval

`app/catalog.py` loads the 377-item JSON at startup, gives each item an integer id, and derives test-type letters from `keys`. A **BM25** index (`rank_bm25`) covers name (×3), description, keys and job levels; the tokenizer keeps `C++`, `C#`, `.NET`. The query is planner keywords (×2) + skills + role + seniority + all user text; requested test types get a score boost, removed ones are excluded. The candidate set (30–50 rows) is: previous shortlist + explicitly added items + BM25 top 30 + top 5 per requested test type + anchors (OPQ32r, Verify Interactive G+). Product names in compare/add/remove requests resolve through an alias table (OPQ, GSA, G+, MQ, DSI, AWS…) and rapidfuzz.

**Why BM25, not embeddings:** a small, keyword-dense catalog where the decisive tokens are exact technology and product names. BM25 matches them by construction, needs no index or startup embedding calls, and the planner's keyword expansion bridges vocabulary gaps.

## Prompt design

Both prompts (`app/prompts.py`) fence conversation text as untrusted data and demand a fixed JSON object (JSON mode, temperature 0, `claude-haiku-5.5` through the provided LiteLLM endpoint). The **planner** prompt defines each action with examples, including what to refuse (off-topic, general hiring advice, legal/regulatory questions, injection) and when *not* to clarify (a role plus one detail or a pasted JD is enough; never re-ask; respect "no preference"). The **ranker** prompt encodes how SHL consultants build a battery, distilled from the traces: a knowledge test per requested skill at the matching level, Verify Interactive for cognition, OPQ32r as default personality, specialised instruments where context demands (DSI for safety, OPQ reports for leadership/sales, SVAR + call simulation for contact centres), and an honest "no such test" when one is missing.

## Evaluation

- `eval/run_traces.py`: an LLM-simulated user seeded with each trace's facts (its user turns) converses with the agent (≤ 8 messages), answering questions from facts, saying "no preference" otherwise, requesting edits it holds, and stopping when satisfied. Reports Recall@5 of the final shortlist, per trace and mean. `--replay` sends trace turns verbatim for deterministic regression checks.
- `eval/probes.py`: 13 behaviour probes (vague turn 1, off-topic / salary / legal / injection refusals, injected URL never echoed, JD recommends on turn 1, add/drop refinements, grounded OPQ-vs-GSA comparison, end flag, "no preference" respected) plus schema and catalog-only URL checks on every response.
- `tests/test_agent.py`: 42 offline unit tests (mocked LLM): validator, statelessness, guardrails, fallbacks, API contract.

| Run | Change | Mean Recall@5 (10 traces) | Probes |
|---|---|---|---|
| 0 | No LLM (fallback path only) | 0.416 | 12/15 |
| 1 | Full pipeline | 0.340 (6 traces crashed in the simulator) | 15/15 |
| 2 | `max_tokens` raised: the model spends ~150 hidden reasoning tokens, small caps produced empty content | 0.698 | 15/15 |
| 3 | OPQ32r default rule; prefer Verify Interactive; no internal wording in replies | 0.783 | 15/15 |
| 4 | Explicitly requested items / newly requested test types promoted into the top 5 | **0.817** | 15/15 |

Run 4: max latency 8.3 s, zero LLM fallbacks, all responses schema-valid.

## What didn't work

- **Small token caps.** Run 1's crashes and silent fallbacks came from `max_tokens` 300–900: the gateway model reasons before answering and returned empty content. Fixed by larger caps plus treating empty content as a retryable failure.
- **Leaving OPQ32r to the prompt.** The ranker kept omitting it (in 8/10 expected shortlists, called "default" by the trace agents); a code rule that yields to user removal fixed it.
- **Appending refinements.** An added test landed at position 8, outside the scored top 5; the validator now promotes requested items.

**Stack:** FastAPI + Pydantic, OpenAI SDK against `OPENAI_BASE_URL`, `rank_bm25`, `rapidfuzz`; no vector store or local models; `python:3.12-slim` image starting in about a second.

## AI tools used

Claude Code (agentic coding assistant) was used to read the starter repo, implement the service, write unit tests and evaluation scripts, and run the measurement loop. I directed the design, reviewed the code, and can explain every decision above.
