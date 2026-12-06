# Sendable Advice Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Find relevant self-authored history before reply generation, ask for missing self facts at most twice, and clearly separate sendable advice from drafts with placeholders.

**Architecture:** Add bounded local retrieval from canonical messages into Advisor context. Keep the existing three-option generator and fact review. Post-process reviewed options into `ready`, `needs_input`, or `draft` responses, using only request-scoped clarification answers.

**Tech Stack:** Python 3.12, FastAPI, SQLite FTS5, pytest, React/TypeScript/Vite.

**Spec:** `docs/superpowers/specs/2026-11-29-sendable-advice-design.md`

## Global Constraints

- Preserve existing data, complete Skill, API route, privacy consent, and current user edits.
- Never treat a bounded retrieval miss as proof the full history lacks a fact.
- At most two clarification rounds for the same request; no persistent new self-profile.
- No direct copy/adopt of a draft with `【待填写】`.
- Use public fixture and offline fakes for tests; real provider checks only with existing authorization.

## Review Focus

- Short Chinese query “推荐” retrieves a neighboring self reply even if the self reply lacks that word; Task 1 test.
- Cross-person or `them` message cannot become a self fact; Task 1 test.
- One very long old message does not break the context budget; Task 1 test.
- Empty or repeated clarification answer cannot loop beyond two rounds; Task 2 test.
- Partial factual success and placeholder draft are visibly distinct in API and UI; Tasks 2–3 tests.

---

### Task 1: Bounded self-history retrieval

**Files:** Create `echotrace/advisor/self_history.py`; modify `echotrace/advisor/advise.py`; add `tests/test_advisor_self_history.py`.

**Interfaces:** `retrieve_self_history(db, contact_id: int, query: str, recent_ids: set, *, limit: int = 8, token_budget: int = 2000) -> list[dict]`. Each row has stable `id`, `sequence`, `ts`, `sender`, and `text`.

- [ ] Write tests: same-contact neighbor hit for `m000176`, role isolation, cross-contact isolation, deduplication, deterministic cap and long-text budget.
- [ ] Run `pytest tests/test_advisor_self_history.py -q` and confirm RED.
- [ ] Implement bounded candidate search over the existing message index, short Chinese term fallback, adjacent self message expansion, stable ranking, and budget cap.
- [ ] Add `self_evidence` to `Advisor.context`, allowed IDs, and fact-review sources; generation prompt must describe its role and time boundary.
- [ ] Run focused tests and confirm GREEN.

### Task 2: Two-round clarification and draft state

**Files:** Modify `echotrace/api/routes.py`, `echotrace/advisor/advise.py`, both live and packaged advisor templates; add `tests/test_advisor_clarification.py`.

**Interfaces:** Advice request adds `clarification_answers: list[str]` (max 2 entries, each bounded); response has `status: "ready" | "needs_input" | "draft"`, plus `question` for `needs_input` and `options` for `ready`/`draft`. Each option has `ready_to_send: bool`.

- [ ] Write RED tests for zero/one/two clarification answers, blank answers, no unnecessary prompt when facts suffice, a reviewed option without placeholder, two-round fallback with placeholder, and one rejected strategy with another accepted.
- [ ] Implement request-scoped clarification context and exact two-round state transition. Do not persist answers in Skill or canonical messages.
- [ ] Add deterministic placeholder detection after review; ready responses contain only options without placeholders. Draft options retain explicit placeholders and cannot claim sendability.
- [ ] Run focused tests and confirm GREEN; update README for new behavior.

### Task 3: Web presentation and end-to-end check

**Files:** Modify `web/src/Person.tsx` and translations in `web/src/zh-CN.ts`; use existing frontend test harness if present, otherwise verify with build and API integration tests.

- [ ] Write or extend an API/UI behavior test that checks `needs_input` form, resubmission with two-round counter, ready copy/adopt, and draft editing without direct copy/adopt.
- [ ] Implement compact clarification input on the existing advisor page and explicit draft badge. Keep current generated advice and user draft separate.
- [ ] Run focused Python tests and `npm run build`; confirm GREEN.
- [ ] Run the frozen public `conv-47` cases (`D14:7`, `D14:9`, `D15:7`) on an isolated data copy, inspect citations and sendability, and record limitations. Attempt full pytest; report any timeout or existing failures.
