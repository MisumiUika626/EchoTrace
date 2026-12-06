# Full Map Evidence ID Recovery Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Safely normalize uniquely recoverable zero-padded Evidence IDs and reuse the current exact-context Full Map review without another provider call.

**Architecture:** Add a pure Full Map Evidence normalizer, run it after schema parsing but before Evidence validation, and extend exact job/stage/context review recovery to normalized Full Map output. Preserve the raw review and write a separate correction audit.

**Tech Stack:** Python 3.12, Pydantic, pytest, SQLite/JSON checkpoints

**Spec:** `docs/superpowers/specs/2026-11-01-full-map-evidence-id-recovery-design.md`

## Global Constraints

- Never mutate permanent messages, canonical Evidence IDs, source fingerprints, or the saved raw review.
- Never make a provider request during offline recovery verification or resume the paid task automatically.
- Normalize only an invalid `m` plus digits ID whose six-digit zero-padded candidate exists in `allowed_ids`.
- Run all existing Evidence and Full Map business validators after normalization.
- Preserve unrelated dirty-worktree changes.

## Review Focus

- Already-valid six-digit IDs remain byte-for-byte unchanged.
- Unknown, non-numeric, over-width, and still-out-of-range IDs remain invalid.
- Normalization that creates duplicate Evidence IDs is rejected by existing validation.
- A corrected finding still needs an owned first-coverage ID and valid speaker/quote attribution.
- Review recovery is bound to the exact job, stage, context hash, and parameter-compatible checkpoint.

---

### Task 1: Deterministic Evidence ID normalizer

**Files:**
- Modify: `echotrace/distill/full_reduce.py`
- Test: `tests/test_full_reduce.py`

**Interfaces:**
- Produces: `normalize_full_map_evidence_ids(document: dict, allowed_ids: set[str]) -> list[dict]`

- [ ] Write failing tests for unique `m00690 -> m000690`, unchanged valid IDs, unknown/non-numeric IDs, and duplicate-after-normalization rejection.
- [ ] Run the focused tests and confirm RED for missing normalization.
- [ ] Implement the pure normalizer without changing claims, quotes, or message data.
- [ ] Run focused Full Map validation tests and confirm GREEN.

### Task 2: Pre-validation normalization and exact review recovery

**Files:**
- Modify: `echotrace/llm/client.py`
- Modify: `echotrace/distill/full_reduce.py`
- Test: `tests/test_full_reduce.py`
- Test: `tests/test_nuwa_source_recovery.py`

**Interfaces:**
- Consumes: `normalize_full_map_evidence_ids(...)` from Task 1.
- Produces: `LLMClient.call(..., normalizer=...)` applies schema parsing, normalization, Evidence validation, then business validation; exact saved reviews may recover only when normalization yields corrections and all validation passes.

- [ ] Write a failing async test with a transport that must never be called and an exact-context saved Full Map review containing `m00690`.
- [ ] Assert recovered output uses `m000690`, preserves the raw review, writes a correction audit, and adds no token usage.
- [ ] Add negative tests for wrong context hash and an unrepairable ID; both must require the provider path rather than accepting saved output.
- [ ] Run tests and confirm RED.
- [ ] Reorder normalization before Evidence validation and generalize exact-context recovery only for stages with an explicit normalizer.
- [ ] Wire the Full Map normalizer into `map_chunk`.
- [ ] Run Full Map and Nuwa recovery tests and confirm GREEN.

### Task 3: Real checkpoint offline verification and regressions

**Files:**
- Test only; do not alter `data/phase8-acceptance-cou` artifacts or resume jobs.

**Interfaces:**
- Consumes the existing job `9f521696fa424f63849e1b7586ac68d5` review and 2204 authorized Evidence IDs.
- Produces verification evidence only.

- [ ] Run an offline harness against a temporary copy of the exact saved review/context and assert zero HTTP calls, all corrected IDs authorized, and Full Map validation succeeds.
- [ ] Compare `token_usage` count before/after and assert no new rows for the job.
- [ ] Run `tests/test_full_reduce.py`, `tests/test_full_chunking.py`, `tests/test_nuwa_source_recovery.py`, and Evidence boundary tests.
- [ ] Run the full pytest suite; if the known sandbox stall recurs, stop it and report targeted evidence separately.
- [ ] Report the safe next action without invoking `/resume`.
