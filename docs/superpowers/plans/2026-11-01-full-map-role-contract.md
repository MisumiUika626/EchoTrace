# Full Map Role Contract Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make every Full Map request unambiguously identify `them` as the named target and `me` as the other speaker.

**Architecture:** Add one shared `full_map_context(...)` builder used by planning and execution, and reinforce the same mapping in `prompts/full_map.md`. Context changes remain part of request budgeting and checkpoint fingerprints.

**Tech Stack:** Python 3.12, pytest, Markdown prompts

**Spec:** `docs/superpowers/specs/2026-11-01-full-map-role-contract-design.md`

## Global Constraints

- Do not mutate stored speaker roles or accept old contaminated output.
- Do not resume/create jobs or call a provider.
- Planner and execution contexts must be identical for the same inputs.
- Preserve unrelated dirty-worktree changes.

## Review Focus

- Target names containing Unicode or punctuation remain data, not instructions.
- Empty target names still retain the stable sender mapping.
- Budget calculations include the new contract.
- Existing strict direct/quote role validation remains unchanged.
- Old checkpoints become incompatible through existing prompt/context fingerprints.

---

### Task 1: Shared Full Map context contract

**Files:**
- Modify: `echotrace/distill/planner.py`
- Modify: `echotrace/distill/full_reduce.py`
- Modify: `echotrace/distill/pipeline.py`
- Test: `tests/test_full_reduce.py`
- Test: `tests/test_full_chunking.py`

**Interfaces:**
- Produces: `full_map_context(messages: list[dict], owned_ids: list[str], target_name: str) -> dict`.

- [ ] Write failing tests asserting exact target/other mapping and planner/executor context parity.
- [ ] Confirm RED.
- [ ] Implement the shared builder and thread `target_name` through `map_chunk`.
- [ ] Confirm focused GREEN.

### Task 2: Prompt reinforcement and regressions

**Files:**
- Modify: `prompts/full_map.md`
- Test: `tests/test_full_reduce.py`
- Test: `tests/test_distill_dry_run.py`

**Interfaces:**
- Consumes: `full_map_context(...)` from Task 1.

- [ ] Write a failing request-capture test asserting the rendered prompt contains the explicit role contract and target name.
- [ ] Confirm RED, update the Prompt, then confirm GREEN.
- [ ] Run Full Map/Reduce, chunking, dry-run, Evidence, and Nuwa recovery suites.
- [ ] Verify the real failed job status and token_usage are unchanged; do not resume it.
- [ ] Run the full suite or report the known sandbox stall separately.
