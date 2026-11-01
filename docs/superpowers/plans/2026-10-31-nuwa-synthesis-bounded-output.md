# Nuwa Synthesis Bounded Output Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make `nuwa_synthesize` survive an 8,192-token provider output ceiling shared with reasoning, without accepting truncated JSON or weakening publication gates.

**Architecture:** Keep the existing Nuwa schema, Evidence validation, and checkpoint files. Remove duplicate raw packet material from synthesis input, then add exactly one synthesis-only compact full-regeneration retry after `finish_reason=length`; the retry receives the original complete prompt plus strict output bounds, never the truncated body.

**Tech Stack:** Python 3.12, asyncio, httpx MockTransport, Pydantic v2, pytest.

**Spec:** User request in this chat and repository `AGENTS.md` v13 supplied with the task.

## Global Constraints

- RED before production changes; no real provider or paid request.
- Keep the provider request ceiling at 8,192 and do not use the task token budget as the fix.
- Never parse, cache, or publish truncated/invalid JSON.
- Preserve Evidence, contradictions, limitations, Nuwa quality checks, and all complete gates.
- Preserve existing files/checkpoints and do not commit or push.

## Review Focus

- First truncation must produce exactly one bounded full regeneration, not a partial-JSON repair.
- A second truncation must fail with the second diagnostic retained.
- Invalid retry JSON must not create the synthesis checkpoint or publish canonical output.
- Synthesis input must retain research Evidence IDs while excluding duplicate raw messages and observations.
- Existing v2 parameters must remain compatible because base Prompt/schema fingerprints stay unchanged.

---

### Task 1: Synthesis request and retry contract

**Files:**
- Modify: `tests/test_nuwa.py`
- Modify: `tests/test_output_limit.py`
- Modify: `echotrace/distill/nuwa.py`
- Modify: `echotrace/llm/client.py`

**Interfaces:**
- Consumes: validated six-dimensional research and `LLMClient.call(...)`.
- Produces: a synthesis-only compact context and one bounded full-regeneration retry.

- [x] Add tests for duplicate-free synthesis input, normal synthesis, third-round length retry success, second length failure diagnostics, invalid retry JSON, and Evidence preservation.
- [x] Run the focused tests and record the expected RED failures.
- [x] Implement a synthesis context builder that excludes `observations` and `evidence_messages` while retaining bounded research, expression statistics, summary mode, feedback, and Evidence IDs.
- [x] Implement exactly one `nuwa_synthesize` length retry with strict array/text targets and an instruction to regenerate complete JSON from scratch without Evidence quotations.
- [x] Run the focused tests to GREEN.

### Task 2: Publication and offline regressions

**Files:**
- Modify only if a regression proves a production defect in the requested scope.

**Interfaces:**
- Consumes: Task 1 behavior.
- Produces: evidence that full/Mock/dry-run and canonical complete gates remain intact.

- [x] Run Nuwa, full, Mock closure, dry-run, canonical Skill, and manifest-focused tests.
- [x] Run the complete offline Python suite and `git diff --check`; report any unrelated baseline failure explicitly.
- [x] Inspect v2 parameter fingerprints and checkpoint layout read-only; state whether direct resume is safe and the lowest-token fallback if not.
