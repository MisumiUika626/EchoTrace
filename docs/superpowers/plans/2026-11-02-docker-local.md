# Local Docker Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Start the local EchoTrace web workbench with one Docker Compose command and persistent host data.

**Architecture:** Build React and Python in one multi-stage image. Compose binds host loopback and mounts `data`. Docker-only QCE address validation adds the host gateway name.

**Tech Stack:** Docker Compose, Node 22, Python 3.11, FastAPI, pytest.

**Spec:** `docs/superpowers/specs/2026-11-02-docker-local-design.md`

## Global Constraints

- Keep localhost-only browser access and preserve all existing features.
- Never put chat data or secrets in an image.
- No real QCE or model calls in automated checks.

## Review Focus

- Container restart retains the same data directory.
- Browser Host and Origin checks still accept localhost and reject remote hosts.
- QCE host gateway acceptance is unavailable outside Docker mode.
- Image includes compiled React assets and Nuwa templates.
- Docker daemon may be unavailable; report build and runtime verification separately.

### Task 1: Container packaging and startup

**Files:** Create `Dockerfile`, `compose.yaml`, `.dockerignore`; modify `README.md`.

- [ ] Write container configuration checks and observe failure.
- [ ] Build Node assets, install Python package, start Uvicorn on container interface.
- [ ] Validate Compose and image/runtime when Docker daemon is available.

### Task 2: Docker QCE address

**Files:** Modify `echotrace/config.py`; test `tests/test_docker_config.py`.

- [ ] Write failing tests for Docker-only host gateway acceptance and non-Docker rejection.
- [ ] Add the narrow hostname allowance.
- [ ] Run focused and relevant existing tests.
