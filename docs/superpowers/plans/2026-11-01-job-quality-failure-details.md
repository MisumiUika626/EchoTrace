# Job Quality Failure Details Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在任务中心安全展示导致候选 Skill 未发布的具体 Nuwa 门禁失败项。

**Architecture:** pipeline 在最终门禁失败前从当前候选版本生成仅含检查名称和简短原因的结构化摘要，保存到 job result；React 任务卡片兼容性地渲染该数组。旧任务没有该字段时继续只显示原错误。

**Tech Stack:** Python、FastAPI/SQLite job store、React/TypeScript、pytest、Vitest/Vite（若项目已有）。

**Spec:** `docs/superpowers/specs/2026-11-01-job-quality-failure-details-design.md`

## Global Constraints

- 不改变 complete、Evidence、Nuwa 或 Skill 哈希门槛。
- 不包含聊天正文、Evidence 原文、模型原始响应、Prompt 或密钥。
- 不自动重试或增加预算，不修改已有检查点。
- 未经用户确认不 commit、push 或修改 PR。

## Review Focus

- 质量文件缺失或损坏时仍返回通用错误，不产生二次异常。
- 原因文本必须有长度边界，不能成为模型正文泄露通道。
- 多个失败检查按已有顺序展示。
- 旧任务没有结构化字段时前端不报错。
- 非 Nuwa 任务不显示空的失败原因区域。

---

### Task 1: 后端安全失败摘要

**Files:**
- Modify: `echotrace/distill/pipeline.py`
- Modify: `tests/test_full_chunking.py`

**Interfaces:**
- Produces: job result 字段 `quality_failures: list[{name: str, reason: str}]`。

- [ ] 写失败测试：degraded Nuwa 任务结果包含失败检查“心智模型数量”或模拟语义失败，且不包含原始输出字段。
- [ ] 运行定向测试并确认 RED。
- [ ] 最小实现有界安全摘要，并在抛出 `NUWA_QUALITY_INCOMPLETE` 前写入 job result。
- [ ] 运行定向测试并确认 GREEN。

### Task 2: 任务卡片展示

**Files:**
- Modify: `web/src/WorkspacePages.tsx`
- Modify: `web/src/zh-CN.ts`
- Test: 使用现有前端测试；若无组件测试基础，则以 TypeScript 构建和后端契约测试验证兼容性。

**Interfaces:**
- Consumes: `job.result.quality_failures`。

- [ ] 先增加可测试的格式化/渲染断言并确认 RED；若无前端测试框架，先用源码契约测试锁定字段与文案。
- [ ] 在通用错误下渲染“未通过原因”列表，兼容缺失字段。
- [ ] 运行前端测试或 `npm run build` 确认 GREEN。

### Task 3: 回归验证

**Files:**
- Test only.

- [ ] 运行 Nuwa 门禁、canonical、Mock、dry-run 相关离线测试。
- [ ] 运行前端构建、Python 编译与 `git diff --check`。
- [ ] 报告实际通过项与未验证项，不进行真实模型调用或 Git 发布操作。
