# 通用礼貌语料库 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 为 EchoTrace 增加完全本地、无画像和无模型也可用的通用礼貌建议及可维护语料库。

**Architecture:** 独立 SQLite 表和 `PoliteLibrary` 服务封装种子、CRUD、风险分类与确定性筛选；FastAPI 暴露无联系人 API；React 的对话求助页增加独立通用模式和管理界面，不改变个性化 Advisor 协议。

**Tech Stack:** Python 3.11、SQLite、FastAPI/Pydantic、pytest、React 19、TypeScript、Vite

**Spec:** `docs/superpowers/specs/2026-11-29-polite-library-design.md`

## Global Constraints

- 不读取联系人聊天、Skill、RAG、API Key，不调用网络或模型。
- 内置项只能启用/禁用；用户项可新增、编辑、启停、删除。
- 高风险输入不得返回简单附和；不自动代发，不写联系人数据或检索索引。
- 保留当前工作树中的用户改动，不做破坏性 Git 操作或无关重构。

## Review Focus

- 空白或只有空格的输入应得到安全回退，不报错也不产生联系人依赖。
- 显式选择“附和观点”但输入涉及金钱/医疗/冲突时，风险边界必须覆盖显式场景。
- 用户项禁用后不能被建议命中，重新启用后可恢复。
- 内置项的更新/删除必须被拒绝，但启停必须持久化。
- 用户自定义文本含脚本样式内容时应作为普通文本返回，由 React 转义展示。

---

### Task 1: 本地存储与确定性建议服务

**Files:**
- Create: `echotrace/polite_library.py`
- Modify: `echotrace/db/schema.sql`
- Test: `tests/test_polite_library.py`

**Interfaces:**
- Produces: `PoliteLibrary(db)`；`list_entries(scene=None, enabled=None)`；`create_entry(payload)`；`update_entry(id, payload)`；`delete_entry(id)`；`suggest(text, scene=None, limit=3)`。

- [ ] 写失败测试：默认种子幂等、用户 CRUD、内置项只允许启停、场景筛选、无匹配回退。
- [ ] 运行 `./.venv/bin/python -m pytest tests/test_polite_library.py -q`，确认因模块/表不存在而 RED。
- [ ] 最小实现独立表、稳定内置键、验证和 CRUD。
- [ ] 写并运行风险测试，确认显式附和场景遇到敏感/冲突输入时 RED。
- [ ] 实现风险优先分类和只返回澄清/关心/边界候选的降级。
- [ ] 运行 `./.venv/bin/python -m pytest tests/test_polite_library.py -q`，确认 GREEN。

### Task 2: 无联系人 API 与隔离验证

**Files:**
- Modify: `echotrace/app.py`
- Modify: `echotrace/api/routes.py`
- Test: `tests/test_polite_api.py`

**Interfaces:**
- Consumes: Task 1 的 `PoliteLibrary`。
- Produces: `GET/POST /api/polite-library`、`PATCH/DELETE /api/polite-library/{id}`、`POST /api/polite-suggestions`。

- [ ] 写失败 API 测试：无联系人/模型配置建议、CRUD/默认启停、响应标注、无 LLM 调用。
- [ ] 运行 `./.venv/bin/python -m pytest tests/test_polite_api.py -q`，确认 404/缺服务 RED。
- [ ] 增加 Pydantic 输入模型、薄路由与 `app.state.polite_library` 装配。
- [ ] 运行 Task 1–2 测试，确认 GREEN。

### Task 3: 对话求助通用模式与语料管理

**Files:**
- Modify: `web/src/Person.tsx`
- Modify: `web/src/zh-CN.ts`
- Modify: `web/src/style.css`

**Interfaces:**
- Consumes: Task 2 的通用 API；保留现有 `/contacts/{cid}/advisor` 和 `/chat`。
- Produces: 无画像可进入的“通用礼貌建议”模式、候选复制/写入草稿、内置启停和用户条目 CRUD 界面。

- [ ] 先将 UI 接到尚不存在的翻译键/组件逻辑并运行 `npm run build`，确认 TypeScript RED。
- [ ] 补齐状态、API 调用、结果标注、管理表单与中文文案；个性化 consent 仅在个性化/模拟模式出现。
- [ ] 补充响应式样式并运行 `npm run build`，确认 GREEN。

### Task 4: 回归与文档

**Files:**
- Modify: `README.md`
- Modify: `docs/进度.md`

**Interfaces:**
- Consumes: Tasks 1–3 的最终行为。

- [ ] 记录本地通用模式的入口、数据边界和限制，不宣称模型或真实 QCE 验收。
- [ ] 运行新增测试、Advisor 相关测试、前端构建、`git diff --check`。
- [ ] 运行完整 `./.venv/bin/python -m pytest -q` 并如实记录所有失败。
