# Full Map 目标人物角色契约设计

## 目的

防止模型把 `sender="me"` 的另一位发言人误当成目标人物。新的 Full Map 请求必须同时用结构化上下文和 Prompt 明确：`sender="them"` 是目标人物（本次为 `111`），`sender="me"` 是对话中的另一位发言人。

## 方案

考虑过仅改 Prompt、仅加上下文字段、两者同时使用。选择两者同时使用：Prompt 提供不可误读的规则，结构化 `role_contract` 携带目标名称和稳定 sender 映射，并进入完整请求预算、分片边界、context 哈希和检查点指纹。这样模型看到的契约与系统实际校验一致，且任何角色契约变化都会使旧检查点不兼容。

## 行为与边界

- `full_map` context 增加 `target_name` 与 `role_contract`；规划预算和真实调用必须调用同一个 context builder，避免 dry-run/执行漂移。
- `direct`、非空 `quote` 只能引用 `them`；仅有 `me` 证据的内容只能按现有规则标为有明确限制的 reported/inference，否则拒绝。
- 不改变数据库角色、不自动翻转消息、不接受旧污染输出。
- Prompt/上下文/预算变化意味着当前失败任务不可直接续跑；保留其诊断，用户之后新建 full 任务。
- 本轮只做离线代码与测试，不创建任务、不调用 provider。

## 验收

- RED→GREEN 证明规划阶段与 Map 执行阶段生成完全相同的 `role_contract`。
- 捕获真实构造的请求，断言目标名 `111`、`them=目标人物`、`me=另一位发言人` 同时存在于结构化 context 与 Prompt。
- 模型若仍返回仅由 `me` 支撑的 direct finding，现有校验继续拒绝。
- dry-run、Full Map/Reduce、动态分片和相关回归通过；旧任务和 token_usage 不发生变化。
