# Advisor 通用礼貌兜底实施计划

1. 以失败测试定义 `general_fallback` 输出契约，确保模型选择兜底后不再触发事实复核。
2. 扩展 Advice schema 和 Advisor：模型仅选择场景，本地语料库生成候选，Evidence 为空并输出来源提示。
3. 在工作台左侧新增独立通用语料库页面，复用既有 CRUD API。
4. 运行语料库、Advisor 回归测试与前端生产构建；不修改或提交用户的其他工作树内容。
