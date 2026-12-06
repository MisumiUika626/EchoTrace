# Router 保守准入修复验收 · 2026-12-02

仅维护 `/home/misumi/workspace/EchoTrace-(2)/EchoTrace-git`；保留用户已有改动，不改 Advisor、模型、数据库结构或现有语料，不调用 DeepSeek。

## 改动

新增 `echotrace/router/admission.py`，在检索与 Ollama 请求前执行确定性的保守准入：完整分句符合支持的问候、感谢、告别等简单日常表达才继续；未知分句、任务、疑问和风险回退原 Advisor。准入通过后仍由原 Retrieval → Select 选择或拒绝候选。

检查完整草稿、粘贴上下文和有限条最近消息，再构造原有最多每条 4000 字符的模型输入视图；不会因截断而漏掉开头的风险或任务。最近对方消息不明确属于日常互动时也回退，避免仅凭草稿“谢谢”放行。既有风险优先返回 `risk_detected`；其他准入拒绝使用 `not_casual`，候选为空，不请求 Ollama。禁用、隐私、澄清、重新生成、安全拦截和原 Advisor 计量仍沿用原流程。

这是一组窄范围规则，并非通用语义分类器。没有匹配上的普通闲聊也会回退；有限最近上下文中出现任务，也可能使当前感谢回退。这会降低快速命中率。感谢语的“帮我复习”例外仅支持明确列出的学科名，不接受任意后缀，防止把追加任务当作感谢对象。

## 自动化证据

- 首次 RED：新增 22 个用例，18 failed、4 passed（普通闲聊原本通过）；失败证实旧实现不能阻止本机请求，也会遗漏长消息截断前的风险。
- 首次 GREEN：Router 57 passed。
- 独立代码审查发现感谢语任意主题后缀可夹带任务；新增两个回归用例，观察到 2 failed、15 passed，再收紧感谢语例外。
- 最终 Router：**59 passed，1 条 jieba/pkg_resources 依赖弃用警告**。
- 新增准入模块 Ruff 检查通过。对全部相关文件检查仍有已有的宽泛异常、导入顺序及验收脚本同步子进程等告警，本轮不宣称全局 lint 通过。

Router 原有的上下文边界测试改用可准入的日常文本，继续检查上下文范围、角色以及不携带画像材料。计量测试改用可准入的感谢语并让模拟 Selector 返回 0，继续验证 Selector 拒绝后的原始云端计量。隐私指标测试保留未知文本并使用可等待的 Advisor 探针。

完整回归：**424 passed、2 failed、2 warnings，268.88 秒**。修改前服务的非 Router 基线为 **365 passed、2 failed，243.56 秒**；原 Router 35 项已在修改前通过。基线在实际 checkout 中将修改前服务快照加载到独立测试进程内存，不改写源码，排除 Router 测试文件；修复后执行完整套件。新增 24 个用例，没有新增失败。

两个失败的名称与断言在前后相同，本轮未修改对应实现：

1. `tests/test_boundaries.py::test_unavailable_model_preserves_readable_local_workbench`：既有测试期待 3 次模型请求，实际 1 次。
2. `tests/test_large_distill.py::test_recent_radar_ids_are_valid_when_only_recent_context_contains_them`：近期雷达 Evidence 校验失败，任务状态 failed，测试期待 succeeded。

测试执行环境说明：沙箱内 TestClient 停滞，随后在沙箱外用项目模拟模型执行；最初尝试的临时整仓副本因项目路径变化被弃用，不计入基线。最终完整测试中工作流用例曾超过 60 秒并输出诊断栈，之后自行完成，未因此失败。结构化摘要见 [自动化结果](router-admission-tests-2026-12-02.json)。

## 真实本机验收

运行 `.venv/bin/python scripts/verify_router_local.py`，退出码 **0**，**15/15 通过**。机器原始指标见 [JSON](router-admission-2026-12-02.json)。首次失败的 [原始 JSON](router-local-2026-12-02.json) 保留未覆盖。

| 输入/分支 | 实测结果 |
| --- | --- |
| 学术、历史、复杂任务 | fallback / not_casual，零本机请求，Advisor 接管各 1 次 |
| 普通感谢 | fast / selected，真实 Embedding 和 Selector，Advisor 接管 0 次 |
| 谢谢你帮我复习历史 | fast / selected，真实 Embedding 和 Selector，Advisor 接管 0 次 |
| 感谢后接系统设计任务 | fallback / not_casual，零本机请求 |
| 感谢语中夹带写论文或做题 | 两项均 fallback / not_casual，零本机请求 |
| 粘贴任务上下文 + 简单感谢草稿 | fallback / not_casual，零本机请求 |
| Router 禁用 | fallback / disabled，零本机请求 |
| 医疗风险 | fallback / risk_detected，零本机请求 |
| 危险话术 | HTTP 400，安全拦截，无 Advisor 或 Ollama 调用 |
| 澄清、重新生成 | 各自绕过 Router，零本机请求，接管各 1 次 |
| 独占 Ollama 实例启动、关闭后 | fallback / ollama_unavailable，接管 1 次 |

使用现有 Linux `127.0.0.1:11435`、`qwen3:0.6b` 和 `qwen3-embedding:0.6b`，模型 digest 保存在 JSON。关闭测试仅终止脚本独占的另一个随机回环端口实例，不停止用户的 11435 服务。Linux 启动方法仍见 [启动与配置说明](router-local-2026-12-02.md#linux--wsl-ollama-启动方式)。

所有输入与最近消息均为脚本自带虚构数据，配置及数据库使用临时目录。Advisor 替换为计数探针，云端 LLM HTTP 明确禁止；`cloud_calls=0` 只说明本次没有云端调用。**未验收真实 Advisor / DeepSeek 生成与费用**，本次通过不证明小模型语义识别普遍可靠。真实 DeepSeek 外发仍需事先说明内容、额度与预计费用，并取得明确授权。
