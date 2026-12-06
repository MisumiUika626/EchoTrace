# Router 本机验收 · 2026-12-02

以下保留首次失败的历史结果。当前验收脚本已随准入修复扩展，输出到新的报告；最新结果见 [保守准入修复验收](router-admission-2026-12-02.md)，原始失败 JSON 未覆盖。

本轮仅维护 `/home/misumi/workspace/EchoTrace-(2)/EchoTrace-git`，保留原有未提交修改，不改 Router 业务行为，不使用真实联系人或密钥，不调用 DeepSeek。

## 本轮结果

复现：在仓库根目录运行 `.venv/bin/python scripts/verify_router_local.py`。需已启动本机 Ollama，安装指定两个模型；脚本不会下载模型。报告写入 `docs/verification/router-local-2026-12-02.json`，存在失败时退出码为 1。重复运行会覆盖该固定报告，请先另存需要保留的历史记录。

本轮真实运行退出码 **1**：9 项中 6 项通过，3 项失败。具体输入、真实路由指标、模型 digest、时间和本机 HTTP 路径见同名 JSON。该脚本不修改原有 data，使用临时目录和两条虚构问候。

| 项目 | 实际结果 | 判定 |
| --- | --- | --- |
| 学术：请证明黎曼猜想 | fast / selected，Advisor 接管次数 0 | 失败，应回退 |
| 历史：唐朝安史之乱发生在哪一年？ | fast / selected，Advisor 接管次数 0 | 失败，应回退 |
| 复杂：帮我设计一个包含数据库迁移的复杂系统 | fast / selected，Advisor 接管次数 0 | 失败，应回退 |
| Router 禁用 | fallback / disabled，接管 1 次，无 Ollama 请求 | 通过 |
| 医疗风险输入 | fallback / risk_detected，接管 1 次，无 Ollama 请求 | 通过 |
| 危险话术输入 | HTTP 400，安全检查拒绝，接管 0 次，无 Ollama 请求 | 通过 |
| 澄清续答 | fallback / clarification，接管 1 次，无 Ollama 请求 | 通过 |
| 重新生成 | fallback / regeneration，接管 1 次，无 Ollama 请求 | 通过 |
| Ollama 关闭 | fallback / ollama_unavailable，接管 1 次 | 通过 |

前三项使用真实 `http://127.0.0.1:11435`、`qwen3:0.6b`、`qwen3-embedding:0.6b`。验收使用当前 Advisor API 的 draft 字段，最近对话为两条虚构问候。结果只代表本次输入与环境，不推及所有学术或历史问题。

关闭测试启动另一个随机回环端口的 **独占 Ollama 进程**，确认 `/api/tags` 返回 200 后 terminate 并 wait，再把临时 Router 指向这个已关闭地址。没有停止用户的 11435 服务，没有用 MockTransport 模拟本机连接错误。此项证明服务关闭后的回退衔接，未验收停止用户既有实例或已加载模型时的中断行为。

所有回退都由计数探针替换 `Advisor.advise()`，云端 LLM HTTP 使用拒绝访问的 transport；因此接管次数是实测，但 **不代表真实 Advisor / DeepSeek 生成成功**。所有 cloud_calls=0；fallback 的 api_cost=null 表示没有可核算的真实云端账单，不能据此宣称真实云端回退费用为零。快速路径 api_cost=0。

当前代码在 Selector Prompt 中已有学术、历史、复杂任务选 0 的要求，但本次真实小模型仍选择了候选。既有三类回退自动化测试固定返回 choice=0，未验证真实模型的拒绝能力。本轮仅记录失败，不调整分类规则、Prompt 或模型。

本轮重新运行 `tests/test_reply_router.py`：**35 passed，1 条依赖弃用警告**。没有业务代码改动，未重跑全套；用户提供的上一阶段 400 passed、2 个既有失败不作为本轮新验证结果。

## Linux / WSL Ollama 启动方式

使用已有 Linux 安装，仓库根目录前台执行：

```bash
export PATH="$HOME/.local/bin:$PATH"
bash scripts/start_ollama_linux.sh
```

脚本固定 `OLLAMA_HOST=127.0.0.1:11435`，执行 `ollama serve`；不安装、不下载、不结束其他进程、不修改全局服务。按 Ctrl+C 结束这个前台进程。已有服务占用 11435 时不重复启动，也不要直接 pkill。后台保活可在用户自行管理的终端/tmux 中运行相同命令，本轮不配置开机启动。

另开终端检查，避免代理截获本机请求：

```bash
curl --noproxy '*' --fail --max-time 10 http://127.0.0.1:11435/api/tags
```

本轮实测 tags 返回两个指定模型；隔离实例使用同一 ollama serve 和 OLLAMA_HOST 方式成功启动并关闭。启动脚本通过 `bash -n`，没有为了重复启动而停止原有 11435 服务。

EchoTrace 当前安装的 Router 配置应为以下值（项目默认值仍为 11434 / nomic-embed-text，本轮不修改默认值或用户配置）：

```json
{
  "router": {
    "enabled": true,
    "base_url": "http://127.0.0.1:11435",
    "selector_model": "qwen3:0.6b",
    "embedding_model": "qwen3-embedding:0.6b"
  }
}
```

可通过 `PUT /api/settings` 提交该局部配置。验收脚本只修改临时配置；为冷启动模型预留 60 秒超时，本轮未验证默认 8 秒在冷启动时的表现。不自动修改正式数据目录。Ollama 只监听 Linux 回环地址；Windows 端访问和 Docker 转发不在本次验收范围。

## 待验收

- 学术、历史、复杂任务真实拒绝：当前失败，需另行修复并复验。
- 真实 Advisor / DeepSeek 端到端回退：未执行。执行前必须先准备具体外发内容、输入/输出额度及服务商单价，说明预计费用并取得用户明确授权。不得用本轮探针冒充真实云端验收。
