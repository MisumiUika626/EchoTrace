# EchoTrace · 回声痕迹

本机运行的 QQ 私聊归档、人物蒸馏与对话求助工作台。FastAPI / SQLite / React / TypeScript / ECharts，中文界面，Windows 优先。

支持「导入 → 数据体检 → 消息浏览 → 蒸馏四件套 → 证据回查 → 对话求助 → 追加与版本回滚」。QCE 是可选的独立导出工具；本地文件流程不依赖它。

## 安装与启动

### Docker Compose（单机）

安装 Docker Desktop（或 Docker Engine 与 Compose）后，在项目根目录运行。Linux 上先用 `mkdir -p data` 创建数据目录；默认以 UID/GID 1000 运行，若本机账户不同，可在启动前设置 `ECHOTRACE_UID` 和 `ECHOTRACE_GID`。

```bash
docker compose up -d --build
```

浏览器打开 <http://127.0.0.1:8765>；查看状态用 `docker compose ps`，查看日志用 `docker compose logs -f echotrace`，停止用 `docker compose down`。再次启动可用 `docker compose up -d`。Compose 只向宿主机回环地址开放端口，前端和 API 由同一个容器提供。首次构建需要网络下载镜像及依赖。

容器内数据目录是 `/app/data`，映射到项目的 `./data`；重建或停止容器不会删除聊天、设置与人物 Skill。备份前先执行 `docker compose down`，再复制整个 `data/`，其中含明文聊天和密钥。Docker 版 CLI 可运行 `docker compose exec echotrace echotrace --help`；导入宿主机文件时，先把文件放进 `data/`，再以 `/app/data/文件名` 作为容器内路径。

QCE 仍需用户在宿主机自行安装、登录和启动。容器内的 `127.0.0.1` 指向容器自身；如需连接宿主机 QCE，在设置中改为 `http://host.docker.internal:40653`。若 QCE 仅监听宿主机回环地址而 Docker 无法转发到该地址，需要在 QCE 侧配置宿主机网关可达的监听地址；请勿将 QCE 暴露到公网。此 Docker 接入尚未经过真实 QCE 联测，本地文件导入不依赖 QCE。

### Windows 本机运行（Python / Node）

需要 Python 3.11+、Node.js 22+ 和 npm。以下在项目根目录用 PowerShell 执行；安装和构建依赖时需要网络：

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe scripts/build.py
.\.venv\Scripts\echotrace.exe
```

启动后自动创建本地数据目录并打开 <http://127.0.0.1:8765>。完成安装与构建后，日常只需最后一条命令；已激活虚拟环境时可直接运行 `echotrace`。不需要账号，也不需要先配置模型。

```powershell
# 更换端口、数据目录，或关闭自动打开浏览器
.\.venv\Scripts\echotrace.exe serve --port 8766 --data-dir "D:\EchoTraceData" --no-browser
```

默认数据目录是**启动时所在目录**下的 `data/`，请固定启动目录或始终指定 `--data-dir`。服务仅监听 `127.0.0.1`。API 文档：<http://127.0.0.1:8765/api/docs>。在启动终端按 Ctrl+C 停止。

### Linux / WSL 本机运行（Python / Node）

需要 Python 3.11+、Node.js 22+ 和 npm；首次安装依赖与构建需要网络。在项目根目录的 Bash 终端执行：

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
.venv/bin/python scripts/build.py
.venv/bin/echotrace
```

启动后在 Linux 浏览器打开 <http://127.0.0.1:8765>；WSL 中也可从 Windows 浏览器访问该地址。完成安装与构建后，日常在项目根目录运行 `.venv/bin/echotrace` 即可。无需账号，也无需先配置模型。按 Ctrl+C 停止服务。

如需固定数据目录、修改端口或避免自动打开浏览器，可执行：

```bash
.venv/bin/echotrace serve --port 8766 --data-dir "$PWD/data" --no-browser
```

本机运行时数据目录默认位于**启动时所在目录**下的 `data/`；请固定启动目录或显式指定 `--data-dir`。WSL 与 Windows 本机运行如果使用不同数据目录，不会自动共享聊天和人物 Skill。Linux/WSL 本机运行不需要 Docker；若选择上面的 Docker Compose 方式，使用的是容器内独立的 Python 环境。

### Linux 本地回复 Router / Ollama

已有 Linux Ollama 与 `qwen3:0.6b`、`qwen3-embedding:0.6b` 时，在项目根目录运行 `bash scripts/start_ollama_linux.sh`，固定监听 `127.0.0.1:11435`。请将 Linux Ollama 安装目录加入 PATH；该脚本不安装或下载模型。EchoTrace Router 需另行配置该地址和两个模型名。

启动与配置见 [Linux Ollama 说明](docs/verification/router-local-2026-12-02.md#linux--wsl-ollama-启动方式)。Router 现增加保守准入，只有明确支持的低风险日常互动才尝试本地候选；任务、疑问和不确定输入回退原 Advisor。修复后真实本机验收 15/15 通过，范围与限制见 [准入修复记录](docs/verification/router-admission-2026-12-02.md)；真实 DeepSeek 回退仍未执行。

### Q1 本地意图分类（可选）

在 **设置 → 模型服务 → 本地意图分类** 打开 **启用 Q1 小模型**，然后保存。开关默认关闭，保存后下一次回复建议生效。API 可通过 `PUT /api/settings` 写入 `{"router":{"q1_enabled":true}}`。

源码版可在 EchoTrace 的 Python 环境安装 `python -m pip install -e '.[q1]'`。运行需要第一轮冻结的 Q1 adapter 和与其匹配的 Qwen3-0.6B 基座。基座路径以 Q1 归档的 `model-download.json` 为默认值。移动基座后，启动时用 `ECHOTRACE_Q1_BASE_DIR` 指向本地目录。独立安装时，用 `ECHOTRACE_Q1_PILOT_DIR` 指向本地的 `2026-12-03-lora-pilot` 归档目录，其中需包含原始 `adapter-seed11` 权重。模型在首次符合条件的请求中加载，并校验文件指纹。CPU 环境可在启动前设置 `OMP_NUM_THREADS=4` 和 `MKL_NUM_THREADS=4`。

可在对话求助里粘贴一条对方原话，或在最新归档消息来自对方时填写草稿。原有隐私和风险检查先执行。Q1 判断可接话后，继续使用现有 Ollama 检索和选句；分类拒判、超时或模型不可用时，交给常规 Advisor。训练与评估入口见[小模型离线实验](experiments/small_models/README.md)。


## 先体验虚构样例

仓库自带 5,000 条完全虚构的消息，包含图片占位、表情、约定、冲突与和解。

1. 点击「导入聊天记录」，选择 `tests/fixtures/fictional.jsonl`，解析预览。
2. 在身份确认中勾选 `fiction-me` 为自己，人物称呼填「林间（虚构）」，对方标识填 `fiction-them`。
3. 导入后可离线查看体检报告、搜索消息、收藏原话。同一人物再次导入同一文件不会增加消息。
4. 如需蒸馏，先配置你自己的模型服务，再明确同意本次上下文外发。少于 200 条消息会拒绝蒸馏。

也可以在启动前用命令行导入：

```powershell
.\.venv\Scripts\echotrace.exe import --file tests/fixtures/fictional.jsonl --name "林间（虚构）" --uid fiction-them --me fiction-me
.\.venv\Scripts\echotrace.exe
```

导入支持 JSON / JSONL / TXT / HTML / XLSX，多文件、粘贴文本和自定义正则。QQ TXT 会优先识别 BOM；无 BOM 时严格尝试 UTF-8、GBK、UTF-16，并校验消息头。编码不明确时可在高级选项或 CLI `--encoding` 显式指定，不会用替换字符静默吞错。大文件推荐逐行 JSONL；旧 `.xls` 请先转换为 `.xlsx`。HTML 兼容常见结构，并非任意网页都可解析。媒体保留原始字段和占位，不理解图片、语音内容，也不自动下载远程素材。

新导入按源文件出现顺序保存完整正文，并为每个会话生成连续 `sequence` 和 `m000001` 形式的稳定 Evidence ID；规范化消息指纹不包含导入时间。重复文件、平台消息 ID 和无平台 ID 的源位置分别用于幂等判断。旧数据库会按原有 `ts,id` 顺序一次性回填并标记 `legacy_order`，因此只能保证迁移后稳定，不能恢复旧版本已经丢失的原始顺序。

## 模型与隐私

在左侧栏底部「设置」中填写 OpenAI 兼容 Base URL（通常包含 `/v1`）、API Key、模型 ID、思考参数适配器，或直接打开 [模型设置](http://127.0.0.1:8765/#settings)。默认模型 ID 为 `deepseek-v4.1-flash`、思考深度 Max，这只是可修改的默认配置，**不保证你的服务商提供该模型或支持 Max**。

设置页展示适配器实际发送的参数，可选择 `reasoning_effort`、`thinking.budget_tokens`、自定义字段或不发送思考参数。连通性测试只读取模型列表，不发送聊天，不验证生成能力或思考深度是否生效。

- 导入、统计、浏览、检索均在本机进行。没有遥测、云同步或自动代发 QQ 消息。
- 主动蒸馏、求助、模拟对话才会向配置的模型服务发送相关上下文；首次配置与实际调用都有明确确认。
- 「仅匿名统计摘要」不发送聊天原文、名字或旧模拟对话；输入质量明显下降，且不自动抽取原话语料。你本次主动填写的求助草稿仍属于需发送的输入。
- 图片和语音文件不发送给模型。应用不能控制服务商对已发送文本的保存和使用方式。

所有模型输出经统一网关、结构校验、证据归属检查、重试和用量记账。验证失败的输出保存在本机 `review/` 供复核，任务失败，不发布为有效画像。用量是服务商返回值或本地估算，费用以服务商账单为准。

## 人物工作台

- **画像**：八个固定板块；区分原文支撑和模型推断，点击证据定位具体消息。
- **雷达与演化**：八维综合分固定为统计 60% + 模型 40%，显示置信度、差异说明。月度/近一年/90天/30天展示本地统计，近期范围截至该版本最后一条消息；大事记附证据，日期是证据发言日期。
- **人物 Skill**：蒸馏模型加载女娲 Skill 原文，执行六维研究、三重筛选、独立测试与精炼，再生成人物自己的 `SKILL.md`。研究、证据和验证报告随 ZIP 下载，可主动安装到用户 `~/.agents/skills/` 或启动目录下 `.claude/skills/`。已有同名 Skill 不覆盖；重跑与本地重建均创建新版本，保留历史快照。
- **重要话语**：逐字原话、主题、评分、前后各三条上下文，支持搜索、人工收藏、删除及导出。
- **现实求助**：结合人物档案、RAG、最近对话、有限检索到的本人旧消息和自己的表达风格，生成稳妥/升温/真实三种策略。互动判断和反应预测可以明确标为推断；没有合适历史消息时不强填 Evidence ID。缺少必要的本人信息时最多补问两轮；仍不足则显示带占位符的待编辑草稿，不能直接复制或采纳。无效引用会撤下并提示；事实复核有问题的策略最多重写并复核一次，仍不通过时隐藏该策略；全部不通过则不发布。复核会增加模型用量与等待时间，仍可能漏判或误拒，发送前请自行核对。
- **通用礼貌建议**：在「对话求助」中可主动切换；尚无人物画像时会默认打开。它只读取独立的本地语料库，按输入或所选场景给出日常低风险候选，不读取联系人聊天、Skill、RAG 或密钥，也不调用模型和网络。内置条目可启停，自己的条目可新增、编辑、启停和删除；候选只能复制或放入草稿，不会自动发送，也不会写入联系人 Evidence 或检索索引。涉及争议事实、强烈负面情绪、金钱、医疗、法律、隐私、关系承诺或冲突站队时，不给简单附和，只提供澄清、关心或边界提示。
- **模拟对话**：明确标注 AI 模拟，保存本地历史；不是与真人通信。
- **版本**：保存不可变快照、对比、回滚。未变分片可复用缓存；分片、模型、模板或角色映射变化时重新计算。
- **任务**：进度、token 用量、暂停、取消、提高预算后继续。重启后中断任务保留为暂停，由你手动恢复；不会自动继续模型外发。

关系分数是文本统计与模型推断，不是心理测评，也不能证明真人的想法。格式质检、模型语义测试与本人认可分别是不同的判断；通过测试后仍需回查原文。

默认检索使用 jieba / FTS5 + 256 维**词项哈希向量** + RRF，不宣称语义理解。可安装 `.[semantic]` 并在设置页选择已存在的 SentenceTransformer 本地目录；应用不自动下载模型。sqlite-vec 可用时使用向量扩展，否则有本地检索降级。

## 用女娲蒸馏人物 Skill

模型请求实际携带女娲的 `SKILL.md`、`extraction-framework.md` 和 `skill-template.md` 完整原文。优先读取用户本机 `~/.agents/skills/`、`~/.codex/skills/` 下的 `nuwa-skill` 或 `huashu-nuwa`；未安装时使用项目随附的 MIT 授权副本，无需另装女娲。报告记录材料来源与 SHA256。

1. 导入并确认人物身份，在「设置」配置模型；点击「开始蒸馏」并确认本次外发。可勾选在三个女娲摘要检查点暂停，默认自动继续。
2. 模型以**纯本地语料模式**研究身份与观点、对话反应、表达DNA、他者评价、决策行动和时间线。仅使用该版本选定的聊天样本，不搜索私人信息。
3. 候选心智模型经过跨领域、生成力、排他性三重检验，证据不足降为启发式或舍弃。独立测试设计者出题，扮演请求只收到人物 Skill 与问题，评审请求再对照原文；最多修复两轮，然后双视角精炼并复验。

Nuwa v6 将模型数、张力数、已知题数等丰富度指标单独报告，不靠固定数量判定完整性。已知立场答错、引用或角色错误仍会阻止正式 full Skill 发布；已知题的源消息在提炼阶段可回查，阶段 Evidence ID 对账记录在 Nuwa 报告中。旧版本的完成状态不会追溯改写。
4. 在人物「Skill」页查看研究、筛选、实际问答、薄弱项与精炼结果。下载 ZIP 或安装后，用「用某某的视角」等触发词启用生成的人物 Skill。

旧人物档案在「Skill」页点击**「模型重跑 Skill」**即可补齐流程；复用原有画像和采样输入，生成新版本。「本地重建为新版本」不调用模型，不能补做研究或验证；重建内容改变时会标记原验证失效。

女娲部分基础为 12 次模型请求；有建议整合与复验时为 15 次，每轮修复另加 3 次，最多两轮，另有前置分片分析及失败重试成本。每次请求包含方法原文，建议结合预算提示选择模型。已完成阶段有检查点，中断后手动继续只补做缺失部分。仅匿名统计模式缺少真实观点和语气，会明确降级，不能据统计补造人物。

生成的人物 Skill 包含角色规则、心智模型、决策启发式、表达DNA、回答工作流与诚实边界；`references/` 同时保存六维研究、原话、所用证据和女娲报告。导出包包含聊天证据，请按原始记录的隐私范围保存与分享。本轮已验证流程与输入隔离，真实模型的人物还原质量仍需人工核对。

## 大体量聊天的蒸馏与恢复

设置页将「模型上下文窗口」与「单次输出上限」分开。官方地址上的 `deepseek-flash`、`deepseek-v4-pro` 使用项目内有日期的官方容量元数据；第三方地址、别名或未知模型必须勾选「我已向当前服务商确认此容量」，EchoTrace 不会按相似名字猜测。程序计算完整序列化请求（系统指令、阶段 Prompt、schema、角色与消息元数据、输出/思考预留），再保留 `max(1024, 上下文容量的 1%)` 安全余量。当前没有匹配 tokenizer 时使用确定性的保守字符估算器，并明确显示 `approximate`；估算不能替代服务商实际分词或计费。

开始付费调用前，可在蒸馏窗口点击「本机预演」，或运行 `echotrace distill --contact ID --dry-run`。预演在 API Key、Base URL 连通性和隐私同意检查之前完成，不读取密钥、不联网、不创建任务或 Skill，也不返回聊天正文；它与正式 `full` 执行共用同一 Whole/Chunked 边界，同时核算观察和语录两个请求阶段。

`full` 是新任务默认：按 `sequence` 完整首次覆盖授权范围，每片尽量装满；相邻片只可重叠最多 3 条完整消息，且不超过内容容量的 5%，如果影响新内容就从最旧重叠开始缩减到 0。过长单消息只在模型输入视图切片，按偏移重组必须逐字等于数据库原文。`full` 必须授权发送原文，成本通常更高。`sampled` 保留 quick/standard/deep，用于低成本预览，界面和版本列表会标注“抽样预览”；旧任务没有 mode 时继续按 sampled 恢复。Phase 3 的输入覆盖完整不等于 canonical Skill 已 `complete`，正式 `distill_manifest.json`、新 Map-Reduce/Evidence 语义门槛和三风格 Reply 仍属后续阶段。

抽取遇到截断、上下文超长或持续校验失败时，自动拆分消息片段，单条长消息保留原 ID 与字符偏移；最多递归六层。无法继续拆分的片段遇到截断时，输出额度由 4096 逐级翻倍，最多尝试八档；始终受用户输出上限、剩余上下文和任务总预算约束，不会每次直接申请 384K。拆分决定、扩容进度和成功子片均保存检查点，手动继续只补未完成部分。可定位的错误引用或原话只请求修正错误条目，保留已通过条目。汇总阶段截断会在上下文与用户输出上限内有限扩容；仍失败时保留检查点并显示本次申请额度、设置上限和上下文窗口，不发布残缺结果。思考 token 可能与正文共享输出额度，实际以服务商为准；截断复核文件保留额度及用量元数据。所有已返回的截断、修复请求均计入用量。

人物观察中的 `quote` 仅存放目标本人原话。已标为推断、证据全部来自另一位发言人且引文逐字匹配这些证据时，程序在本地清空 `quote`，保留观察及证据 ID，在推断说明中明确注明出处，并将原引文和原说明记录到 `review/attribution-*.json`。继续旧任务时先检查保存的局部修复结果，符合上述条件即可本地恢复，不重复调用模型。无法逐字匹配、证据 ID 错误、混合来源或未标为推断的错误归属仍须修复，不自动放行。

原话抽取允许没有结果：分片没有目标本人消息时直接保存空语录，不调用模型，旧失败子片也按此恢复。回复里嵌入的他人引文和 QQ 原始消息编号不能替代当前片段的本人源消息及项目证据 ID。局部语录修复可返回空数组撤回全部错误候选，程序保留已通过条目，并将撤回项保存到 `review/withdrawn-quotes-*.json` 供复核；非空修复仍须逐项对应，人物观察不使用此撤回规则。已有成功检查点继续复用。

女娲研究中，已明确 `inferred=true`、有推断说明且证据均在本维度原始消息内的条目，若误标 `source_kind=direct`，程序仅将来源类型改为 `inference`，保留结论、证据、置信度及限制说明，并写入归属纠正审计。同一任务及完全相同上下文的旧校验失败输出可先在本地纠正、完整重验，通过后保存研究检查点，不重复计费。错误 ID、无推断说明、未标推断的直接事实以及被截断输出不通过此路径放行；他者研究仍不接受聊天材料冒充独立第三方证实。

人物 Skill 盲答测试的允许引用范围为：实际送入 `SKILL.md` 正文的显式 `evidence:` 编号，与当前版本证据索引中的消息取交集。程序不把问题中的编号、未展示的全量记录或标准答案加入盲答引用范围；盲答仍只接收 Skill 与问题，独立评审才接收预期答案和研究材料。此前因漏读 Markdown 引用而失败的回答，可按同一任务、阶段及完整上下文在本地重新验证恢复；保留回答、引用及原始复核输出，不删引用绕过校验。

分片处理采用固定并发工作池，不再为所有分片同时创建任务，也不再设置整项任务 30 分钟截止；每次模型请求仍有超时与总 token 预算限制。版本内的 `evidence.sqlite` 保存全部已抽取观察及所采样消息，`coverage.json` 记录采样比例和月份/主题分布；画像按月份与主题选取有限材料，女娲六维分别检索对应材料。完整本地观察不因汇总预算而删除，但这仍不等于全量语义覆盖，快速/标准档也仍有采样。

引用校验检查 ID 是否实际提供、所属人物、发言人及原话逐字匹配；观察日期按证据时间计算，不能用模型填的日期替代。匿名摘要模式不发送旧索引中的原话。结构校验和独立模型评审不能保证所有语义推断正确，人物观点与还原质量仍需人工核对。十万、三十万、五十万条合成消息已纳入本地索引与检索测试，未对这些规模执行付费模型蒸馏。

## 可选：连接 QCE 导出 QQ 私聊

本机尚未安装 QCE；EchoTrace 不会代装、启动或打包它。请从导出中心的官方 [qq-chat-exporter Releases](https://github.com/shuakami/qq-chat-exporter/releases) 入口，按照上游文档自行准备工具和登录环境。

回填本机地址（默认 `http://127.0.0.1:40653`）与 Token 并检测；连接后可选会话或查询 QQ 号对应 UID，设置时间、格式、资源链接和目录，导出后自动导入。支持 QCE 任务刷新、取消和删除，WebSocket 失败时轮询兜底，以及你主动开启的定时归档。该定时任务只连接本机 QCE，不触发模型蒸馏。

漫游导出仅支持私聊；独立查看模式不支持此导出。`partial` 会提示可能缺失，任何结果都不能证明腾讯服务端记录完整。ZIP 只用于归档，导入前请手动解压。当前 QCE 协议通过模拟测试，**尚未连接真实 QCE 验证版本兼容性**。

## 命令行任务

`export` / `distill` 连接已启动的 EchoTrace 服务，并持续显示任务进度。它们的 `--port` 必须与服务一致，数据目录由服务决定。`--uid` 在导入时表示对方稳定标识，在导出时表示 QQ 号；导出也可使用 `--peer-uid`。

```powershell
# 不读取 API Key、不联网，只预演完整请求容量与分片
.\.venv\Scripts\echotrace.exe distill --contact 1 --dry-run

# 在另一个终端启动服务并配置好模型后，默认 full 完整覆盖
.\.venv\Scripts\echotrace.exe distill --contact 1 --consent --mode full --token-limit 500000

# 抽样预览仍可选档位；摘要只允许用于 sampled
.\.venv\Scripts\echotrace.exe distill --contact 1 --consent --mode sampled --tier quick --summary --model your-model --thinking high

# 起止时间为 Unix 秒。需要本机 QCE 已就绪
.\.venv\Scripts\echotrace.exe export --name "示例人物" --uid 123456 --me 654321 --start 1767225600 --end 1769904000 --format STREAMING_JSONL

# 更多选项
.\.venv\Scripts\echotrace.exe --help
```

导出还可用 `--output-dir`、`--no-auto-import`。Ctrl+C 退出命令行进度查看时，已创建的后台任务仍保留，可在任务中心处理。

## 本地数据与备份

```text
data/
  echotrace.db                  SQLite WAL、消息、检索、设置、任务、用量
  .secrets.json                 模型密钥 / QCE Token（独立文件）
  people/{slug}/
    health.json                体检
    persona.json  radar.json   当前画像 / 雷达
    quotes.jsonl  metrics.json self_style.json
    skill/                     SKILL.md + references/（研究、原话、证据、验证报告）
    nuwa_report.json           女娲调研、筛选、验证与精炼结果
    rag/                       索引配置；向量数据在 SQLite
    versions/v{n}/             四件套及参数、来源、检查点快照
  exports/                     上传与导出文件
  prompts/                     自定义提示词及历史
  review/                      未通过校验的模型输出
```

聊天与密钥均**未加密存储**，Windows 的权限设置不等同于独立的保险库。建议停止服务后复制整个数据目录备份，包含 `.secrets.json` 时按密钥管理；不要只复制正在写入的 SQLite 主文件。`data/`、数据库、构建产物、虚拟环境均已排除 Git。自定义数据目录也请自行排除版本管理和云同步。

## 验证与开发

开发与验收仅使用虚构记录和模拟模型，未向真实模型发送记录，也未安装 QCE。

```powershell
# 自动化测试；禁用宿主机无关 pytest 插件
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
$env:TEMP="$pwd\web\.build-tmp"
$env:TMP=$env:TEMP
New-Item -ItemType Directory -Force $env:TEMP | Out-Null
.\.venv\Scripts\python.exe -m pytest -p pytest_asyncio.plugin -q

# 类型检查、生产构建和静态资源打包
.\.venv\Scripts\python.exe scripts/build.py

# 可选浏览器验收：需系统 Microsoft Edge，不下载浏览器
.\.venv\Scripts\python.exe -m pip install playwright
.\.venv\Scripts\python.exe scripts/verify_browser.py

# 真实子进程强杀/手动恢复，以及空数据目录 CLI 启动验证（均不连接真实模型/QCE）
.\.venv\Scripts\python.exe scripts/verify_recovery.py
.\.venv\Scripts\python.exe scripts/verify_startup.py

# 生成虚构文件并测量解析、清洗、插入、FTS、统计的耗时和进程峰值 RSS
.\.venv\Scripts\python.exe scripts/benchmark.py --count 10000
.\.venv\Scripts\python.exe scripts/benchmark.py --count 1000000
```

Windows 11 / Python 3.14 本机实测：本轮 52 项测试通过，最后网络恢复调整的相关 14 项回归通过；新增设置经 Edge 验证桌面与 390px 移动布局。早期完整浏览器流程已覆盖女娲报告；历史强杀恢复、空目录 CLI 启动及性能结果仍保留：10,000 条导入 0.797 秒 / 66.93 MB，1,000,000 条导入 304.108 秒 / 81.21 MB。这些是特定机器上的虚构 JSONL 结果，未包含真实模型蒸馏耗时。详细范围、原始结果和待验证项见 [进度与验收](docs/进度.md)。

前端开发可在 `web/` 执行 `npm run dev`；后端通过 `ECHOTRACE_DEV=1` 允许本机 5173 端口的开发来源。生产运行无需 Node.js 常驻。

## 当前限制

- 真实模型的生成质量、20 条事实人工抽查、真实 QCE、干净机器安装与系统级抓包尚未验收。
- 模拟对话的 SSE 在上游结构化结果校验完成后分段发送，尚非原生上游 token 流。
- 深度档按全部记录分片，快速/标准档确定性抽样；追加或重采样可能使部分旧分片重新计算，并非最少重算。
- HTML 解析会整体读取文件；大体量请使用 JSONL。媒体目前只归档元数据与占位。
- 结构持续无效时保存待复核文件并失败，不会自动把宽松解析产物发布为可信画像。
- 依赖 jieba / Uvicorn 的部分接口有弃用警告；目前测试通过，已限制 setuptools 版本以兼容 jieba 的运行时依赖。

## 来源与许可证

[完整需求](docs/EchoTrace-项目提示词.md) · [实现计划](docs/实现计划.md) · [续接提示词](docs/快速启动提示词.md) · [NOTICE](NOTICE.md)

[qq-chat-exporter](https://github.com/shuakami/qq-chat-exporter) 为 GPL-3.0，本项目只通过 HTTP API 和导出格式互操作，不复制或分发其源码、二进制。女娲 Skill 原文按 MIT 授权随附，具体来源及 NapCat 相关出处见 NOTICE。EchoTrace 自身许可证由项目所有者决定，目前未指定。
