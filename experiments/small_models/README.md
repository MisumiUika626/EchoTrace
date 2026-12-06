# 小模型离线实验

此目录保存意图分类、短句选择、LoRA、SetFit 与传统分类器的离线实验实现。从仓库根目录使用 `PYTHONPATH=.` 运行 `scripts/` 中的实验入口，例如：

```bash
PYTHONPATH=. .venv/bin/python scripts/benchmark_single_sentence.py --help
```

实验依赖按需安装。LoRA 使用 `.[q1]`，传统分类器使用
`requirements-social-experiment.txt`，语义编码使用 `.[semantic]`。
实验模块随源码提供，正式应用的 Python 包从 `echotrace/` 构建。

应用侧的 `echotrace/router/q1.py` 在启用 `offline.router.q1_enabled` 后启动
本地推理子进程，默认关闭。训练与推理共用 `echotrace/router/q1_protocol.py` 的
文本格式与标签解析。推理需要另行提供经清单校验的模型和 adapter，可通过
`ECHOTRACE_Q1_PILOT_DIR` 与 `ECHOTRACE_Q1_BASE_DIR` 指定目录。

实验结果见[实验进展](RESULTS.md)。完整报告和历史清单保存在本地。历史冻结清单记录
当时的路径与哈希，复验原始记录需要对应快照。开始新一轮实验时重新生成清单。
权重、检查点、缓存及仍封存的第四轮盲测材料保存在本地。
