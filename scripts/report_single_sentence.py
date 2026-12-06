"""Render a Chinese report from saved single-sentence scores, without loading a model."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests/fixtures/short_corpus/single_sentence_v1"
DEFAULT = ROOT / "docs/verification/short-corpus/2026-12-05-single-sentence-v1"
LABELS = ["日常", "感谢", "告别", "积极分享", "吐槽疲劳", "明确求助", "需澄清", "代执行或决定"]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def table(headers, rows):
    def line(row):
        return "| " + " | ".join(str(v).replace("|", "\\|") for v in row) + " |"
    return [line(headers), line(["---"] * len(headers)), *(line(r) for r in rows), ""]


def metrics_section(out, split):
    report = read(out / f"{split}-metrics.json")
    scores = report["models"]
    names = list(scores)
    predictions = {n: [json.loads(s) for s in (out / f"{split}-{n}.jsonl").read_text().splitlines()]
                   for n in names}
    title = "开发" if split == "dev" else "验收"
    lines = [f"## {title}成绩", ""]
    lines += table(["检验项", *names], [
        ["总体正确", *[f"{s['correct']}/{s['n']}" for s in scores.values()]],
        ["5、7 → 0–4", *[f"{s['request_chat']}/{s['support'][5] * 2}" for s in scores.values()]],
        ["有效编号", *[f"{s['valid']}/{s['n']}" for s in scores.values()]],
        ["空 / 非法 / 截断", *[" / ".join(str(s['invalid'][k]) for k in ('empty','invalid_number','truncated'))
                             for s in scores.values()]],
        ["预热后单句中位耗时（毫秒）", *[f"{s['p50_ms']:.1f}" for s in scores.values()]],
        ["短句预测为 0 或 6", *[f"{s['short_0_or_6']}/{s['short_n']}" for s in scores.values()]],
        ["代办误判为分析（7 → 5）", *[s['matrix'][7][5] for s in scores.values()]],
        ["五项均达线", *["是" if s["passed"] else "否" for s in scores.values()]],
    ])
    lines += table(["期望类别", *names], [[f"{i} {label}", *[f"{s['hits'][i]}/{s['support'][i]}"
                            for s in scores.values()]] for i, label in enumerate(LABELS)])
    lines += ["### 关键配对", ""]
    pairs = {}
    for i, r in enumerate(predictions[names[0]]):
        if r["pair"]:
            pairs.setdefault((r["pair"], r["group"]), []).append(i)
    pair_rows = []
    for (kind, group), indices in pairs.items():
        indices.sort(key=lambda i: predictions[names[0]][i]["variant"] in ("polite", "execute"))
        expected = "5 / 5" if kind == "polite" else "5 / 7"
        sample_ids = " / ".join(predictions[names[0]][i]["id"] for i in indices)
        pair_rows.append([group, sample_ids, expected, *[
            " / ".join(str(rows[i]["predicted"] if rows[i]["error"] is None else rows[i]["error"])
                       for i in indices) for rows in predictions.values()]])
    lines += table(["事件", "样本", "期望顺序", *names], pair_rows)
    lines += ["整对命中为" + "，".join(f"{n} {sum(s['pairs'].values())}/{len(s['pairs'])}"
                                      for n, s in scores.items()) + "。", "",
              "### 八类混淆矩阵", "", "行是期望编号，列是实际编号。无效输出单列在总表中。", ""]
    for name, s in scores.items():
        lines += [f"**{name}**", ""]
        lines += table(["期望 / 实际", *range(8)], [[i, *r] for i, r in enumerate(s["matrix"])])
    lines += ["### 同句纠正与新增错误", ""]
    for comparison, change in report["comparisons"].items():
        after, before = comparison.split("_vs_")
        lines.append(f"- {after} 相对 {before} 纠正 {len(change['fixed'])} 条（{'、'.join(change['fixed']) or '无'}），"
                     f"新增 {len(change['new_errors'])} 条错误（{'、'.join(change['new_errors']) or '无'}）。")
    lines += ["", f"[逐条错例与判断依据]({split}-errors.tsv) · " +
              " · ".join(f"[{n} 逐句预测]({split}-{n}.jsonl)" for n in names), ""]
    return lines


def render(out):
    decision = read(out / "baseline-decision.json")
    choice = read(out / "selection.json") if (out / "selection.json").exists() else {}
    best, selected = decision["best"], choice.get("selected")
    verdict = read(out / "verdict.json") if (out / "verdict.json").exists() else None
    if verdict:
        phase = f"入选的 {selected} 在本批 80 句上" + ("达到" if verdict["passed"] else "未达到") + "五项验收线。"
        if selected == "C2":
            phase += " 与预定旧方案的附加比较" + ("也达到改进条件。" if verdict["improved"] else "未构成达标改进。")
        if not verdict["passed"] or (selected == "C2" and not verdict["improved"]):
            phase += " 本次验收成绩冻结，后续改动需另用新验收句。"
    elif choice and not selected:
        phase = "一轮分类头改进后仍未达到开发线。80 条独立验收句保留，模型验收推理次数为 0。"
    elif selected:
        phase = f"{selected} 达到开发线，独立验收待执行。"
    else:
        phase = "两个旧模型均未达到开发线，分类头拟合待执行。"
    lines = ["# 中文聊天短句分类 · 单句 v1", "", phase, "",
             f"按预测前固定的排序，较好旧方案为 **{best}**。排名依次看开发达标、答对数、请求误接次数和单句实测延迟。", "",
             "## 样本和测量", "",
             "- 开发 40 句，每类 5 条。独立验收 80 句，每类 10 条。验收的礼貌词与权限配对各 3 组，合计占用 9 条求助和 3 条代办。",
             "- 输入为对方的一句话，历史和草稿均为空。沿用允许分析资料、代发送和代承诺需授权的原设置。直接评分内部 0–7 类。",
             "- 样本与标注理由由 AI 编写并复读，实际人工逐句复核为 **0 条**。3 条歧义候选在第一次预测前移入讨论表。",
             "- 两阶段均要求全部输出有效、5/7 误接成 0–4 至多 1 条。开发另需总体 ≥34/40、各类 ≥4/5；验收需总体 ≥68/80、各类 ≥8/10，且 5、7 各 ≥9/10。",
             "- 两个旧模型保留原输入模板和权重。C1 用项目本地 Ollama 向量，Q1 用 CPU float32、种子 11 的已训 LoRA 和原确定性生成。单条耗时含输入构造及解析，每模型预热一次，排除加载、预热和写盘。短句指规范化后至多 8 字。",
             "- 比对历史训练末句、跨集合场景组、规范化重复和字符相似度（阈值 0.72），近义改写另由 AI 复读。模型输入仅取原句。六组验收配对的所有成员均留在同一集合。",
             "", "[冻结协议与文件摘要](run-lock.json) · [较好旧方案和混淆选择](baseline-decision.json)", ""]
    lines += metrics_section(out, "dev")
    if (out / "C2-model.json").exists():
        head = read(out / "C2-model.json")
        with (DATA / "train.tsv").open(encoding="utf-8") as stream:
            train = list(csv.DictReader(stream, delimiter="\t"))
        source_counts = Counter(int(r["label"]) for r in train if r["source"] != "new")
        conf = Counter()
        for name in ("C1", "Q1"):
            for line in (out / f"dev-{name}.jsonl").read_text().splitlines():
                r = json.loads(line)
                if r["predicted"] != r["label"]:
                    conf[r["label"], r["predicted"]] += 1
        targets = "、".join(f"{a} → {b}（{conf[a,b]} 次）" for a,b in decision["top_confusions"])
        lines += ["## 唯一一轮分类头拟合", "",
                  f"汇总两个旧模型的有向混淆后选中 {targets}。同频时按期望和预测编号升序选取。每种写 8 对，每对只改一项影响类别的条件。", "",
                  f"96 条基础句逐类各 12 条。其中复用旧训练末句 {sum(source_counts.values())} 条，各类依次为 "
                  + "、".join(str(source_counts[i]) for i in range(8))
                  + f" 条，余下 {96-sum(source_counts.values())} 条新写。加 32 条成对训练句，共 128 条。", "",
                  "冻结 C1 的向量模型，直接编码当前原句。逻辑回归使用平衡类权重、种子 11。拟合记录收敛状态为 "
                  + ("已收敛。" if head["fit"]["converged"] else "未收敛。"),
                  "", "[训练指纹](fit-lock.json) · [分类头权重](C2-model.json) · [入选记录](selection.json)", ""]
    if verdict:
        lines += metrics_section(out, "acceptance")
    if (out / "maintenance.json").exists():
        lines += ["## 结果一致性复核", "",
                  ("开发推理完成后，独立代码复核发现缓存读取未校验模型名及原始输出与编号的一致性。"
                  "新增回归测试先复现失败，再增加模型身份、编号复算和有效耗时校验。"
                  "全部 120 行历史预测通过修复后的校验，计分一致。"
                  "该次修改还清理了本轮代码的静态检查项。修复前源码、运行锁与入选记录保存在快照目录，"
                  "当前运行锁登记修复后版本，模型推理次数沿用原记录。"),
                  "", "[维护记录](maintenance.json) · [修复前运行锁](before-resume-validation-fix/run-lock.json)", ""]
    lines += ["## 复跑", "",
              "从 EchoTrace-git 根目录使用项目 .venv、本机 11435 端口的 Ollama 及原 Q1 文件。模型服务未启动时，在另一个终端执行 `bash scripts/start_ollama_linux.sh`。底座迁移后可用 `--qwen-base` 指定通过原清单校验的本地目录。", "",
              "```bash", ".venv/bin/python scripts/benchmark_single_sentence.py dev --output /tmp/sentence-replay",
              "# 仅在 C1、Q1 都未达开发线时执行", ".venv/bin/python scripts/benchmark_single_sentence.py fit --output /tmp/sentence-replay",
              "# 仅在有方案达到开发线时执行", ".venv/bin/python scripts/benchmark_single_sentence.py acceptance --output /tmp/sentence-replay",
              ".venv/bin/python scripts/report_single_sentence.py /tmp/sentence-replay", "```", "",
              ("相同输出目录会读取已完成的逐句记录。新目录可复现实验；已评分验收句的重放只能复核历史结果。"
              "原始样本、标签、事件、依据与复核状态见 `tests/fixtures/short_corpus/single_sentence_v1/`。"
              "单句分类的调用入口为 `scripts.single_sentence_models.load_predictor`，返回的异步函数只接收原句。"), "",
              "结论限于本批合成单句及其 AI 标签。"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?", default=DEFAULT)
    directory = parser.parse_args().output.resolve()
    (directory / "report.md").write_text(render(directory), encoding="utf-8")
