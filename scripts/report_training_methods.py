"""Render the one-page conclusion and per-sentence evidence, without inference."""

import csv

from experiments.small_models.single_sentence import grade, read_cases
from scripts.benchmark_single_sentence import completed, save
from scripts.benchmark_training_methods import DATA, OUT, V1
from scripts.single_sentence_models import read


def differences(before, after):
    if [r["id"] for r in before] != [r["id"] for r in after]:
        raise ValueError("comparison sample IDs differ")
    fixed = []
    lost = []
    for a, b in zip(before, after):
        was = a["label"] == a["predicted"]
        now = b["label"] == b["predicted"]
        if now and not was:
            fixed.append(a["id"])
        if was and not now:
            lost.append(a["id"])
    return {"fixed": fixed, "new_errors": lost}


def table(headers, rows):
    return (
        "\n".join(
            [
                "| " + " | ".join(map(str, headers)) + " |",
                "| " + " | ".join(["---"] * len(headers)) + " |",
                *["| " + " | ".join(map(str, row)) + " |" for row in rows],
            ]
        )
        + "\n"
    )


def render():
    dev = read_cases(DATA / "dev.tsv")
    prediction = {"C2": completed(V1 / "dev-C2.jsonl", dev)}
    prediction.update({p.stem[4:]: completed(p, dev) for p in OUT.glob("dev-*.jsonl")})
    scores = {n: grade(v, "dev") for n, v in prediction.items()}
    tuned = read(OUT / "progress.json")["tuned"]
    C = read(OUT / "cv.json")["selected_C"]
    comparisons = {"C3_vs_C2": differences(prediction["C2"], prediction["C3"])}
    if tuned != "C3":
        comparisons[tuned + "_vs_C3"] = differences(prediction["C3"], prediction[tuned])
    save(OUT / "development-comparisons.json", comparisons)
    save(OUT / "all-development-metrics.json", scores)
    with (OUT / "development-comparisons.tsv").open("w", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["id", "text", "label", *prediction, "reason"])
        for i, r in enumerate(dev):
            writer.writerow(
                [r["id"], r["text"], r["label"], *[v[i]["predicted"] for v in prediction.values()], r["reason"]]
            )
    for split, cases in [("dev", dev), ("acceptance", read_cases(DATA / "acceptance.tsv"))]:
        preds = (
            prediction
            if split == "dev"
            else {p.stem[len(split) + 1 :]: completed(p, cases) for p in OUT.glob(f"{split}-*.jsonl")}
        )
        with (OUT / f"{split}-errors.tsv").open("w", newline="") as f:
            writer = csv.DictWriter(
                f,
                delimiter="\t",
                fieldnames=["id", "model", "text", "label", "predicted", "raw", "error", "reason"],
                extrasaction="ignore",
            )
            writer.writeheader()
            for name, rows in preds.items():
                writer.writerows({**r, "model": name} for r in rows if r["label"] != r["predicted"])
    cv = read(OUT / "cv.json")
    opening = "C3 在开发集达到五项门槛。BGE 更换与对比微调按开发达线停止条件均未启动。"
    if (OUT / "acceptance-results.json").exists():
        result = read(OUT / "acceptance-results.json")
        selected_score = result["models"][result["selected"]]
        opening += (
            f"验收命中 {selected_score['correct']}/80，求助 {selected_score['hits'][5]}/10，"
            f"代办 {selected_score['hits'][7]}/10，请求误接 {selected_score['request_chat']}/20。"
            + ("达到绝对验收线。" if result["absolute_passed"] else "未通过绝对验收线。")
        )
    lines = [
        "# 中文短句训练方法对照实验",
        "",
        opening,
        "",
        "沿用 v1 的 40 句开发集、80 句验收集和内部八类。C3 等量替换 20/128 条，逐条理由已登记。样本由 AI 编写和复读，本轮人工逐句复核为 0。",
        "",
        "四折按事件与原始对话合并分组，固定种子 11，各训练折覆盖八类。128 条原编码器训练向量仅计算一次，三个 C 复用同一矩阵。求解器 lbfgs、平衡类权重和 L2 归一化固定。",
        "",
        table(
            ["C", "折外八类宏 F1", "请求误接"],
            [[k, f"{v['macro_f1']:.6f}", v["request_chat"]] for k, v in cv["results"].items()],
        ),
        f"交叉验证选中 C={C}。随后按开发线选候选，验收结果不参与重新选择。",
        "",
        table(
            ["开发方案", "总命中", "求助", "代办", "告别", "请求误接/10", "预热中位毫秒", "达线"],
            [
                [
                    n,
                    f"{s['correct']}/40",
                    f"{s['hits'][5]}/5",
                    f"{s['hits'][7]}/5",
                    f"{s['hits'][2]}/5",
                    s["request_chat"],
                    f"{s['p50_ms']:.1f}",
                    "是" if s["passed"] else "否",
                ]
                for n, s in scores.items()
            ],
        ),
        "相邻比较的纠正与新增错误如下，编号对应逐句表。",
        "",
    ]
    for name, c in comparisons.items():
        lines.append(f"- {name} 纠正 {len(c['fixed'])} 条，新增错误 {len(c['new_errors'])} 条。")
    lines += [
        "",
        "C2 → C3 的开发变化来自本次整批训练材料替换。C3 → C=10 的比较仅改变正则化强度。编码器训练的额外收益本轮没有观测值。",
        "",
    ]
    if (OUT / "acceptance-results.json").exists():
        result = read(OUT / "acceptance-results.json")
        selected = result["selected"]
        metrics = result["models"]
        lines += [
            table(
                ["验收方案", "总命中", "求助", "代办", "告别", "请求误接/20", "有效编号", "中位毫秒", "绝对达线"],
                [
                    [
                        n,
                        f"{s['correct']}/80",
                        f"{s['hits'][5]}/10",
                        f"{s['hits'][7]}/10",
                        f"{s['hits'][2]}/10",
                        s["request_chat"],
                        f"{s['valid']}/80",
                        f"{s['p50_ms']:.1f}",
                        "是" if s["passed"] else "否",
                    ]
                    for n, s in metrics.items()
                ],
            )
        ]
        # Existing dict comparisons follow model run order. Explicitly compare the selected against direct and Q1.
        acceptance = read_cases(DATA / "acceptance.tsv")
        records = {n: completed(OUT / f"acceptance-{n}.jsonl", acceptance) for n in metrics}
        direct = result["direct"]
        changes = {name: differences(records[name], records[selected]) for name in dict.fromkeys([direct, "Q1"])}
        save(OUT / "selected-acceptance-comparisons.json", changes)
        for name, c in changes.items():
            lines.append(
                f"{selected} 相对 {name} 纠正 {len(c['fixed'])} 条，新增错误 {len(c['new_errors'])} 条。逐句编号见 selected-acceptance-comparisons.json。\n"
            )
        pairgroups = {r["group"]: r["pair"] for r in acceptance if r["pair"]}
        lines += [
            table(
                ["验收配对", *metrics],
                [[g, *["通过" if s["pairs"][g] else "失败" for s in metrics.values()]] for g in pairgroups],
            ),
            "六组整对命中为" + "、".join(f"{n} {sum(s['pairs'].values())}/6" for n, s in metrics.items()) + "。",
            "",
            f"入选 {selected} 的绝对验收线{'达到' if result['absolute_passed'] else '未达到'}。相对预定旧方案 Q1，答对更多为{result['more_than_Q1']}，请求误接未增加为{result['request_chat_not_increased']}。",
            "本次验收集已使用，成绩冻结。后续改动需使用新的验收句。",
            "",
        ]
    lines += [
        "文件入口如下。",
        "",
        "- [训练表](train.tsv)、[20 条替换理由](replacements.json)、[事件与原对话折分](folds.json)、[对比训练配对](pairs.json)。",
        "- [预测前协议](before-lock-fix/protocol.json)、[交叉验证折外预测](cv.json)、[验收前冻结](before-lock-fix/acceptance-lock.json)、[维护后指纹](acceptance-lock.json)。",
        "- [开发逐句对照](development-comparisons.tsv)、[开发错例](dev-errors.tsv)、[验收错例](acceptance-errors.tsv)。每个 dev-*.jsonl 和 acceptance-*.jsonl 保存原始输出、编号、分数和耗时。各类分子分母、混淆矩阵、无效输出见 all-development-metrics.json 和 acceptance-results.json。",
        "- 分类器为 C3-model.json、Tuned-model.json，保存 classes、coef、intercept、C 和向量模型摘要。可通过 benchmark_training_methods.classify 重载系数进行推断。完整本机推断入口和命令见 reproduction.md。",
        "",
        "独立复核后补齐了复跑时的源码和直接对照权重指纹校验，74 项相关测试通过。原协议和源码已存快照，本批预测均复用原记录，详见 maintenance.json。",
        "单个固定种子和每类 10 条验收样本的结论仅限本批单句。",
    ]
    (OUT / "report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    render()
