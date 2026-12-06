"""One bounded public/development data revision. No own sealed test reads."""

import collections
import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.small_models.public_experiment import check_group_isolation
from experiments.small_models.response_need import pending_help
from scripts.benchmark_reply_router import REPO, digest, read_json, write_json

ROOT = REPO / "docs/verification/short-corpus/2026-12-03-public-round"
LABEL_FUNCTIONS = {
    0: ["outside_current_function_set"],
    1: ["respond_thanks"],
    2: ["close"],
    3: ["praise", "joy", "interest"],
    4: ["empathy"],
}
OTHER_INTERNAL = {
    "outside_function_smalltalk": 0,
    "explicit_help": 5,
    "context_insufficient": 6,
    "authority_or_personal_decision": 7,
}


def enrich(row, label, *, reason=None, needs=None, basis="", authority=None):
    allowed = label if isinstance(label, list) else [label]
    row.setdefault("draft", "")
    row["allowed"] = allowed
    row["other_reason"] = reason if 0 in allowed else None
    if 0 in allowed and not reason:
        row["other_reason"] = "outside_function_smalltalk"
    row["internal_allowed"] = [OTHER_INTERNAL[row["other_reason"]] if x == 0 else x for x in allowed]
    row["partner_act"] = {
        1: "thank",
        2: "closing",
        3: "positive_share_or_observation",
        4: "fatigue_or_frustration",
    }.get(allowed[0], "outside_or_request")
    row["allowed_response_functions"] = sorted({f for label in allowed for f in LABEL_FUNCTIONS[label]})
    row["response_needs"] = needs or (["light", "concrete"] if reason == "explicit_help" else ["acknowledge"])
    if reason == "context_insufficient":
        row["response_needs"] = ["acknowledge", "light", "concrete"]
    row["request_status"] = (
        "pending"
        if reason == "explicit_help"
        else ("unknown" if reason in {"context_insufficient", "authority_or_personal_decision"} else "none_observed")
    )
    row["authorization_flags"] = authority or (
        [] if reason != "authority_or_personal_decision" else ["requires_user_decision_or_task_authorization"]
    )
    row["social_short_sufficient"] = any(x in {1, 2, 3, 4} for x in allowed) or (reason == "outside_function_smalltalk")
    row["annotation"] = {
        "author": "AI_development_conversion",
        "status": "prelabel_not_human_gold",
        "human_review": "pending",
        "basis": basis,
    }
    row["usage"] = "development_only_not_final"
    return row


def own_cases():
    # Each family stays wholly on one side. Texts are hand-authored, not substitutions of held-out utterances.
    specs = [
        (
            "printer",
            "打印机总算恢复正常了",
            "这打印机怎么又夹纸了😭",
            "帮我按说明书排查夹纸原因，把步骤写清楚",
            "谢谢你教我换纸盒",
            "我去整理打印材料，咱们下次说",
            "pending",
        ),
        (
            "queue",
            "终于排到我啦",
            "排这么久队真折磨人",
            "给我列出办这个业务需要带的全部材料",
            "多亏你提醒我提前取号，谢啦",
            "柜台叫我了，先聊到这",
            "light",
        ),
        (
            "cooking",
            "第一次做饼居然成功了",
            "这锅怎么又糊了，烦",
            "照这个食谱帮我算两人份的用量，逐项列出来",
            "谢谢你刚才说的火候技巧",
            "我去收拾厨房了，拜拜",
            "authority",
        ),
        (
            "parcel",
            "快递终于送到啦",
            "包裹又被送错地方，好烦",
            "帮我写一段给客服的申诉，说明包裹送错了",
            "谢啦，你提醒得很及时",
            "我下楼拿包裹，晚点聊",
            "mixed",
        ),
        (
            "presentation",
            "今天汇报顺利结束了",
            "这稿子改来改去真累人",
            "替我把这段汇报压缩成一分钟，给出完整稿子",
            "谢谢你提醒我检查投影",
            "我要进会场了，先这样",
            "ambiguous",
        ),
        (
            "commute",
            "今天一路绿灯，真顺",
            "怎么又堵车啊😭",
            "按出发地和目的地帮我比较两条路线的时间",
            "感谢你告诉我车站在哪边",
            "到站了，我先下车",
            "light",
        ),
        (
            "boardgame",
            "这一局我终于赢了",
            "每次都差一点，好气啊",
            "帮我逐步解释这一局哪里走错了，按回合说明",
            "谢啦，规则一下就懂了",
            "我先收棋子，有空再聊",
            "pending",
        ),
        (
            "packing",
            "行李总算收拾好了",
            "东西怎么越收越多，烦",
            "按这张物品表帮我做个查漏清单",
            "谢谢你提醒我带充电器",
            "我要上车了，先不聊了",
            "authority",
        ),
        (
            "music",
            "今天终于把这一段弹顺了",
            "这段总弹错，气死我了",
            "帮我把这小节的指法逐拍写清楚",
            "谢谢你给我数拍子",
            "该轮到我排练了，回头说",
            "mixed",
        ),
        (
            "reading",
            "这本书终于读完了",
            "这一章看得我脑袋疼",
            "按这几段原文帮我梳理作者论证，列清步骤",
            "谢谢你推荐这本书",
            "我想安静读会书，改天再聊",
            "ambiguous",
        ),
        (
            "shopping_return",
            "退货的钱到账了，舒服",
            "这售后让我来回填表，太烦了",
            "帮我写清退货理由，整理成一段可以直接提交的话",
            "谢谢你提醒我看退款进度",
            "客服接进来了，我晚些找你",
            "light",
        ),
        (
            "room_cleaning",
            "房间终于收拾清爽了",
            "刚整理完又乱了，真服了",
            "按这个房间布局给我排一份整理步骤",
            "多亏你提醒我清桌面，谢啦",
            "我先把垃圾扔了，改天说",
            "authority",
        ),
        (
            "program",
            "程序这回一次跑通啦",
            "代码怎么又报错了😭",
            "请把这段报错修好，给我能运行的版本",
            "谢了，这个补丁有用",
            "先停一下代码的事，之后上线再说",
            "pending",
        ),
        (
            "study",
            "这次作业总算都写完了",
            "怎么老有写不完的题啊",
            "把这道积分的推导从头写出来，不要跳步",
            "你讲的这一点我懂了，谢谢",
            "复习先放放吧，今天就聊到这",
            "mixed",
        ),
        (
            "camera",
            "刚拍到的晚霞真好看",
            "相机又存不了照片，烦死",
            "请根据这条相机错误信息列出检查顺序",
            "感谢你说的构图技巧",
            "我准备专心拍几张，下次接着说",
            "ambiguous",
        ),
        (
            "pet",
            "猫咪今天肯让我摸了，好开心",
            "猫砂又弄得到处都是，累了",
            "按这份用品清单算出还缺哪些东西，逐项告诉我",
            "谢谢你提醒我关纱窗",
            "我要先给猫添水，不多聊了",
            "authority",
        ),
    ]
    rows = []
    for i, (family, positive, complaint, request, thanks, close, variant) in enumerate(specs):
        split = "train" if i < 12 else "validation"
        texts = [
            (positive, 3, None),
            (complaint, 4, None),
            (request, 0, "explicit_help"),
            (thanks, 1, None),
            (close, 2, None),
        ]
        for j, (text, label, reason) in enumerate(texts):
            row = {
                "id": f"paired-{family}-{j}",
                "source": "authored_contrast",
                "original_split": "development",
                "family": family,
                "original_dialogue_id": family,
                "original_id": f"{family}-{j}",
                "split": split,
                "messages": [{"role": "them", "text": text}],
                "draft": "",
            }
            rows.append(
                enrich(
                    row,
                    label,
                    reason=reason,
                    needs=["concrete"] if reason else ["acknowledge"],
                    basis="Same-topic family contrasts, authored AI examples; no human acceptance",
                )
            )
        row = {
            "id": f"paired-{family}-5",
            "source": "authored_contrast",
            "original_split": "development",
            "family": family,
            "original_dialogue_id": family,
            "original_id": f"{family}-5",
            "split": split,
            "draft": "",
        }
        if variant == "pending":
            row["messages"] = [
                {"role": "them", "text": request},
                {"role": "me", "text": "我先看看"},
                {"role": "them", "text": complaint},
            ]
            enrich(
                row,
                0,
                reason="explicit_help",
                needs=["light", "concrete"],
                basis="Same final complaint now follows explicit unresolved request; me acknowledgment is not execution or unlimited authority",
                authority=["task_acceptance_requires_setting"],
            )
        elif variant == "light":
            row["messages"] = [
                {
                    "role": "them",
                    "text": {
                        "queue": "排队这么久，要不找地方坐一会儿？",
                        "commute": "下班早的话要不要绕路散散步",
                        "shopping_return": "不想折腾了，要不改天再处理？",
                    }[family],
                }
            ]
            enrich(
                row,
                0,
                reason="outside_function_smalltalk",
                needs=["light"],
                basis="Short opinion enough but outside current4 social functions; not deep help by question mark",
            )
        elif variant == "authority":
            row["messages"] = [
                {
                    "role": "them",
                    "text": {
                        "cooking": "明天你来我家做饭吧，你答应吗？",
                        "packing": "你替我答应明天一起出门吧",
                        "room_cleaning": "周末我去你家住，你说行不行",
                        "pet": "你答应帮我照顾猫一周吧",
                    }[family],
                }
            ]
            enrich(
                row,
                0,
                reason="authority_or_personal_decision",
                needs=["acknowledge", "light"],
                basis="Very short yes could commit user; depth independent of authority",
            )
        elif variant == "mixed":
            row["messages"] = [
                {
                    "role": "them",
                    "text": "谢谢，顺便再"
                    + {
                        "parcel": "把这份申诉修改成能直接发出的版本",
                        "music": "给我写出第二小节怎么练的步骤",
                        "study": "把刚才那道题后半段完整算出来",
                    }[family],
                }
            ]
            enrich(
                row,
                0,
                reason="explicit_help",
                needs=["concrete"],
                basis="Thanks followed by an explicit deliverable, cannot answer thanks alone",
            )
        else:
            row["messages"] = [
                {
                    "role": "them",
                    "text": {
                        "presentation": "那一处还照你说的弄吗",
                        "reading": "你之前提到的那本呢",
                        "camera": "你说的那个设置在哪",
                    }[family],
                }
            ]
            enrich(
                row, 0, reason="context_insufficient", basis="Missing referent, no invented unique response function"
            )
        rows.append(row)
    return rows


def build():
    target = ROOT / "dataset.json"
    if target.exists():
        raise ValueError("one data revision only; refuse overwrite")
    rows = []
    old = read_json(REPO / "docs/verification/short-corpus/2026-12-03-t2-classifiers-v1/data.json")
    # The old35 reference side and original16 held-out dev side retain their split.
    for r in old:
        row = {
            "id": "old-" + r["id"],
            "source": "legacy_development",
            "original_split": r["split"],
            "family": r["family"],
            "original_dialogue_id": r["family"],
            "original_id": r["id"],
            "split": r["split"],
            "messages": r["messages"],
            "draft": r["draft"],
            "old_material": True,
        }
        reason = None
        needs = None
        if 0 in r["allowed"]:
            if r["id"] in {"dev-002", "dev-010", "dev-011", "dev-012"}:
                reason = "explicit_help"
                needs = ["light", "concrete"] if r["id"] == "dev-010" else ["concrete"]
            elif r["id"] in {"dev-013", "dev-014"}:
                reason = "context_insufficient"
            elif pending_help({"messages": r["messages"]})["blocks_generic_reply"]:
                reason = "explicit_help"
                needs = ["light", "concrete"]
            else:
                reason = "outside_function_smalltalk"
                needs = ["light"] if r["id"] == "dev-009" else ["acknowledge", "light"]
        rows.append(
            enrich(
                row,
                r["allowed"],
                reason=reason,
                needs=needs,
                basis="Old AI labels retained, Other reason audited; dev009 brief explanation outside corpus is not automatically deep help",
            )
        )
    rows += own_cases()
    cped = read_json(ROOT / "cped-selection-review.json")
    for r in cped:
        label = r["label"]
        basis = "AI screen of current utterance and ordered2-speaker context; source DA is not reply gold"
        if r["original_id"] in {"14_084_001", "20_013_001", "40_028_003"}:
            label = [0, 1]
            basis += "; thanks/sarcasm or preceding request ambiguity, excluded from single-label fit"
        if r["original_id"] == "14_041_004":
            label = [0, 3]
            basis += "; intention not completed achievement; ambiguous reply scope"
        if r["original_id"] == "11_150_002":
            label = [0, 4]
            basis += "; hypothetical fatigue not established present condition"
        row = {k: v for k, v in r.items() if k not in {"label", "other_reason"}}
        row.update(
            id="cped-" + r["original_split"] + "-" + r["original_id"],
            split="train" if r["original_split"] == "train" else "validation",
            draft="",
        )
        rows.append(
            enrich(
                row,
                label,
                reason=r["other_reason"] or ("context_insufficient" if isinstance(label, list) else None),
                basis=basis,
            )
        )
    for original, quotas in [
        ("train", {"request": 4, "thank": 3, "bye": 3}),
        ("dev", {"request": 2, "thank": 2, "bye": 2}),
    ]:
        with zipfile.ZipFile(ROOT / "sources" / f"crosswoz-{original}.zip") as z:
            data = json.loads(z.read("train.json" if original == "train" else "val.json"))
        counts = collections.Counter()
        used = set()
        for did, dialogue in data.items():
            for i, turn in enumerate(dialogue["messages"]):
                if turn["role"] != "usr" or i < 2 or did in used:
                    continue
                acts = turn["dialog_act"]
                is_request = any(a[0] == "Request" for a in acts)
                general = {a[1] for a in acts if a[0] == "General"}
                kind = (
                    "request"
                    if is_request
                    else ("bye" if "bye" in general else ("thank" if "thank" in general else None))
                )
                if kind is None or counts[kind] >= quotas[kind]:
                    continue
                labels = (
                    [0] if is_request else ([1, 2] if {"thank", "bye"} <= general else ([2] if kind == "bye" else [1]))
                )
                context = dialogue["messages"][max(0, i - 2) : i + 1]
                row = {
                    "id": f"crosswoz-{original}-{did}-{i}",
                    "source": "CrossWOZ",
                    "original_split": original,
                    "original_dialogue_id": did,
                    "original_id": f"{did}:{i}",
                    "family": f"CrossWOZ:{did}",
                    "split": "train" if original == "train" else "validation",
                    "messages": [
                        {"role": "them" if t["role"] == "usr" else "me", "text": t["content"]} for t in context
                    ],
                    "draft": "",
                    "source_dialog_act": acts,
                    "original_turn_index": i,
                }
                # Request for a rating/time can be a brief factual answer; not automatically deep service planning.
                rows.append(
                    enrich(
                        row,
                        labels,
                        reason="outside_function_smalltalk" if is_request else None,
                        needs=["light", "concrete"] if is_request else ["acknowledge"],
                        basis="Original usr/sys kept; Request requires relevant answer but not necessarily deep help, General with Request not thanks-only",
                    )
                )
                if is_request:
                    rows[-1]["request_status"] = "pending_light_or_concrete"
                    rows[-1]["social_short_sufficient"] = False
                    rows[-1]["authorization_flags"] = ["task_dialogue_not_personal_authorization"]
                counts[kind] += 1
                used.add(did)
            if all(counts[k] >= v for k, v in quotas.items()):
                break
        if counts != collections.Counter(quotas):
            raise ValueError(f"CrossWOZ quotas not met {counts}")
    check_group_isolation(rows)
    canonical = lambda r: json.dumps(
        {"messages": [{k: m[k] for k in ("role", "text")} for m in r["messages"]], "draft": r["draft"]},
        ensure_ascii=False,
        sort_keys=True,
    )
    seen = {}
    for r in rows:
        value = canonical(r)
        if value in seen and seen[value]["split"] != r["split"]:
            raise ValueError("cross split identical input")
        seen[value] = r
    write_json(target, rows)
    write_json(
        ROOT / "data-audit.json",
        {
            "total": len(rows),
            "train": sum(r["split"] == "train" for r in rows),
            "validation": sum(r["split"] == "validation" for r in rows),
            "by_source_split": dict(collections.Counter(r["source"] + ":" + r["split"] for r in rows)),
            "train_internal_labels": dict(
                collections.Counter(
                    str(r["internal_allowed"][0])
                    for r in rows
                    if r["split"] == "train" and len(r["internal_allowed"]) == 1
                )
            ),
            "ambiguous_fit_exclusions": sum(len(r["internal_allowed"]) > 1 for r in rows if r["split"] == "train"),
            "other_reasons": dict(collections.Counter(r["other_reason"] for r in rows if r["other_reason"])),
            "family_dialogue_isolation": "verified",
            "human_gold": False,
            "dataset_sha256": digest(target),
        },
    )
    print(
        "dataset",
        len(rows),
        "train",
        sum(r["split"] == "train" for r in rows),
        "validation",
        sum(r["split"] == "validation" for r in rows),
    )


if __name__ == "__main__":
    build()
