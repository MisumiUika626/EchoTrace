"""Public-data experiment primitives. No production routing, text generation or delivery."""

import warnings
from time import perf_counter

from .response_need import pending_help


def check_group_isolation(rows):
    families, dialogues, ids = {}, {}, set()
    for row in rows:
        if row["id"] in ids:
            raise ValueError("duplicate sample id")
        ids.add(row["id"])
        for table, key in ((families, row["family"]), (dialogues, (row["source"], row["original_dialogue_id"]))):
            if key in table and table[key] != row["split"]:
                raise ValueError("cross-split dialogue/family")
            table[key] = row["split"]


def fit_linear(vectors, allowed, *, seed, weighted, C=1.0):
    import numpy as np
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression

    keep = [i for i, labels in enumerate(allowed) if len(labels) == 1]
    if not keep or len({allowed[i][0] for i in keep}) < 2:
        raise ValueError("at least two unambiguous classes required")
    order = np.random.RandomState(seed).permutation(keep)
    x = np.asarray(vectors, dtype=np.float64)[order]
    y = np.array([allowed[i][0] for i in order])
    model = LogisticRegression(
        C=C, tol=1e-6, max_iter=2000, solver="lbfgs", class_weight="balanced" if weighted else None, random_state=seed
    )
    start = perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(x, y)
    convergence = [str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)]
    return model, {
        "seed": seed,
        "class_weight": "balanced" if weighted else None,
        "training_n": len(keep),
        "ambiguous_excluded": len(allowed) - len(keep),
        "converged": not convergence and int(max(model.n_iter_)) < 2000,
        "n_iter": model.n_iter_.tolist(),
        "warnings": [str(w.message) for w in caught],
        "training_ms": (perf_counter() - start) * 1000,
    }


def rejection_decision(row, scores, policy):
    if policy not in {"none", "margin", "margin_guard"}:
        raise ValueError("unknown rejection policy")
    ranked = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    best = ranked[0]
    margin = float(scores[best] - scores[ranked[1]])
    if policy in {"margin", "margin_guard"} and margin < 0.15:
        return {"prediction": None, "reason": "small_score_margin", "margin": margin}
    if policy == "margin_guard" and pending_help({"messages": row["messages"]})["blocks_generic_reply"]:
        return {"prediction": None, "reason": "program_explicit_unmet_help", "margin": margin}
    return {"prediction": best, "reason": "other" if best == 0 else "accepted_label", "margin": margin}


def read_douban_groups(lines, *, size):
    groups = []
    block = []
    for index, line in enumerate(lines):
        fields = line.rstrip("\r\n").split("\t")
        if len(fields) < 3 or fields[0] not in {"0", "1"}:
            raise ValueError(f"invalid Douban row {index + 1}")
        block.append((index, fields))
        if len(block) == size:
            context = block[0][1][1:-1]
            if any(x[1][1:-1] != context for x in block):
                raise ValueError("candidate group changes context")
            groups.append(
                {
                    "id": str(block[0][0] // size),
                    "original_line_start": block[0][0] + 1,
                    "context": context,
                    "candidates": [x[1][-1] for x in block],
                    "labels": [int(x[1][0]) for x in block],
                }
            )
            block = []
    if block:
        raise ValueError("partial candidate group")
    return groups


def ranking_metrics(groups, scores):
    if len(groups) != len(scores):
        raise ValueError("ranking count mismatch")
    result = {"MAP": 0.0, "MRR": 0.0, "P@1": 0.0, "R@1": 0.0, "R@2": 0.0, "R@5": 0.0}
    used = 0
    no_positive = 0
    all_positive = 0
    for group, values in zip(groups, scores):
        labels = group["labels"]
        positives = sum(labels)
        if len(values) != len(labels):
            raise ValueError("score length mismatch")
        if not positives:
            no_positive += 1
            continue
        if positives == len(labels):
            all_positive += 1
            continue
        order = sorted(range(len(values)), key=lambda i: (-values[i], i))
        ranks = [rank for rank, i in enumerate(order, 1) if labels[i]]
        used += 1
        result["MRR"] += 1 / ranks[0]
        result["MAP"] += sum(j / r for j, r in enumerate(ranks, 1)) / positives
        result["P@1"] += float(labels[order[0]])
        for k in (1, 2, 5):
            result[f"R@{k}"] += sum(r <= k for r in ranks) / positives
    return {
        **{k: v / used if used else None for k, v in result.items()},
        "evaluated_groups": used,
        "zero_positive_excluded": no_positive,
        "all_positive_excluded": all_positive,
        "total_groups": len(groups),
        "tie_break": "original candidate order",
    }
