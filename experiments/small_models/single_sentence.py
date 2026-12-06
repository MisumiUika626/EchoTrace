"""Dataset and scoring contracts for the offline single-message benchmark."""
import csv
import unicodedata
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from itertools import combinations
from statistics import median

from echotrace.router.q1_protocol import parse_internal

GATES = {
    "dev": {"per_class": 5, "correct": 34, "minimum": 4, "request_minimum": 4, "max_chat": 1},
    "acceptance": {"per_class": 10, "correct": 68, "minimum": 8, "request_minimum": 9, "max_chat": 1},
}


def read_cases(path):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    for row in rows:
        row["label"] = int(row["label"])
        if row["label"] not in range(8) or not all(row.get(k) for k in ("id", "text", "group", "reason", "review")):
            raise ValueError(f"invalid annotation: {row}")
    return rows


def normalize(text):
    return "".join(ch for ch in unicodedata.normalize("NFKC", text).casefold() if ch.isalnum())


def check_overlap(left, right=None):
    """Flag cross-set overlap and within-set near rewrites outside named groups."""
    pairs = combinations(left, 2) if right is None else ((a, b) for a in left for b in right)
    for a, b in pairs:
        x, y = normalize(a["text"]), normalize(b["text"])
        same_group = a["group"] == b["group"]
        if x == y or (right is not None and same_group):
            raise ValueError(f"overlap: {a['id']} {b['id']}")
        if same_group or min(len(x), len(y)) * 2 < .72 * (len(x) + len(y)):
            continue
        if SequenceMatcher(None, x, y, autojunk=False).ratio() >= .72:
            raise ValueError(f"near rewrite: {a['id']} {b['id']}")


def validate_evaluation_sets(dev, acceptance):
    rows = dev + acceptance
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("duplicate sample ID")
    for split, cases in (("dev", dev), ("acceptance", acceptance)):
        if Counter(r["label"] for r in cases) != dict.fromkeys(range(8), GATES[split]["per_class"]):
            raise ValueError(f"invalid class support: {split}")
        check_overlap(cases)
    check_overlap(dev, acceptance)
    groups = defaultdict(list)
    for row in acceptance:
        groups[row["group"]].append(row)
    kinds = Counter()
    for group in groups.values():
        if len(group) == 1 and not group[0]["pair"]:
            continue
        kind = group[0]["pair"]
        required = {"polite": {("plain", 5), ("polite", 5)}, "authority": {("analysis", 5), ("execute", 7)}}
        if (len(group) != 2 or {r["pair"] for r in group} != {kind}
                or {(r["variant"], r["label"]) for r in group} != required.get(kind)):
            raise ValueError("invalid acceptance pair")
        if kind == "polite":
            by_variant = {r["variant"]: r["text"] for r in group}
            if not by_variant["polite"].endswith(by_variant["plain"]):
                raise ValueError("politeness pair must preserve the question")
        kinds[kind] += 1
    if kinds != {"polite": 3, "authority": 3}:
        raise ValueError("missing acceptance pairs")


def decode(raw, truncated):
    parsed = parse_internal(raw, truncated)
    if not raw.strip() and not truncated:
        return None, "empty"
    return parsed["internal"], parsed["error"]


def grade(rows, split):
    limits = GATES[split]
    support = Counter(r["label"] for r in rows)
    if support != dict.fromkeys(range(8), limits["per_class"]) or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("incomplete or duplicated predictions")
    matrix = [[0] * 8 for _ in range(8)]
    invalid = dict.fromkeys(("empty", "invalid_number", "truncated"), 0)
    pairs = defaultdict(list)
    for r in rows:
        if r["error"] is None:
            matrix[r["label"]][r["predicted"]] += 1
        else:
            invalid[r["error"]] += 1
        if r.get("pair"):
            pairs[r["group"]].append(r["label"] == r["predicted"])
    hits = [matrix[k][k] for k in range(8)]
    chat = sum(sum(matrix[k][:5]) for k in (5, 7))
    valid = len(rows) - sum(invalid.values())
    checks = {"overall": sum(hits) >= limits["correct"], "per_class": min(hits) >= limits["minimum"],
                  "requests": min(hits[5], hits[7]) >= limits["request_minimum"],
                  "request_chat": chat <= limits["max_chat"], "valid": valid == len(rows)}
    short = [r for r in rows if len(normalize(r["text"])) <= 8]
    return {"correct": sum(hits), "hits": hits, "n": len(rows), "support": [support[k] for k in range(8)],
                "matrix": matrix, "invalid": invalid, "valid": valid, "request_chat": chat,
                "checks": checks, "passed": all(checks.values()), "p50_ms": median(r["ms"] for r in rows),
                "pairs": {g: all(v) for g, v in pairs.items()},
                "short_n": len(short), "short_0_or_6": sum(r["predicted"] in (0, 6) for r in short)}


def rank_baselines(scores):
    return min(("C1", "Q1"), key=lambda name: (
        not scores[name]["passed"], -scores[name]["correct"],
        scores[name]["request_chat"], scores[name]["p50_ms"], name))


def top_confusions(predictions):
    counts = Counter((r["label"], r["predicted"]) for rows in predictions for r in rows
                     if r["error"] is None and r["predicted"] != r["label"])
    return sorted(counts, key=lambda pair: (-counts[pair], pair))[:2]
