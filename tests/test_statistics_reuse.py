"""Exact-scope statistics reuse for fictional distillation."""
from echotrace.distill.pipeline import statistics_for_range


async def test_only_exact_full_interval_reuses_completed_statistics():
    full = {"first_ts": 100, "last_ts": 200, "total": 3, "anchors": {"trust": {"score": 20}}}
    calculated = []

    async def calculate(start, end):
        calculated.append((start, end))
        return {"total": 2, "anchors": {"trust": {"score": 10}}}

    assert await statistics_for_range(full, 100, 200, calculate) is full
    assert await statistics_for_range(full, 101, 200, calculate) == {
        "total": 2, "anchors": {"trust": {"score": 10}},
    }
    assert calculated == [(101, 200)]
