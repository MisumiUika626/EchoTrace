from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass


@dataclass
class UsageCollector:
    calls: int = 0
    reported_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0

    def snapshot(self):
        actual = self.reported_calls == self.calls
        return {
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens if actual else None,
            "completion_tokens": self.completion_tokens if actual else None,
            "actual": actual,
        }


_current_usage = ContextVar("echotrace_llm_usage", default=None)


@contextmanager
def collect_usage():
    collector = UsageCollector()
    token = _current_usage.set(collector)
    try:
        yield collector
    finally:
        _current_usage.reset(token)


def record_cloud_call():
    collector = _current_usage.get()
    if collector is not None:
        collector.calls += 1


def record_provider_usage(usage):
    collector = _current_usage.get()
    if collector is None or not isinstance(usage, dict):
        return
    prompt = usage.get("prompt_tokens")
    completion = usage.get("completion_tokens")
    if (isinstance(prompt, int) and not isinstance(prompt, bool) and prompt >= 0
            and isinstance(completion, int) and not isinstance(completion, bool) and completion >= 0):
        collector.reported_calls += 1
        collector.prompt_tokens += prompt
        collector.completion_tokens += completion
