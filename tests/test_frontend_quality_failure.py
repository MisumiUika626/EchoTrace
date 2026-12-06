from pathlib import Path


ROOT = Path(__file__).parents[1]


def test_jobs_page_renders_structured_quality_failures_with_localized_heading():
    page = (ROOT / "web/src/WorkspacePages.tsx").read_text(encoding="utf-8")
    locale = (ROOT / "web/src/zh-CN.ts").read_text(encoding="utf-8")

    assert "job.result?.quality_failures" in page
    assert "model-coverage" in page
    assert "job.result?.nuwa?.checkpoints" in page
    assert "qualityFailures" in page
    assert "qualityFailures: '未通过原因'" in locale
