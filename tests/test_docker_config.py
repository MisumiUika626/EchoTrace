import pytest

from echotrace.config import loopback_url
from echotrace.util import AppError


def test_qce_docker_host_is_allowed_only_in_container(monkeypatch):
    url = "http://host.docker.internal:40653"
    monkeypatch.delenv("ECHOTRACE_DOCKER", raising=False)
    with pytest.raises(AppError):
        loopback_url(url)
    monkeypatch.setenv("ECHOTRACE_DOCKER", "1")
    assert loopback_url(url) == url
    with pytest.raises(AppError):
        loopback_url("http://example.com:40653")
