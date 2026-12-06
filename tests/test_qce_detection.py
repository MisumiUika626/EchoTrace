import httpx
import pytest

from echotrace.app import create_app
from echotrace.util import AppError


@pytest.mark.asyncio
async def test_current_qce_health_and_authenticated_system_info(tmp_path):
    def upstream(request):
        if request.url.path == '/health':
            return httpx.Response(200, json={'data': {'mode': 'plugin', 'online': True}})
        if request.url.path == '/api/system/info':
            return httpx.Response(200, json={'data': {'version': '6.3.2'}})
        return httpx.Response(404)

    state = create_app(tmp_path, qce_transport=httpx.MockTransport(upstream)).state
    result = await state.qce.detect()
    assert result['reachable'] is True
    assert result['version'] == '6.3.2'


@pytest.mark.asyncio
async def test_current_qce_auth_failure_is_not_reported_as_unreachable(tmp_path):
    def upstream(request):
        if request.url.path == '/health':
            return httpx.Response(200, json={'data': {'mode': 'plugin', 'online': True}})
        return httpx.Response(401)

    state = create_app(tmp_path, qce_transport=httpx.MockTransport(upstream)).state
    result = await state.qce.detect()
    assert result['reachable'] is True
    assert result['token_required'] is True


@pytest.mark.asyncio
async def test_legacy_qce_fallback_only_on_missing_current_health(tmp_path):
    def upstream(request):
        if request.url.path == '/health':
            return httpx.Response(404)
        return httpx.Response(200, json={'data': {'version': 'legacy', 'mode': 'plugin'}})

    state = create_app(tmp_path, qce_transport=httpx.MockTransport(upstream)).state
    result = await state.qce.detect()
    assert result['reachable'] is True
    assert result['version'] == 'legacy'


@pytest.mark.asyncio
async def test_export_http_error_reports_safe_operation_and_status(tmp_path):
    state = create_app(tmp_path, qce_transport=httpx.MockTransport(
        lambda request: httpx.Response(400, text='private response body')
    )).state
    with pytest.raises(AppError) as error:
        await state.qce.request('POST', '/api/messages/roaming/export')
    assert '创建导出任务' in error.value.message
    assert '400' in error.value.message
    assert 'private response body' not in error.value.message


@pytest.mark.asyncio
async def test_qce_error_code_is_reported_without_response_message(tmp_path):
    state = create_app(tmp_path, qce_transport=httpx.MockTransport(
        lambda request: httpx.Response(400, json={'error': {'code': 'INVALID_TIME_RANGE', 'message': 'private response body'}})
    )).state
    with pytest.raises(AppError) as error:
        await state.qce.request('POST', '/api/messages/roaming/export')
    assert 'INVALID_TIME_RANGE' in error.value.message
    assert 'private response body' not in error.value.message
