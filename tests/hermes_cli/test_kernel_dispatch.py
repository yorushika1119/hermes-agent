from unittest.mock import patch

import pytest

from hermes_cli.kernel_dispatch import (
    async_record_conversation_ref,
    complete_thinker_dispatch,
)


class _Response:
    status_code = 200

    def raise_for_status(self):
        return None

    def json(self):
        return {"dispatch_id": "td_1", "status": "completed"}


def test_complete_thinker_dispatch_sends_summary_and_runtime_refs():
    captured = {}

    def _post(url, *, json, timeout):
        captured["url"] = url
        captured["json"] = json
        captured["timeout"] = timeout
        return _Response()

    with patch("hermes_cli.kernel_dispatch.httpx.post", side_effect=_post):
        result = complete_thinker_dispatch(
            "http://kernel.local/",
            dispatch_id="td_1",
            session_status="running",
            response_summary="final answer",
            runtime_refs={"runtime_session_id": "runtime_1"},
        )

    assert result == {"dispatch_id": "td_1", "status": "completed"}
    assert captured == {
        "url": "http://kernel.local/kms/thinker/dispatches/td_1/complete",
        "json": {
            "session_status": "running",
            "response_summary": "final answer",
            "runtime_refs": {"runtime_session_id": "runtime_1"},
        },
        "timeout": 5.0,
    }


@pytest.mark.asyncio
async def test_async_record_conversation_ref_sends_message_ref_payload():
    captured = {}

    class _AsyncClient:
        def __init__(self, *, timeout):
            captured["timeout"] = timeout

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return None

        async def post(self, url, *, json):
            captured["url"] = url
            captured["json"] = json
            return _Response()

    with patch("hermes_cli.kernel_dispatch.httpx.AsyncClient", _AsyncClient):
        result = await async_record_conversation_ref(
            "http://kernel.local/",
            user_session_id="us_1",
            kernel_session_id="ks_1",
            task_id="task_1",
            run_id="run_1",
            source="gateway_final_reply",
            message_ref_id="reply_1",
            text_summary="final answer",
            runtime_refs={"message_id": "reply_1"},
            metadata={"thinker_dispatch_id": "td_1"},
        )

    assert result == {"dispatch_id": "td_1", "status": "completed"}
    assert captured == {
        "timeout": 5.0,
        "url": "http://kernel.local/kms/conversation-refs",
        "json": {
            "user_session_id": "us_1",
            "kernel_session_id": "ks_1",
            "task_id": "task_1",
            "run_id": "run_1",
            "role": "assistant",
            "source": "gateway_final_reply",
            "message_ref_id": "reply_1",
            "text_summary": "final answer",
            "runtime_refs": {"message_id": "reply_1"},
            "metadata": {"thinker_dispatch_id": "td_1"},
        },
    }
