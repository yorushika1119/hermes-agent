from unittest.mock import patch

import pytest

from hermes_cli.kernel_dispatch import (
    async_submit_action_blocked,
    async_submit_runtime_event,
    async_submit_tool_completed,
    async_submit_tool_failed,
    async_submit_tool_started,
    async_record_conversation_ref,
    complete_thinker_dispatch,
    submit_action_blocked,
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


@pytest.mark.asyncio
async def test_async_submit_tool_events_use_kernel_request_payloads():
    captured = []

    class _AsyncClient:
        def __init__(self, *, timeout):
            self.timeout = timeout

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return None

        async def post(self, url, *, json):
            captured.append(
                {
                    "timeout": self.timeout,
                    "url": url,
                    "json": json,
                }
            )
            return _Response()

    with patch("hermes_cli.kernel_dispatch.httpx.AsyncClient", _AsyncClient):
        await async_submit_tool_started(
            "http://kernel.local/",
            session_id="ask_1",
            run_id="run_1",
            intent_version=3,
            action_id="act_1",
            step_id="step_1",
            tool="shell",
            input_summary="run command",
            runtime_refs={"tool_call_id": "call_1"},
        )
        await async_submit_tool_completed(
            "http://kernel.local/",
            session_id="ask_1",
            run_id="run_1",
            intent_version=3,
            action_id="act_1",
            step_id="step_1",
            output_summary="done",
            output_ref="result_1",
            runtime_refs={"tool_result_ref": "result_1"},
        )
        await async_submit_tool_failed(
            "http://kernel.local/",
            session_id="ask_1",
            run_id="run_1",
            intent_version=3,
            action_id="act_2",
            step_id="step_2",
            tool="shell",
            error="boom",
            runtime_refs={"tool_call_id": "call_2"},
        )
        await async_submit_action_blocked(
            "http://kernel.local/",
            session_id="ask_1",
            run_id="run_1",
            intent_version=3,
            action_id="act_3",
            step_id="step_3",
            tool="shell",
            reason="interrupted by user",
            runtime_refs={"tool_call_id": "call_3"},
        )

    assert [item["json"]["request_type"] for item in captured] == [
        "ToolStarted",
        "ToolCompleted",
        "ToolFailed",
        "ActionBlocked",
    ]
    assert captured[0] == {
        "timeout": 5.0,
        "url": "http://kernel.local/kms/request",
        "json": {
            "session_id": "ask_1",
            "component": "thinker",
            "request_type": "ToolStarted",
            "payload": {
                "action_id": "act_1",
                "step_id": "step_1",
                "tool": "shell",
                "input_summary": "run command",
                "runtime_refs": {"tool_call_id": "call_1"},
            },
            "run_id": "run_1",
            "intent_version": 3,
            "runtime_refs": {"tool_call_id": "call_1"},
        },
    }
    assert captured[1]["json"]["payload"]["output_ref"] == "result_1"
    assert captured[2]["json"]["payload"]["error"] == "boom"
    assert captured[3]["json"]["payload"]["reason"] == "interrupted by user"


def test_submit_action_blocked_sends_kernel_request_payload():
    captured = {}

    def _post(url, *, json, timeout):
        captured["url"] = url
        captured["json"] = json
        captured["timeout"] = timeout
        return _Response()

    with patch("hermes_cli.kernel_dispatch.httpx.post", side_effect=_post):
        result = submit_action_blocked(
            "http://kernel.local/",
            session_id="ask_1",
            run_id="run_1",
            intent_version=3,
            action_id="act_3",
            step_id="step_3",
            tool="shell",
            reason="interrupted by user",
            runtime_refs={"tool_call_id": "call_3"},
        )

    assert result == {"dispatch_id": "td_1", "status": "completed"}
    assert captured == {
        "url": "http://kernel.local/kms/request",
        "json": {
            "session_id": "ask_1",
            "component": "thinker",
            "request_type": "ActionBlocked",
            "payload": {
                "action_id": "act_3",
                "step_id": "step_3",
                "tool": "shell",
                "reason": "interrupted by user",
                "runtime_refs": {"tool_call_id": "call_3"},
            },
            "run_id": "run_1",
            "intent_version": 3,
            "runtime_refs": {"tool_call_id": "call_3"},
        },
        "timeout": 5.0,
    }


@pytest.mark.asyncio
async def test_async_submit_runtime_event_returns_none_for_stale_run():
    captured = {}

    class _StaleResponse:
        status_code = 400
        text = "bad request"

        def json(self):
            return {"detail": "Stale thinker run: submitted run-old, active is run-new"}

        def raise_for_status(self):
            raise AssertionError("stale run should not raise")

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
            return _StaleResponse()

    with patch("hermes_cli.kernel_dispatch.httpx.AsyncClient", _AsyncClient):
        result = await async_submit_runtime_event(
            "http://kernel.local/",
            session_id="ks_1",
            request_type="RawResultAvailable",
            payload={"status": "interrupted"},
            run_id="run-old",
        )

    assert result is None
    assert captured["url"] == "http://kernel.local/kms/request"
    assert captured["json"]["run_id"] == "run-old"
