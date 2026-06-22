from unittest.mock import patch

from hermes_cli.kernel_dispatch import complete_thinker_dispatch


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
