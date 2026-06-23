from __future__ import annotations

import uuid
from typing import Any

import httpx


def _base_url(kernel_url: str) -> str:
    return str(kernel_url or "").strip().rstrip("/")


def _claim_payload(
    *,
    dispatch_id: str,
    thinker_id: str,
    kernel_session_id: str = "",
    task_id: str = "",
) -> dict[str, str]:
    return {
        "dispatch_id": dispatch_id,
        "thinker_id": thinker_id,
        "kernel_session_id": kernel_session_id,
        "task_id": task_id,
    }


def _complete_payload(
    *,
    session_status: str,
    response_summary: str = "",
    runtime_refs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {"session_status": session_status}
    if response_summary:
        payload["response_summary"] = response_summary
    if runtime_refs:
        payload["runtime_refs"] = runtime_refs
    return payload


def _runtime_event_payload(
    *,
    session_id: str,
    request_type: str,
    payload: dict[str, Any] | None = None,
    component: str = "thinker",
    run_id: str = "",
    intent_version: int = 0,
    runtime_refs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "session_id": session_id,
        "component": component,
        "request_type": request_type,
        "payload": payload or {},
        "run_id": run_id,
        "intent_version": intent_version,
        "runtime_refs": runtime_refs or {},
    }


async def async_submit_runtime_event(
    kernel_url: str,
    *,
    session_id: str,
    request_type: str,
    payload: dict[str, Any] | None = None,
    component: str = "thinker",
    run_id: str = "",
    intent_version: int = 0,
    runtime_refs: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    kernel_url = _base_url(kernel_url)
    if not kernel_url or not session_id or not request_type:
        return None
    async with httpx.AsyncClient(timeout=5.0) as client:
        resp = await client.post(
            f"{kernel_url}/kms/request",
            json=_runtime_event_payload(
                session_id=session_id,
                component=component,
                request_type=request_type,
                payload=payload,
                run_id=run_id,
                intent_version=intent_version,
                runtime_refs=runtime_refs,
            ),
        )
    if resp.status_code == 400:
        detail = ""
        try:
            detail = str(resp.json().get("detail") or "")
        except Exception:
            detail = resp.text
        if "Stale thinker run" in detail:
            return None
    resp.raise_for_status()
    data = resp.json()
    return data if isinstance(data, dict) else None


async def async_submit_tool_started(
    kernel_url: str,
    *,
    session_id: str,
    step_id: str = "",
    tool: str,
    input_summary: str = "",
    action_id: str = "",
    run_id: str = "",
    intent_version: int = 0,
    runtime_refs: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    refs = runtime_refs or {}
    resolved_action_id = action_id or str(refs.get("tool_call_id") or "") or f"act_{uuid.uuid4().hex[:8]}"
    return await async_submit_runtime_event(
        kernel_url,
        session_id=session_id,
        request_type="ToolStarted",
        payload={
            "action_id": resolved_action_id,
            "step_id": step_id,
            "tool": tool,
            "input_summary": input_summary,
            "runtime_refs": refs,
        },
        run_id=run_id,
        intent_version=intent_version,
        runtime_refs=refs,
    )


async def async_submit_tool_completed(
    kernel_url: str,
    *,
    session_id: str,
    action_id: str,
    step_id: str = "",
    output_summary: str = "",
    output_ref: str = "",
    run_id: str = "",
    intent_version: int = 0,
    runtime_refs: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    refs = runtime_refs or {}
    return await async_submit_runtime_event(
        kernel_url,
        session_id=session_id,
        request_type="ToolCompleted",
        payload={
            "action_id": action_id,
            "step_id": step_id,
            "output_summary": output_summary,
            "output_ref": output_ref,
            "runtime_refs": refs,
        },
        run_id=run_id,
        intent_version=intent_version,
        runtime_refs=refs,
    )


async def async_submit_tool_failed(
    kernel_url: str,
    *,
    session_id: str,
    action_id: str,
    step_id: str = "",
    tool: str = "",
    error: str,
    run_id: str = "",
    intent_version: int = 0,
    runtime_refs: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    refs = runtime_refs or {}
    return await async_submit_runtime_event(
        kernel_url,
        session_id=session_id,
        request_type="ToolFailed",
        payload={
            "action_id": action_id,
            "step_id": step_id,
            "tool": tool,
            "error": error,
            "runtime_refs": refs,
        },
        run_id=run_id,
        intent_version=intent_version,
        runtime_refs=refs,
    )


async def async_submit_action_blocked(
    kernel_url: str,
    *,
    session_id: str,
    action_id: str = "",
    step_id: str = "",
    tool: str = "",
    reason: str,
    run_id: str = "",
    intent_version: int = 0,
    runtime_refs: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    refs = runtime_refs or {}
    resolved_action_id = action_id or str(refs.get("tool_call_id") or "") or f"act_{uuid.uuid4().hex[:8]}"
    return await async_submit_runtime_event(
        kernel_url,
        session_id=session_id,
        request_type="ActionBlocked",
        payload={
            "action_id": resolved_action_id,
            "step_id": step_id,
            "tool": tool,
            "reason": reason,
            "runtime_refs": refs,
        },
        run_id=run_id,
        intent_version=intent_version,
        runtime_refs=refs,
    )


async def async_claim_thinker_dispatch(
    kernel_url: str,
    *,
    dispatch_id: str,
    thinker_id: str,
    kernel_session_id: str = "",
    task_id: str = "",
) -> dict[str, Any] | None:
    kernel_url = _base_url(kernel_url)
    if not kernel_url or not dispatch_id:
        return None
    async with httpx.AsyncClient(timeout=5.0) as client:
        resp = await client.post(
            f"{kernel_url}/kms/thinker/dispatches/claim",
            json=_claim_payload(
                dispatch_id=dispatch_id,
                thinker_id=thinker_id,
                kernel_session_id=kernel_session_id,
                task_id=task_id,
            ),
        )
    resp.raise_for_status()
    data = resp.json()
    dispatch = data.get("dispatch") if isinstance(data, dict) else None
    return dispatch if isinstance(dispatch, dict) else None


async def async_heartbeat_thinker_dispatch(
    kernel_url: str,
    *,
    dispatch_id: str,
) -> dict[str, Any] | None:
    kernel_url = _base_url(kernel_url)
    if not kernel_url or not dispatch_id:
        return None
    async with httpx.AsyncClient(timeout=5.0) as client:
        resp = await client.post(
            f"{kernel_url}/kms/thinker/dispatches/{dispatch_id}/heartbeat",
        )
    resp.raise_for_status()
    data = resp.json()
    return data if isinstance(data, dict) else None


async def async_complete_thinker_dispatch(
    kernel_url: str,
    *,
    dispatch_id: str,
    session_status: str = "running",
    response_summary: str = "",
    runtime_refs: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    kernel_url = _base_url(kernel_url)
    if not kernel_url or not dispatch_id:
        return None
    async with httpx.AsyncClient(timeout=5.0) as client:
        resp = await client.post(
            f"{kernel_url}/kms/thinker/dispatches/{dispatch_id}/complete",
            json=_complete_payload(
                session_status=session_status,
                response_summary=response_summary,
                runtime_refs=runtime_refs,
            ),
        )
    if resp.status_code == 409:
        return None
    resp.raise_for_status()
    data = resp.json()
    return data if isinstance(data, dict) else None


async def async_fail_thinker_dispatch(
    kernel_url: str,
    *,
    dispatch_id: str,
    error: str = "",
    session_status: str = "running",
) -> dict[str, Any] | None:
    kernel_url = _base_url(kernel_url)
    if not kernel_url or not dispatch_id:
        return None
    async with httpx.AsyncClient(timeout=5.0) as client:
        resp = await client.post(
            f"{kernel_url}/kms/thinker/dispatches/{dispatch_id}/fail",
            json={"error": error, "session_status": session_status},
        )
    if resp.status_code == 409:
        return None
    resp.raise_for_status()
    data = resp.json()
    return data if isinstance(data, dict) else None


async def async_record_conversation_ref(
    kernel_url: str,
    *,
    user_session_id: str = "",
    kernel_session_id: str = "",
    task_id: str = "",
    run_id: str = "",
    role: str = "assistant",
    source: str = "hermes_reply",
    message_ref_id: str = "",
    text_summary: str = "",
    runtime_refs: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    kernel_url = _base_url(kernel_url)
    if not kernel_url or not (message_ref_id or text_summary):
        return None
    async with httpx.AsyncClient(timeout=5.0) as client:
        resp = await client.post(
            f"{kernel_url}/kms/conversation-refs",
            json={
                "user_session_id": user_session_id,
                "kernel_session_id": kernel_session_id,
                "task_id": task_id,
                "run_id": run_id,
                "role": role,
                "source": source,
                "message_ref_id": message_ref_id,
                "text_summary": text_summary,
                "runtime_refs": runtime_refs or {},
                "metadata": metadata or {},
            },
        )
    resp.raise_for_status()
    data = resp.json()
    return data if isinstance(data, dict) else None


def claim_thinker_dispatch(
    kernel_url: str,
    *,
    dispatch_id: str,
    thinker_id: str,
    kernel_session_id: str = "",
    task_id: str = "",
) -> dict[str, Any] | None:
    kernel_url = _base_url(kernel_url)
    if not kernel_url or not dispatch_id:
        return None
    resp = httpx.post(
        f"{kernel_url}/kms/thinker/dispatches/claim",
        json=_claim_payload(
            dispatch_id=dispatch_id,
            thinker_id=thinker_id,
            kernel_session_id=kernel_session_id,
            task_id=task_id,
        ),
        timeout=5.0,
    )
    resp.raise_for_status()
    data = resp.json()
    dispatch = data.get("dispatch") if isinstance(data, dict) else None
    return dispatch if isinstance(dispatch, dict) else None


def heartbeat_thinker_dispatch(
    kernel_url: str,
    *,
    dispatch_id: str,
) -> dict[str, Any] | None:
    kernel_url = _base_url(kernel_url)
    if not kernel_url or not dispatch_id:
        return None
    resp = httpx.post(
        f"{kernel_url}/kms/thinker/dispatches/{dispatch_id}/heartbeat",
        timeout=5.0,
    )
    resp.raise_for_status()
    data = resp.json()
    return data if isinstance(data, dict) else None


def complete_thinker_dispatch(
    kernel_url: str,
    *,
    dispatch_id: str,
    session_status: str = "running",
    response_summary: str = "",
    runtime_refs: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    kernel_url = _base_url(kernel_url)
    if not kernel_url or not dispatch_id:
        return None
    resp = httpx.post(
        f"{kernel_url}/kms/thinker/dispatches/{dispatch_id}/complete",
        json=_complete_payload(
            session_status=session_status,
            response_summary=response_summary,
            runtime_refs=runtime_refs,
        ),
        timeout=5.0,
    )
    if resp.status_code == 409:
        return None
    resp.raise_for_status()
    data = resp.json()
    return data if isinstance(data, dict) else None


def fail_thinker_dispatch(
    kernel_url: str,
    *,
    dispatch_id: str,
    error: str = "",
    session_status: str = "running",
) -> dict[str, Any] | None:
    kernel_url = _base_url(kernel_url)
    if not kernel_url or not dispatch_id:
        return None
    resp = httpx.post(
        f"{kernel_url}/kms/thinker/dispatches/{dispatch_id}/fail",
        json={"error": error, "session_status": session_status},
        timeout=5.0,
    )
    if resp.status_code == 409:
        return None
    resp.raise_for_status()
    data = resp.json()
    return data if isinstance(data, dict) else None


def submit_action_blocked(
    kernel_url: str,
    *,
    session_id: str,
    action_id: str = "",
    step_id: str = "",
    tool: str = "",
    reason: str,
    run_id: str = "",
    intent_version: int = 0,
    runtime_refs: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    kernel_url = _base_url(kernel_url)
    if not kernel_url or not session_id:
        return None
    refs = runtime_refs or {}
    resolved_action_id = action_id or str(refs.get("tool_call_id") or "") or f"act_{uuid.uuid4().hex[:8]}"
    resp = httpx.post(
        f"{kernel_url}/kms/request",
        json=_runtime_event_payload(
            session_id=session_id,
            request_type="ActionBlocked",
            payload={
                "action_id": resolved_action_id,
                "step_id": step_id,
                "tool": tool,
                "reason": reason,
                "runtime_refs": refs,
            },
            run_id=run_id,
            intent_version=intent_version,
            runtime_refs=refs,
        ),
        timeout=5.0,
    )
    if resp.status_code == 400:
        detail = ""
        try:
            detail = str(resp.json().get("detail") or "")
        except Exception:
            detail = resp.text
        if "Stale thinker run" in detail:
            return None
    resp.raise_for_status()
    data = resp.json()
    return data if isinstance(data, dict) else None
