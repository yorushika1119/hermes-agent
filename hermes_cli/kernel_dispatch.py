from __future__ import annotations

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
