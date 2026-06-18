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
) -> dict[str, Any] | None:
    kernel_url = _base_url(kernel_url)
    if not kernel_url or not dispatch_id:
        return None
    async with httpx.AsyncClient(timeout=5.0) as client:
        resp = await client.post(
            f"{kernel_url}/kms/thinker/dispatches/{dispatch_id}/complete",
            json={"session_status": session_status},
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
) -> dict[str, Any] | None:
    kernel_url = _base_url(kernel_url)
    if not kernel_url or not dispatch_id:
        return None
    resp = httpx.post(
        f"{kernel_url}/kms/thinker/dispatches/{dispatch_id}/complete",
        json={"session_status": session_status},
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
