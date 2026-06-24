"""Standalone interrupt demo for Hermes gateway + kernel scheduling.

This script demonstrates:
1. user sends the first message
2. gateway dispatches run_1
3. user sends a second message before run_1 finishes
4. gateway interrupts run_1 and dispatches run_2
5. only the second message gets a final answer

The demo uses:
- the real gateway interrupt path
- an in-memory kernel API
- a controllable fake agent instead of a real model
"""

from __future__ import annotations

import asyncio
import argparse
import logging
import os
import sys
import tempfile
import threading
import time
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

KERNEL_ROOT = Path(os.environ.get("ASK_KERNEL_ROOT", "C:/program1/agent-state-kernel"))
if str(KERNEL_ROOT) not in sys.path:
    sys.path.insert(0, str(KERNEL_ROOT))

import gateway.run as gateway_run
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.base import BasePlatformAdapter, MessageEvent, MessageType, SendResult
from gateway.session import SessionSource, build_session_key

from src.api import server as kernel_api_server
from src.kernel.engine import KernelEngine
from src.kms import KmsManager
from src.stores.sqlite_store import SqliteStore


logging.getLogger("src.kms.model").setLevel(logging.ERROR)


def print_table(title: str, headers: list[str], rows: list[list[str]]) -> None:
    print(title, flush=True)
    print("| " + " | ".join(headers) + " |", flush=True)
    print("| " + " | ".join("---" for _ in headers) + " |", flush=True)
    for row in rows:
        print("| " + " | ".join(str(cell).replace("\n", " ") for cell in row) + " |", flush=True)


class TimingRecorder:
    def __init__(self, enabled: bool, *, clock=time.perf_counter):
        self.enabled = enabled
        self._clock = clock
        self._start = clock()
        self._last = self._start
        self._rows: list[tuple[str, float, float]] = []
        self._seen_labels: set[str] = set()

    def mark(self, label: str) -> None:
        if not self.enabled:
            return
        now = self._clock()
        self._rows.append((label, now - self._last, now - self._start))
        self._last = now

    def mark_once(self, label: str) -> None:
        if label in self._seen_labels:
            return
        self._seen_labels.add(label)
        self.mark(label)

    def start_span(self) -> float:
        return self._clock()

    def end_span(self, label: str, started_at: float) -> None:
        if not self.enabled:
            return
        now = self._clock()
        self._rows.append((label, now - started_at, now - self._start))
        self._last = now

    def add_remote_timings(self, prefix: str, timings) -> None:
        if not self.enabled or not isinstance(timings, list):
            return
        for item in timings:
            if not isinstance(item, dict):
                continue
            step = str(item.get("step") or "").strip()
            if not step:
                continue
            self._rows.append(
                (
                    f"{prefix}.{step}",
                    float(item.get("duration_s") or 0.0),
                    float(item.get("total_s") or 0.0),
                )
            )

    def rows(self) -> list[list[str]]:
        return [
            [label, f"{delta:.3f}", f"{total:.3f}"]
            for label, delta, total in self._rows
        ]

    def print(self) -> None:
        if self.enabled:
            print_table("TIMING_TABLE:", ["step", "delta_s", "total_s"], self.rows())


def validate_kernel_glossary_answer(text: str) -> None:
    lowered = text.lower()
    wrong_terms = ("kernel memory system", "kms judge", "kms as judge")
    if any(term in lowered for term in wrong_terms):
        raise AssertionError(f"KMS/Kernel glossary drifted into wrong term: {text[:240]}")

    has_kernel_role = "kernel" in lowered and (
        "状态内核" in text
        or "状态存储引擎" in text
        or "底层状态引擎" in text
        or "底层状态" in text
        or "事件日志" in text
        or "state kernel" in lowered
        or "state engine" in lowered
    )
    has_kms_role = "kms" in lowered and (
        "管理调度" in text
        or "编排管理" in text
        or "任务路由" in text
        or "中断与恢复" in text
        or "中断/恢复" in text
        or "Thinker 生命周期" in text
        or "management layer" in lowered
        or "orchestration" in lowered
        or "task routing" in lowered
    )
    if not has_kernel_role or not has_kms_role:
        raise AssertionError(f"KMS/Kernel glossary answer missing expected roles: {text[:240]}")


def _is_interrupt_notice(text: str) -> bool:
    lowered = text.lower()
    return text.strip().startswith("⚡") or "interrupting current task" in lowered


def _clean_stream_chunk(text: str) -> str:
    return text.replace("▉", "").strip()


def collect_assistant_final(sent_texts: list[str], *, real_model: bool) -> str:
    final = next((text for text in sent_texts if "FINAL:" in text), "")
    if final:
        return _clean_stream_chunk(final)
    if not real_model:
        return ""
    chunks = [
        _clean_stream_chunk(text)
        for text in sent_texts
        if not _is_interrupt_notice(text)
    ]
    return "".join(chunk for chunk in chunks if chunk).strip()


def install_timed_ai_agent(timer: TimingRecorder, run_agent_module):
    original_ai_agent = run_agent_module.AIAgent
    counter = {"value": 0}

    class TimedAIAgent(original_ai_agent):
        def __init__(self, *args, **kwargs):
            counter["value"] += 1
            label = f"gateway.ai_agent_init_{counter['value']}"
            timer.mark_once(f"{label}.started")
            started_at = timer.start_span()
            try:
                super().__init__(*args, **kwargs)
            finally:
                timer.end_span(label, started_at)

    run_agent_module.AIAgent = TimedAIAgent
    return original_ai_agent


def install_agent_init_timing_hook(timer: TimingRecorder, agent_init_module):
    counts: dict[str, int] = {}

    def _hook(label: str) -> None:
        counts[label] = counts.get(label, 0) + 1
        timer.mark(f"gateway.{label}_{counts[label]}")

    return agent_init_module.set_init_timing_hook(_hook)


def install_model_tools_timing_hook(timer: TimingRecorder, model_tools_module):
    counts: dict[str, int] = {}

    def _hook(label: str) -> None:
        counts[label] = counts.get(label, 0) + 1
        timer.mark(f"gateway.{label}_{counts[label]}")

    return model_tools_module.set_tool_timing_hook(_hook)


class KernelRoutingAsyncClient:
    """Route demo Kernel calls to ASGI while preserving real external HTTP calls."""

    def __init__(
        self,
        *,
        kernel_transport,
        real_async_client,
        timeout=5.0,
        **kwargs,
    ):
        self._kernel_base_url = "http://kernel.test"
        self._kernel_client = real_async_client(
            transport=kernel_transport,
            base_url=self._kernel_base_url,
            timeout=timeout,
        )
        self._real_async_client = real_async_client
        self._real_client = None
        self._real_timeout = timeout
        self._real_kwargs = kwargs

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        await self.aclose()
        return False

    async def aclose(self):
        await self._kernel_client.aclose()
        if self._real_client is not None:
            await self._real_client.aclose()

    def _get_real_client(self):
        if self._real_client is None:
            self._real_client = self._real_async_client(
                timeout=self._real_timeout,
                **self._real_kwargs,
            )
        return self._real_client

    def _client_for_url(self, url):
        text = str(url)
        if text.startswith(self._kernel_base_url) or text.startswith("/"):
            return self._kernel_client
        return self._get_real_client()

    async def post(self, url, *args, **kwargs):
        return await self._client_for_url(url).post(url, *args, **kwargs)

    async def delete(self, url, *args, **kwargs):
        return await self._client_for_url(url).delete(url, *args, **kwargs)

    async def get(self, url, *args, **kwargs):
        return await self._client_for_url(url).get(url, *args, **kwargs)


class DemoAgent:
    def __init__(self, **kwargs):
        self.model = kwargs.get("model", "demo-model")
        self.provider = kwargs.get("provider", "demo-provider")
        self.base_url = kwargs.get("base_url", "")
        self.api_key = kwargs.get("api_key", "")
        self.api_mode = kwargs.get("api_mode", "chat_completions")
        self.session_id = kwargs.get("session_id", "session-live")
        self.tools = []
        self._interrupted = False
        self._interrupt_message = None
        self.session_prompt_tokens = 0
        self.session_completion_tokens = 0
        self.session_total_tokens = 0
        self.context_compressor = SimpleNamespace(last_prompt_tokens=0, context_length=0)

    @property
    def is_interrupted(self) -> bool:
        return self._interrupted

    def interrupt(self, message=None):
        self._interrupted = True
        self._interrupt_message = message

    def get_activity_summary(self):
        return {
            "api_call_count": 1,
            "max_iterations": 1,
            "current_tool": "demo_wait",
            "last_activity_ts": time.time(),
            "last_activity_desc": "demo_wait",
            "seconds_since_activity": 0.0,
        }

    def run_conversation(self, user_message, conversation_history=None, task_id=None, persist_user_message=None):
        message_text = user_message
        if isinstance(user_message, list):
            parts = []
            for item in user_message:
                if isinstance(item, dict) and item.get("type") == "text":
                    parts.append(str(item.get("text") or ""))
            message_text = "\n".join(parts).strip()

        if "first long task" in str(message_text):
            for _ in range(60):
                if self._interrupted:
                    return {
                        "final_response": "",
                        "messages": [{"role": "user", "content": str(message_text)}],
                        "api_calls": 1,
                        "completed": False,
                        "interrupted": True,
                        "interrupt_message": self._interrupt_message or "Operation interrupted.",
                        "error": "",
                    }
                time.sleep(0.05)

        final = f"FINAL:{message_text}"
        return {
            "final_response": final,
            "messages": [
                {"role": "user", "content": str(message_text)},
                {"role": "assistant", "content": final},
            ],
            "api_calls": 1,
            "completed": True,
            "interrupted": False,
            "error": "",
        }


class CaptureAdapter(BasePlatformAdapter):
    def __init__(self):
        super().__init__(PlatformConfig(enabled=True, token="***"), Platform.TELEGRAM)
        self.sent: list[dict] = []
        self._busy_text_mode = ""

    async def connect(self):
        return True

    async def disconnect(self):
        return None

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        self.sent.append(
            {
                "chat_id": chat_id,
                "content": content,
                "reply_to": reply_to,
                "metadata": metadata,
            }
        )
        return SendResult(success=True, message_id=f"sent-{len(self.sent)}")

    async def send_typing(self, chat_id, metadata=None):
        return None

    async def stop_typing(self, chat_id):
        return None

    async def get_chat_info(self, chat_id):
        return {"id": chat_id}


def make_source() -> SessionSource:
    return SessionSource(
        platform=Platform.TELEGRAM,
        chat_id="demo-chat",
        chat_type="dm",
        user_id="demo-user",
    )


def make_event(text: str, message_id: str) -> MessageEvent:
    return MessageEvent(
        text=text,
        message_type=MessageType.TEXT,
        source=make_source(),
        message_id=message_id,
    )


def make_runner(adapter: CaptureAdapter):
    async def _noop(*args, **kwargs):
        return None

    async def _collect(*args, **kwargs):
        return []

    runner = object.__new__(gateway_run.GatewayRunner)
    runner.adapters = {Platform.TELEGRAM: adapter}
    runner.config = GatewayConfig(
        platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, token="***")},
    )
    runner.config.thread_sessions_per_user = False
    runner.config.group_sessions_per_user = False
    runner.config.stt_enabled = False
    runner.config.streaming = None
    runner._running = True
    runner._shutdown_event = asyncio.Event()
    runner._running_agents = {}
    runner._running_agents_ts = {}
    runner._pending_messages = {}
    runner._pending_approvals = {}
    runner._pending_model_notes = {}
    runner._pending_skills_reload_notes = {}
    runner._background_tasks = set()
    runner._session_run_generation = {}
    runner._busy_input_mode = "interrupt"
    runner._busy_text_mode = "interrupt"
    runner._busy_ack_ts = {}
    runner._kernel_session_ids = {}
    runner._kernel_active_run_ids = {}
    runner._kernel_active_dispatch_ids = {}
    runner._session_model_overrides = {}
    runner._provider_routing = {}
    runner._fallback_model = None
    runner._service_tier = None
    runner._session_db = None
    runner._voice_mode = {}
    runner._reasoning_config = None
    runner._prefill_messages = []
    runner._ephemeral_system_prompt = ""
    runner._last_resolved_model = {}
    runner._agent_cache = {}
    runner._agent_cache_lock = threading.Lock()
    runner._queued_events = {}
    runner._update_prompt_pending = {}
    runner._draining = False
    runner._show_reasoning = False
    runner._session_sources = {}
    runner._session_sources_max = 512
    runner.hooks = SimpleNamespace(
        emit=_noop,
        emit_collect=_collect,
        loaded_hooks=False,
    )
    runner._is_user_authorized = lambda _source: True
    runner._set_session_env = lambda _context: None
    runner._should_send_voice_reply = lambda *_args, **_kwargs: False
    runner._send_voice_reply = AsyncMock(return_value=None)
    runner._deliver_platform_notice = AsyncMock(return_value=None)
    runner._capture_gateway_honcho_if_configured = lambda *args, **kwargs: None
    runner._emit_gateway_run_progress = AsyncMock(return_value=None)
    runner._get_or_create_gateway_honcho = lambda session_key: (None, None)
    runner._clear_session_boundary_security_state = lambda *_args, **_kwargs: None
    runner._evict_cached_agent = lambda *_args, **_kwargs: None
    runner._set_session_reasoning_override = lambda *_args, **_kwargs: None
    runner._load_kernel_url = lambda: "http://kernel.test"
    runner._load_restart_drain_timeout = lambda: 30.0
    runner._queue_or_replace_pending_event = gateway_run.GatewayRunner._queue_or_replace_pending_event.__get__(
        runner, gateway_run.GatewayRunner
    )
    runner._session_key_for_source = gateway_run.GatewayRunner._session_key_for_source.__get__(
        runner, gateway_run.GatewayRunner
    )
    runner._handle_active_session_busy_message = gateway_run.GatewayRunner._handle_active_session_busy_message.__get__(
        runner, gateway_run.GatewayRunner
    )
    runner._handle_message = gateway_run.GatewayRunner._handle_message.__get__(
        runner, gateway_run.GatewayRunner
    )
    runner._handle_message_with_agent = gateway_run.GatewayRunner._handle_message_with_agent.__get__(
        runner, gateway_run.GatewayRunner
    )
    runner._run_agent = gateway_run.GatewayRunner._run_agent.__get__(
        runner, gateway_run.GatewayRunner
    )
    runner._dispatch_kernel_user_message = gateway_run.GatewayRunner._dispatch_kernel_user_message.__get__(
        runner, gateway_run.GatewayRunner
    )
    runner._submit_kernel_event = gateway_run.GatewayRunner._submit_kernel_event.__get__(
        runner, gateway_run.GatewayRunner
    )
    runner._submit_kernel_run_result = gateway_run.GatewayRunner._submit_kernel_run_result.__get__(
        runner, gateway_run.GatewayRunner
    )
    runner._submit_kernel_task_terminal_event = gateway_run.GatewayRunner._submit_kernel_task_terminal_event.__get__(
        runner, gateway_run.GatewayRunner
    )
    runner._complete_kernel_run = gateway_run.GatewayRunner._complete_kernel_run.__get__(
        runner, gateway_run.GatewayRunner
    )

    source = make_source()
    session_key = build_session_key(source)
    session_entry = SimpleNamespace(
        session_key=session_key,
        session_id="runtime-session-live",
        created_at=1,
        updated_at=1,
        platform=Platform.TELEGRAM,
        chat_type="dm",
        total_tokens=0,
        last_prompt_tokens=0,
        was_auto_reset=False,
        is_fresh_reset=False,
        auto_reset_reason=None,
        reset_had_activity=False,
        resume_pending=False,
        resume_reason=None,
    )

    runner.session_store = SimpleNamespace(
        _entries={session_key: session_entry},
        get_or_create_session=lambda _source: session_entry,
        load_transcript=lambda _session_id: [],
        append_to_transcript=lambda *args, **kwargs: None,
        rewrite_transcript=lambda *args, **kwargs: None,
        update_session=lambda *args, **kwargs: None,
        has_any_sessions=lambda: True,
        clear_resume_pending=lambda *args, **kwargs: None,
        reset_session=lambda _session_key: session_entry,
        _save=lambda: None,
    )
    return runner


async def build_kernel_engine():
    store = SqliteStore(":memory:")
    await store.connect()
    return store, KernelEngine(store)


async def wait_for_first_turn_ready(
    runner,
    event: MessageEvent,
    session_key: str,
    *,
    timeout: float = 10.0,
) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        dispatch = getattr(event, "_kernel_dispatch", {})
        running_agent = runner._running_agents.get(session_key)
        if (
            dispatch.get("action") == "start_new_task"
            and dispatch.get("kernel_session_id")
            and dispatch.get("run_id")
            and running_agent
            and running_agent is not gateway_run._AGENT_PENDING_SENTINEL
        ):
            return dispatch
        await asyncio.sleep(0.05)
    return getattr(event, "_kernel_dispatch", {})


async def probe_first_turn_gateway_state(
    timer: TimingRecorder,
    runner,
    event: MessageEvent,
    session_key: str,
    *,
    poll_interval: float = 0.05,
    timeout: float = 120.0,
) -> None:
    if not timer.enabled:
        return
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        dispatch = getattr(event, "_kernel_dispatch", {})
        if isinstance(dispatch, dict):
            action = str(dispatch.get("action") or "").strip()
            if action:
                timer.mark_once(f"gateway.first_turn.dispatch.{action}")
            if dispatch.get("thinker_dispatch_id"):
                timer.mark_once("gateway.first_turn.dispatch_id_seen")

        running_agent = getattr(runner, "_running_agents", {}).get(session_key)
        if running_agent is gateway_run._AGENT_PENDING_SENTINEL:
            timer.mark_once("gateway.first_turn.pending_sentinel_seen")
        elif running_agent:
            timer.mark_once("gateway.first_turn.agent_promoted")
            return
        await asyncio.sleep(poll_interval)


async def main(real_model: bool = False, scenario: str = "interrupt", timing: bool = False):
    timer = TimingRecorder(timing)
    previous_run_agent = None
    previous_store = kernel_api_server._store
    previous_engine = kernel_api_server._engine
    previous_kms_manager = kernel_api_server._kms_manager
    store = None
    temp_home = None
    original_tools_config = None
    previous_deepseek_api_key = None
    previous_stage_deepseek_api_keys = None
    original_gateway_values = None
    original_httpx_async_client = httpx.AsyncClient
    first_probe_task = None
    timed_run_agent_module = None
    original_ai_agent_cls = None
    timed_agent_init_module = None
    previous_agent_init_hook = None
    timed_model_tools_module = None
    previous_model_tools_hook = None
    try:
        if real_model:
            import run_agent as real_run_agent_module
            if timing:
                import agent.agent_init as real_agent_init_module
                import model_tools as real_model_tools_module
                timed_agent_init_module = real_agent_init_module
                previous_agent_init_hook = install_agent_init_timing_hook(
                    timer,
                    real_agent_init_module,
                )
                timed_model_tools_module = real_model_tools_module
                previous_model_tools_hook = install_model_tools_timing_hook(
                    timer,
                    real_model_tools_module,
                )
                timed_run_agent_module = real_run_agent_module
                original_ai_agent_cls = install_timed_ai_agent(
                    timer,
                    real_run_agent_module,
                )
        else:
            fake_run_agent = types.ModuleType("run_agent")
            fake_run_agent.AIAgent = DemoAgent
            previous_run_agent = sys.modules.get("run_agent")
            sys.modules["run_agent"] = fake_run_agent

            import hermes_cli.tools_config as tools_config
            from src.kms import pipeline as kms_pipeline
            from src.kms.pipeline_stages import normalize as kms_normalize

            original_tools_config = tools_config._get_platform_tools
            previous_deepseek_api_key = kms_pipeline.DEEPSEEK_API_KEY
            previous_stage_deepseek_api_keys = {
                "normalize": kms_normalize.DEEPSEEK_API_KEY,
            }
            original_gateway_values = {
                "_hermes_home": getattr(gateway_run, "_hermes_home", None),
                "_env_path": getattr(gateway_run, "_env_path", None),
                "load_dotenv": getattr(gateway_run, "load_dotenv", None),
                "_load_gateway_config": getattr(gateway_run, "_load_gateway_config", None),
                "_load_gateway_runtime_config": getattr(gateway_run, "_load_gateway_runtime_config", None),
                "_resolve_gateway_model": getattr(gateway_run, "_resolve_gateway_model", None),
                "_resolve_runtime_agent_kwargs": getattr(gateway_run, "_resolve_runtime_agent_kwargs", None),
                "AsyncClient": gateway_run.httpx.AsyncClient,
            }

            temp_home = tempfile.TemporaryDirectory(prefix="hermes-interrupt-demo-")
            temp_home_path = Path(temp_home.name)
            os.environ["HERMES_TELEGRAM_HOME_CHANNEL"] = "demo-home"

            gateway_run._hermes_home = temp_home_path
            gateway_run._env_path = temp_home_path / ".env"
            gateway_run.load_dotenv = lambda *args, **kwargs: None
            gateway_run._load_gateway_config = lambda: {"onboarding": {"seen": {"busy_input_prompt": True}}}
            gateway_run._load_gateway_runtime_config = lambda: {}
            gateway_run._resolve_gateway_model = lambda config=None: "demo-model"
            gateway_run._resolve_runtime_agent_kwargs = lambda: {
                "provider": "demo",
                "api_mode": "chat_completions",
                "base_url": "https://demo.invalid/v1",
                "api_key": "***",
            }
            tools_config._get_platform_tools = lambda user_config, platform_key: {"core"}
            kms_pipeline.DEEPSEEK_API_KEY = ""
            kms_normalize.DEEPSEEK_API_KEY = ""

        store, engine = await build_kernel_engine()
        kernel_api_server._store = store
        kernel_api_server._engine = engine
        kernel_api_server._kms_manager = KmsManager(
            store,
            engine,
            enable_llm_router=False,
            enable_llm_intent=False,
        )

        transport = httpx.ASGITransport(app=kernel_api_server.app)
        real_async_client = original_httpx_async_client

        class DemoAsyncClient(KernelRoutingAsyncClient):
            def __init__(self, timeout=5.0, **kwargs):
                super().__init__(
                    kernel_transport=transport,
                    real_async_client=real_async_client,
                    timeout=timeout,
                    **kwargs,
                )

        httpx.AsyncClient = DemoAsyncClient
        gateway_run.httpx.AsyncClient = DemoAsyncClient

        adapter = CaptureAdapter()
        runner = make_runner(adapter)
        runner._kernel_debug_timings = timing
        if timing:
            dispatch_counter = 0
            original_dispatch_kernel_user_message = runner._dispatch_kernel_user_message

            async def timed_dispatch_kernel_user_message(*args, **kwargs):
                nonlocal dispatch_counter
                dispatch_counter += 1
                label = f"kms_dispatch_{dispatch_counter}"
                timer.mark_once(f"{label}.started")
                started_at = timer.start_span()
                event = args[0] if args else None
                existing_dispatch = getattr(event, "_kernel_dispatch", None)
                had_cached_dispatch = isinstance(existing_dispatch, dict) and bool(existing_dispatch)
                result = None
                try:
                    result = await original_dispatch_kernel_user_message(*args, **kwargs)
                    return result
                finally:
                    timer.end_span(label, started_at)
                    if isinstance(result, dict) and not had_cached_dispatch:
                        timer.add_remote_timings(label, result.get("debug_timings"))

            agent_run_counter = 0
            original_run_agent = runner._run_agent

            async def timed_run_agent(*args, **kwargs):
                nonlocal agent_run_counter
                agent_run_counter += 1
                label = f"agent_run_{agent_run_counter}"
                timer.mark_once(f"{label}.started")
                started_at = timer.start_span()
                try:
                    return await original_run_agent(*args, **kwargs)
                finally:
                    timer.end_span(label, started_at)

            handle_message_counter = 0
            original_handle_message = runner._handle_message

            async def timed_handle_message(*args, **kwargs):
                nonlocal handle_message_counter
                handle_message_counter += 1
                label = f"gateway.handle_message_{handle_message_counter}"
                timer.mark_once(f"{label}.started")
                started_at = timer.start_span()
                try:
                    return await original_handle_message(*args, **kwargs)
                finally:
                    timer.end_span(label, started_at)

            busy_counter = 0
            original_busy_handler = runner._handle_active_session_busy_message

            async def timed_busy_handler(*args, **kwargs):
                nonlocal busy_counter
                busy_counter += 1
                label = f"gateway.busy_handler_{busy_counter}"
                timer.mark_once(f"{label}.started")
                started_at = timer.start_span()
                try:
                    return await original_busy_handler(*args, **kwargs)
                finally:
                    timer.end_span(label, started_at)

            handle_with_agent_counter = 0
            original_handle_message_with_agent = runner._handle_message_with_agent

            async def timed_handle_message_with_agent(*args, **kwargs):
                nonlocal handle_with_agent_counter
                handle_with_agent_counter += 1
                label = f"gateway.handle_message_with_agent_{handle_with_agent_counter}"
                timer.mark_once(f"{label}.started")
                started_at = timer.start_span()
                try:
                    return await original_handle_message_with_agent(*args, **kwargs)
                finally:
                    timer.end_span(label, started_at)

            runner._handle_message = timed_handle_message
            runner._handle_active_session_busy_message = timed_busy_handler
            runner._handle_message_with_agent = timed_handle_message_with_agent
            runner._dispatch_kernel_user_message = timed_dispatch_kernel_user_message
            runner._run_agent = timed_run_agent

        if real_model:
            runner._reasoning_config = None
            runner._load_reasoning_config = lambda *args, **kwargs: None
            runner._resolve_session_reasoning_config = lambda *args, **kwargs: None
        adapter.set_message_handler(runner._handle_message)
        adapter.set_busy_session_handler(runner._handle_active_session_busy_message)
        timer.mark("setup_ready")

        if real_model:
            first_text = (
                "请先调用终端工具执行 `sleep 15`，"
                "工具完成前不要解释也不要给最终答案；"
                "工具完成后再用一句话总结当前目录下 agent-state-kernel 的职责。"
            )
            second_text = (
                "现在停止并忽略上一个 sleep 任务，不要再执行任何工具，"
                "直接回答：KMS 和 Kernel 的职责差异是什么？"
            )
            second_delay = 1.5
        else:
            first_text = "first long task"
            second_text = "interrupt and answer only this"
            second_delay = 0.0

        if scenario == "kernel-status":
            second_text = "current status"
            second_delay = 0.0 if not real_model else 1.5

        first = make_event(first_text, "msg-1")
        second = make_event(second_text, "msg-2")
        session_key = build_session_key(first.source)
        if timing:
            first_probe_task = asyncio.create_task(
                probe_first_turn_gateway_state(
                    timer,
                    runner,
                    first,
                    session_key,
                    timeout=75.0 if real_model else 10.0,
                )
            )

        print("USER#1:", first.text, flush=True)
        await adapter.handle_message(first)
        timer.mark("user1_enqueued")
        first_dispatch = await wait_for_first_turn_ready(
            runner,
            first,
            session_key,
            timeout=75.0 if real_model else 10.0,
        )
        if first_probe_task is not None:
            await asyncio.wait({first_probe_task}, timeout=0.1)
        timer.mark("first_dispatch_ready")
        print(
            "KERNEL_AFTER_USER#1:",
            {
                "action": first_dispatch.get("action"),
                "session_id": first_dispatch.get("kernel_session_id"),
                "run_id": first_dispatch.get("run_id"),
                "dispatch_id": first_dispatch.get("thinker_dispatch_id"),
            },
            flush=True,
        )
        if first_dispatch.get("action") != "start_new_task":
            raise AssertionError(
                "first turn did not reach KMS start_new_task before the interrupt step"
            )

        if second_delay:
            await asyncio.sleep(second_delay)
            timer.mark("second_delay")

        print("USER#2:", second.text, flush=True)
        await adapter.handle_message(second)
        timer.mark("user2_handled")

        second_dispatch = getattr(second, "_kernel_dispatch", {})
        print(
            "KERNEL_AFTER_USER#2:",
            {
                "action": second_dispatch.get("action"),
                "session_id": second_dispatch.get("kernel_session_id"),
                "run_id": second_dispatch.get("run_id"),
                "dispatch_id": second_dispatch.get("thinker_dispatch_id"),
            },
            flush=True,
        )

        kernel_session_id = runner._kernel_session_ids.get(session_key, "")
        if kernel_session_id:
            thinker_mid = await engine.get_thinker_view(kernel_session_id)
            timer.mark("mid_thinker_view_loaded")
            print("ACTIVE_RUN_DURING_SECOND_TURN:", thinker_mid["cancellation"]["active_run_id"], flush=True)
            if scenario == "kernel-status":
                dispatches_mid = await store.list_thinker_dispatches(kernel_session_id=kernel_session_id)
                sent_mid = [item["content"] for item in adapter.sent if isinstance(item.get("content"), str)]
                print("ASSISTANT_OUTPUTS_AFTER_STATUS_QUERY:", flush=True)
                for idx, text in enumerate(sent_mid, start=1):
                    print(f"  [{idx}] {text}", flush=True)
                print(
                    "DISPATCHES_AFTER_STATUS_QUERY:",
                    [(item.dispatch_id, item.run_id, item.status.value) for item in dispatches_mid],
                    flush=True,
                )

        deadline = time.monotonic() + (120.0 if real_model else 60.0)
        while time.monotonic() < deadline:
            pending = adapter._session_tasks.get(session_key)
            active = session_key in adapter._active_sessions
            if not active and (pending is None or pending.done()):
                thinker_now = await engine.get_thinker_view(kernel_session_id)
                dispatches_now = await store.list_thinker_dispatches(
                    kernel_session_id=kernel_session_id,
                )
                refs_now = await store.list_task_conversation_refs(
                    kernel_session_id=kernel_session_id,
                )
                has_final_ref = any(
                    ref.role == "assistant" and ref.message_ref_id
                    for ref in refs_now
                )
                if all(
                    item.status.value not in {"pending", "claimed", "running"}
                    for item in dispatches_now
                ) and thinker_now["cancellation"]["active_run_id"] == "" and (
                    has_final_ref or scenario == "kernel-status"
                ):
                    break
            await asyncio.sleep(0.1)
        timer.mark("runs_finished")

        sent_texts = [item["content"] for item in adapter.sent if isinstance(item.get("content"), str)]
        print("ASSISTANT_OUTPUTS:", flush=True)
        for idx, text in enumerate(sent_texts, start=1):
            print(f"  [{idx}] {text}", flush=True)

        thinker = await engine.get_thinker_view(kernel_session_id)
        dispatches = await store.list_thinker_dispatches(kernel_session_id=kernel_session_id)
        conversation_refs = await store.list_task_conversation_refs(
            kernel_session_id=kernel_session_id,
        )
        timer.mark("final_views_loaded")
        print("RUNNER_ACTIVE_RUN_MAP:", dict(runner._kernel_active_run_ids), flush=True)
        print("KERNEL_SESSION:", kernel_session_id, flush=True)
        print("ACTIVE_RUN_AFTER_DONE:", thinker["cancellation"]["active_run_id"], flush=True)
        print("THINKER_DISPATCHES:", flush=True)
        for item in dispatches:
            print(
                f"  {item.dispatch_id} run={item.run_id} status={item.status.value} "
                f"claimed_by={item.claimed_by}",
                flush=True,
            )
        print("TASK_CONVERSATION_REFS:", flush=True)
        for ref in conversation_refs:
            print(
                f"  {ref.role} source={ref.source} message_ref_id={ref.message_ref_id} "
                f"summary={ref.text_summary[:80]}",
                flush=True,
            )

        dispatch_by_run = {item.run_id: item for item in dispatches}
        first_dispatch_row = dispatch_by_run.get(first_dispatch.get("run_id", ""))
        second_dispatch_row = dispatch_by_run.get(second_dispatch.get("run_id", ""))
        assistant_message_refs = [
            ref for ref in conversation_refs
            if ref.role == "assistant" and ref.message_ref_id
        ]
        if not assistant_message_refs:
            raise AssertionError("assistant final reply message_ref_id was not recorded")
        if scenario == "kernel-status":
            status_reply = next(
                (
                    text
                    for text in sent_texts
                    if "thinker is still working" in text or "current task" in text
                ),
                "",
            )
            original_final = next((text for text in sent_texts if "FINAL:first long task" in text), "")
            print_table(
                "SMOKE_RESULT_TABLE:",
                ["step", "actor", "visible content / action", "run_id", "dispatch_id", "status"],
                [
                    ["1", "user", first.text, "", "", "sent"],
                    [
                        "2",
                        "KMS",
                        first_dispatch.get("action", ""),
                        first_dispatch.get("run_id", ""),
                        first_dispatch.get("thinker_dispatch_id", ""),
                        first_dispatch_row.status.value if first_dispatch_row else "",
                    ],
                    ["3", "user", second.text, "", "", "sent while first run active"],
                    [
                        "4",
                        "KMS",
                        second_dispatch.get("action", ""),
                        second_dispatch.get("run_id", ""),
                        second_dispatch.get("thinker_dispatch_id", ""),
                        "no new dispatch",
                    ],
                    ["5", "assistant", status_reply, first_dispatch.get("run_id", ""), "", "kernel direct reply"],
                    ["6", "assistant", original_final, first_dispatch.get("run_id", ""), "", "original task final"],
                    ["7", "kernel", "active_run cleared", "", "", thinker["cancellation"]["active_run_id"] or "empty"],
                ],
            )
        else:
            assistant_ack = next(
                (text for text in sent_texts if _is_interrupt_notice(text)),
                "",
            )
            assistant_final = collect_assistant_final(sent_texts, real_model=real_model)
            if real_model:
                validate_kernel_glossary_answer(assistant_final)
                print("ARCHITECTURE_GLOSSARY_CHECK: passed", flush=True)
            print_table(
                "SMOKE_RESULT_TABLE:",
                ["step", "actor", "visible content / action", "run_id", "dispatch_id", "status"],
                [
                    ["1", "user", first.text, "", "", "sent"],
                    [
                        "2",
                        "KMS",
                        first_dispatch.get("action", ""),
                        first_dispatch.get("run_id", ""),
                        first_dispatch.get("thinker_dispatch_id", ""),
                        first_dispatch_row.status.value if first_dispatch_row else "",
                    ],
                    ["3", "user", second.text, "", "", "sent while first run active"],
                    [
                        "4",
                        "KMS",
                        second_dispatch.get("action", ""),
                        second_dispatch.get("run_id", ""),
                        second_dispatch.get("thinker_dispatch_id", ""),
                        second_dispatch_row.status.value if second_dispatch_row else "",
                    ],
                    ["5", "assistant", assistant_ack, first_dispatch.get("run_id", ""), "", "interrupt notice"],
                    ["6", "assistant", assistant_final, second_dispatch.get("run_id", ""), "", "final reply"],
                    ["7", "kernel", "active_run cleared", "", "", thinker["cancellation"]["active_run_id"] or "empty"],
                ],
            )
        timer.print()
    finally:
        if first_probe_task is not None and not first_probe_task.done():
            first_probe_task.cancel()
        if timed_agent_init_module is not None:
            timed_agent_init_module.set_init_timing_hook(previous_agent_init_hook)
        if timed_model_tools_module is not None:
            timed_model_tools_module.set_tool_timing_hook(previous_model_tools_hook)
        if timed_run_agent_module is not None and original_ai_agent_cls is not None:
            timed_run_agent_module.AIAgent = original_ai_agent_cls
        if previous_run_agent is not None:
            sys.modules["run_agent"] = previous_run_agent
        elif not real_model:
            sys.modules.pop("run_agent", None)

        if original_tools_config is not None:
            import hermes_cli.tools_config as tools_config
            tools_config._get_platform_tools = original_tools_config
        kernel_api_server._store = previous_store
        kernel_api_server._engine = previous_engine
        kernel_api_server._kms_manager = previous_kms_manager
        if previous_deepseek_api_key is not None:
            from src.kms import pipeline as kms_pipeline
            kms_pipeline.DEEPSEEK_API_KEY = previous_deepseek_api_key
        if previous_stage_deepseek_api_keys is not None:
            from src.kms.pipeline_stages import normalize as kms_normalize

            kms_normalize.DEEPSEEK_API_KEY = previous_stage_deepseek_api_keys["normalize"]

        httpx.AsyncClient = original_httpx_async_client
        if original_gateway_values is not None:
            gateway_run._hermes_home = original_gateway_values["_hermes_home"]
            gateway_run._env_path = original_gateway_values["_env_path"]
            gateway_run.load_dotenv = original_gateway_values["load_dotenv"]
            gateway_run._load_gateway_config = original_gateway_values["_load_gateway_config"]
            gateway_run._load_gateway_runtime_config = original_gateway_values["_load_gateway_runtime_config"]
            gateway_run._resolve_gateway_model = original_gateway_values["_resolve_gateway_model"]
            gateway_run._resolve_runtime_agent_kwargs = original_gateway_values["_resolve_runtime_agent_kwargs"]
            gateway_run.httpx.AsyncClient = original_gateway_values["AsyncClient"]

        if store is not None:
            await store.close()
        if temp_home is not None:
            temp_home.cleanup()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--real-model",
        action="store_true",
        help="Use the real Hermes model/provider config instead of the demo agent.",
    )
    parser.add_argument(
        "--scenario",
        choices=["interrupt", "kernel-status"],
        default="interrupt",
        help="Smoke scenario to run.",
    )
    parser.add_argument(
        "--timing",
        action="store_true",
        help="Print per-stage timing for the smoke run.",
    )
    args = parser.parse_args()
    asyncio.run(main(real_model=args.real_model, scenario=args.scenario, timing=args.timing))
