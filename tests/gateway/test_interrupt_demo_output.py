"""Demo-style interrupt smoke test with visible output.

Scenario:
1. User sends task #1.
2. Agent starts working on a long task.
3. User sends task #2 while task #1 is still running.
4. Task #1 is interrupted and does not produce a final reply.
5. Only task #2 produces a final reply.
"""

from __future__ import annotations

import asyncio
import sys
import threading
import time
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

import gateway.run as gateway_run
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.base import BasePlatformAdapter, MessageEvent, MessageType, SendResult
from gateway.session import SessionSource, build_session_key
from scripts.live_interrupt_demo import (
    KernelRoutingAsyncClient,
    TimingRecorder,
    install_agent_init_timing_hook,
    install_model_tools_timing_hook,
    collect_assistant_final,
    install_timed_ai_agent,
    probe_first_turn_gateway_state,
    validate_kernel_glossary_answer,
)


KERNEL_ROOT = Path("C:/program1/agent-state-kernel")
if str(KERNEL_ROOT) not in sys.path:
    sys.path.insert(0, str(KERNEL_ROOT))

from src.api import server as kernel_api_server
from src.kernel.engine import KernelEngine
from src.kms import KmsManager
from src.stores.sqlite_store import SqliteStore


def test_kernel_glossary_answer_validator_accepts_expected_roles():
    validate_kernel_glossary_answer(
        "Kernel 是状态内核，负责事件日志、状态表、reducer 和 views。"
        "KMS 是管理调度层，负责任务路由、打断恢复和 thinker dispatch。"
    )


def test_kernel_glossary_answer_validator_accepts_equivalent_chinese_roles():
    validate_kernel_glossary_answer(
        "**Kernel** 是底层状态存储引擎，负责事件日志、任务状态表、reducers 和 views。"
        "**KMS** 是 Kernel 之上的编排管理层，负责用户消息分发、任务路由和中断恢复。"
    )


def test_kernel_glossary_answer_validator_accepts_role_evidence():
    validate_kernel_glossary_answer(
        "**Kernel** 是底层状态引擎，负责存储事件日志、任务状态表和视图。"
        "**KMS** 是 Kernel 之上的管理层，负责用户消息分发、任务路由、中断与恢复协调。"
    )


def test_kernel_glossary_answer_validator_rejects_wrong_kms_definition():
    with pytest.raises(AssertionError):
        validate_kernel_glossary_answer(
            "KMS means Kernel Memory System and acts as a KMS judge."
        )


def test_collect_assistant_final_reassembles_real_model_stream_chunks():
    final = collect_assistant_final(
        [
            "⚡ Interrupting current task (iteration 0/150). I'll respond shortly.",
            "## K ▉",
            "MS vs Kernel roles\n\nKernel is the state engine and stores the event log.",
            "KMS is the management layer for task routing, interrupt/resume, and notification.",
        ],
        real_model=True,
    )

    assert "KMS vs Kernel" in final
    assert "Interrupting current task" not in final
    validate_kernel_glossary_answer(final)


def test_timing_recorder_records_delta_and_total_seconds():
    values = iter([10.0, 10.25, 11.0, 11.5, 12.0])
    timer = TimingRecorder(True, clock=lambda: next(values))

    timer.mark("first")
    timer.mark("second")
    started_at = timer.start_span()
    timer.end_span("span", started_at)

    assert timer.rows() == [
        ["first", "0.250", "0.250"],
        ["second", "0.750", "1.000"],
        ["span", "0.500", "2.000"],
    ]


def test_timing_recorder_adds_prefixed_remote_timings():
    timer = TimingRecorder(True, clock=lambda: 1.0)

    timer.add_remote_timings(
        "kms_dispatch_1",
        [
            {"step": "prepare", "duration_s": 1.25, "total_s": 1.25},
            {"step": "execute", "duration_s": 2.5, "total_s": 3.75},
        ],
    )

    assert timer.rows() == [
        ["kms_dispatch_1.prepare", "1.250", "1.250"],
        ["kms_dispatch_1.execute", "2.500", "3.750"],
    ]


def test_timing_recorder_mark_once_skips_duplicate_labels():
    values = iter([10.0, 10.25, 10.5])
    timer = TimingRecorder(True, clock=lambda: next(values))

    timer.mark_once("same")
    timer.mark_once("same")

    assert timer.rows() == [["same", "0.250", "0.250"]]


def test_install_timed_ai_agent_records_constructor_span():
    values = iter([10.0, 10.1, 10.2, 10.6])
    timer = TimingRecorder(True, clock=lambda: next(values))

    class _OriginalAgent:
        def __init__(self, value):
            self.value = value

    module = SimpleNamespace(AIAgent=_OriginalAgent)

    original = install_timed_ai_agent(timer, module)
    agent = module.AIAgent("demo")

    assert original is _OriginalAgent
    assert isinstance(agent, _OriginalAgent)
    assert agent.value == "demo"
    assert timer.rows() == [
        ["gateway.ai_agent_init_1.started", "0.100", "0.100"],
        ["gateway.ai_agent_init_1", "0.400", "0.600"],
    ]


def test_install_agent_init_timing_hook_prefixes_counted_labels():
    values = iter([1.0, 1.2, 1.5, 2.0])
    timer = TimingRecorder(True, clock=lambda: next(values))
    state = {"hook": "previous"}

    def _set_hook(hook):
        previous = state["hook"]
        state["hook"] = hook
        return previous

    module = SimpleNamespace(set_init_timing_hook=_set_hook)

    previous = install_agent_init_timing_hook(timer, module)
    state["hook"]("agent_init.start")
    state["hook"]("agent_init.start")

    assert previous == "previous"
    assert timer.rows() == [
        ["gateway.agent_init.start_1", "0.200", "0.200"],
        ["gateway.agent_init.start_2", "0.300", "0.500"],
    ]


def test_install_model_tools_timing_hook_prefixes_counted_labels():
    values = iter([1.0, 1.2, 1.5, 2.0])
    timer = TimingRecorder(True, clock=lambda: next(values))
    state = {"hook": "previous"}

    def _set_hook(hook):
        previous = state["hook"]
        state["hook"] = hook
        return previous

    module = SimpleNamespace(set_tool_timing_hook=_set_hook)

    previous = install_model_tools_timing_hook(timer, module)
    state["hook"]("model_tools.compute.start")
    state["hook"]("model_tools.compute.start")

    assert previous == "previous"
    assert timer.rows() == [
        ["gateway.model_tools.compute.start_1", "0.200", "0.200"],
        ["gateway.model_tools.compute.start_2", "0.300", "0.500"],
    ]


@pytest.mark.asyncio
async def test_probe_first_turn_gateway_state_records_gateway_milestones():
    timer = TimingRecorder(True)
    event = SimpleNamespace(_kernel_dispatch={})
    session_key = "session-demo"
    runner = SimpleNamespace(_running_agents={})

    task = asyncio.create_task(
        probe_first_turn_gateway_state(
            timer,
            runner,
            event,
            session_key,
            poll_interval=0.001,
            timeout=0.2,
        )
    )
    await asyncio.sleep(0.005)
    runner._running_agents[session_key] = gateway_run._AGENT_PENDING_SENTINEL
    await asyncio.sleep(0.005)
    event._kernel_dispatch = {
        "action": "start_new_task",
        "thinker_dispatch_id": "td-demo",
    }
    await asyncio.sleep(0.005)
    runner._running_agents[session_key] = object()
    await task

    labels = [row[0] for row in timer.rows()]
    assert "gateway.first_turn.pending_sentinel_seen" in labels
    assert "gateway.first_turn.dispatch.start_new_task" in labels
    assert "gateway.first_turn.dispatch_id_seen" in labels
    assert "gateway.first_turn.agent_promoted" in labels


@pytest.mark.asyncio
async def test_kernel_routing_async_client_keeps_external_model_calls_real():
    class _FakeClient:
        instances = []

        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.calls = []
            type(self).instances.append(self)

        async def post(self, url, *args, **kwargs):
            self.calls.append(("post", str(url)))
            return SimpleNamespace(status_code=200)

        async def delete(self, url, *args, **kwargs):
            self.calls.append(("delete", str(url)))
            return SimpleNamespace(status_code=200)

        async def get(self, url, *args, **kwargs):
            self.calls.append(("get", str(url)))
            return SimpleNamespace(status_code=200)

        async def aclose(self):
            self.calls.append(("close", ""))

    client = KernelRoutingAsyncClient(
        kernel_transport="kernel-transport",
        real_async_client=_FakeClient,
        timeout=5.0,
    )

    await client.post("http://kernel.test/kms/request")
    assert len(_FakeClient.instances) == 1

    await client.post("https://api.deepseek.com/v1/chat/completions")
    await client.aclose()

    kernel_client, real_client = _FakeClient.instances
    assert kernel_client.kwargs["transport"] == "kernel-transport"
    assert ("post", "http://kernel.test/kms/request") in kernel_client.calls
    assert ("post", "https://api.deepseek.com/v1/chat/completions") in real_client.calls


class _DemoAgent:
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


class _CaptureAdapter(BasePlatformAdapter):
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


def _install_fake_agent(monkeypatch):
    fake_run_agent = types.ModuleType("run_agent")
    fake_run_agent.AIAgent = _DemoAgent
    monkeypatch.setitem(sys.modules, "run_agent", fake_run_agent)


def _make_source() -> SessionSource:
    return SessionSource(
        platform=Platform.TELEGRAM,
        chat_id="demo-chat",
        chat_type="dm",
        user_id="demo-user",
    )


def _make_event(text: str, message_id: str) -> MessageEvent:
    return MessageEvent(
        text=text,
        message_type=MessageType.TEXT,
        source=_make_source(),
        message_id=message_id,
    )


def _make_runner(adapter: _CaptureAdapter):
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

    source = _make_source()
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


async def _build_kernel_engine():
    store = SqliteStore(":memory:")
    await store.connect()
    return store, KernelEngine(store)


async def _wait_for_first_turn_ready(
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


@pytest.mark.asyncio
async def test_interrupt_demo_only_second_turn_delivers_final_output(monkeypatch, tmp_path):
    _install_fake_agent(monkeypatch)

    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)
    monkeypatch.setattr(gateway_run, "_env_path", tmp_path / ".env")
    monkeypatch.setattr(gateway_run, "load_dotenv", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        gateway_run,
        "_load_gateway_config",
        lambda: {"onboarding": {"seen": {"busy_input_prompt": True}}},
    )
    monkeypatch.setattr(gateway_run, "_load_gateway_runtime_config", lambda: {})
    monkeypatch.setattr(gateway_run, "_resolve_gateway_model", lambda config=None: "demo-model")
    monkeypatch.setattr(
        gateway_run,
        "_resolve_runtime_agent_kwargs",
        lambda: {
            "provider": "demo",
            "api_mode": "chat_completions",
            "base_url": "https://demo.invalid/v1",
            "api_key": "***",
        },
    )

    import hermes_cli.tools_config as tools_config
    from src.kms import pipeline as kms_pipeline
    from src.kms.pipeline_stages import normalize as kms_normalize

    monkeypatch.setattr(tools_config, "_get_platform_tools", lambda user_config, platform_key: {"core"})
    monkeypatch.setattr(kms_pipeline, "DEEPSEEK_API_KEY", "")
    monkeypatch.setattr(kms_normalize, "DEEPSEEK_API_KEY", "")
    monkeypatch.setenv("HERMES_TELEGRAM_HOME_CHANNEL", "demo-home")

    store, engine = await _build_kernel_engine()
    previous_store = kernel_api_server._store
    previous_engine = kernel_api_server._engine
    previous_kms_manager = kernel_api_server._kms_manager
    kernel_api_server._store = store
    kernel_api_server._engine = engine
    kernel_api_server._kms_manager = KmsManager(
        store,
        engine,
        enable_llm_router=False,
        enable_llm_intent=False,
    )

    transport = httpx.ASGITransport(app=kernel_api_server.app)
    real_async_client = httpx.AsyncClient

    class _KernelClient:
        def __init__(self, timeout=5.0):
            self._client = real_async_client(
                transport=transport,
                base_url="http://kernel.test",
                timeout=timeout,
            )

        async def __aenter__(self):
            return self._client

        async def __aexit__(self, exc_type, exc, tb):
            await self._client.aclose()
            return False

    monkeypatch.setattr(gateway_run.httpx, "AsyncClient", _KernelClient)

    adapter = _CaptureAdapter()
    runner = _make_runner(adapter)
    adapter.set_message_handler(runner._handle_message)
    adapter.set_busy_session_handler(runner._handle_active_session_busy_message)

    first = _make_event("first long task", "msg-1")
    second = _make_event("interrupt and answer only this", "msg-2")
    session_key = build_session_key(first.source)

    try:
        print("USER#1:", first.text, flush=True)
        await adapter.handle_message(first)
        first_dispatch = await _wait_for_first_turn_ready(runner, first, session_key)
        print(
            "KERNEL_AFTER_USER#1:",
            {
                "action": first_dispatch.get("action"),
                "session_id": first_dispatch.get("kernel_session_id"),
                "run_id": first_dispatch.get("run_id"),
            },
            flush=True,
        )

        print("USER#2:", second.text, flush=True)
        await adapter.handle_message(second)
        second_dispatch = getattr(second, "_kernel_dispatch", {})
        print(
            "KERNEL_AFTER_USER#2:",
            {
                "action": second_dispatch.get("action"),
                "session_id": second_dispatch.get("kernel_session_id"),
                "run_id": second_dispatch.get("run_id"),
            },
            flush=True,
        )

        for _ in range(60):
            pending = adapter._session_tasks.get(session_key)
            active = session_key in adapter._active_sessions
            if not active and (pending is None or pending.done()):
                break
            await asyncio.sleep(0.1)

        sent_texts = [item["content"] for item in adapter.sent if isinstance(item.get("content"), str)]
        print("ASSISTANT_OUTPUTS:", flush=True)
        for idx, text in enumerate(sent_texts, start=1):
            print(f"  [{idx}] {text}", flush=True)

        kernel_session_id = runner._kernel_session_ids.get(session_key, "")
        thinker = await engine.get_thinker_view(kernel_session_id)
        print("RUNNER_ACTIVE_RUN_MAP:", dict(runner._kernel_active_run_ids), flush=True)
        print("KERNEL_SESSION:", kernel_session_id, flush=True)
        print("ACTIVE_RUN_AFTER_DONE:", thinker["cancellation"]["active_run_id"], flush=True)

        assert kernel_session_id
        assert first_dispatch.get("action") == "start_new_task"
        assert second_dispatch.get("action") == "interrupt_and_replan"
        assert first_dispatch.get("run_id")
        assert second_dispatch.get("run_id")
        assert first_dispatch.get("run_id") != second_dispatch.get("run_id")
        assert any("Interrupting" in text or "interrupt" in text.lower() for text in sent_texts)
        assert any("FINAL:interrupt and answer only this" in text for text in sent_texts)
        assert not any("FINAL:first long task" in text for text in sent_texts)
    finally:
        kernel_api_server._store = previous_store
        kernel_api_server._engine = previous_engine
        kernel_api_server._kms_manager = previous_kms_manager
        await store.close()


@pytest.mark.asyncio
async def test_kernel_status_query_replies_without_interrupting_running_turn(monkeypatch, tmp_path):
    _install_fake_agent(monkeypatch)

    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)
    monkeypatch.setattr(gateway_run, "_env_path", tmp_path / ".env")
    monkeypatch.setattr(gateway_run, "load_dotenv", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        gateway_run,
        "_load_gateway_config",
        lambda: {"onboarding": {"seen": {"busy_input_prompt": True}}},
    )
    monkeypatch.setattr(gateway_run, "_load_gateway_runtime_config", lambda: {})
    monkeypatch.setattr(gateway_run, "_resolve_gateway_model", lambda config=None: "demo-model")
    monkeypatch.setattr(
        gateway_run,
        "_resolve_runtime_agent_kwargs",
        lambda: {
            "provider": "demo",
            "api_mode": "chat_completions",
            "base_url": "https://demo.invalid/v1",
            "api_key": "***",
        },
    )

    import hermes_cli.tools_config as tools_config
    from src.kms import pipeline as kms_pipeline
    from src.kms.pipeline_stages import normalize as kms_normalize

    monkeypatch.setattr(tools_config, "_get_platform_tools", lambda user_config, platform_key: {"core"})
    monkeypatch.setattr(kms_pipeline, "DEEPSEEK_API_KEY", "")
    monkeypatch.setattr(kms_normalize, "DEEPSEEK_API_KEY", "")
    monkeypatch.setenv("HERMES_TELEGRAM_HOME_CHANNEL", "demo-home")

    store, engine = await _build_kernel_engine()
    previous_store = kernel_api_server._store
    previous_engine = kernel_api_server._engine
    previous_kms_manager = kernel_api_server._kms_manager
    kernel_api_server._store = store
    kernel_api_server._engine = engine
    kernel_api_server._kms_manager = KmsManager(
        store,
        engine,
        enable_llm_router=False,
        enable_llm_intent=False,
    )

    transport = httpx.ASGITransport(app=kernel_api_server.app)
    real_async_client = httpx.AsyncClient

    class _KernelClient:
        def __init__(self, timeout=5.0):
            self._client = real_async_client(
                transport=transport,
                base_url="http://kernel.test",
                timeout=timeout,
            )

        async def __aenter__(self):
            return self._client

        async def __aexit__(self, exc_type, exc, tb):
            await self._client.aclose()
            return False

    monkeypatch.setattr(gateway_run.httpx, "AsyncClient", _KernelClient)

    adapter = _CaptureAdapter()
    runner = _make_runner(adapter)
    adapter.set_message_handler(runner._handle_message)
    adapter.set_busy_session_handler(runner._handle_active_session_busy_message)

    first = _make_event("first long task", "msg-1")
    second = _make_event("current status", "msg-2")
    session_key = build_session_key(first.source)

    try:
        print("USER#1:", first.text, flush=True)
        await adapter.handle_message(first)
        first_dispatch = await _wait_for_first_turn_ready(runner, first, session_key)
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

        running_agent = runner._running_agents.get(session_key)
        assert running_agent
        assert running_agent is not gateway_run._AGENT_PENDING_SENTINEL

        print("USER#2:", second.text, flush=True)
        await adapter.handle_message(second)
        second_dispatch = getattr(second, "_kernel_dispatch", {})
        print(
            "KERNEL_AFTER_USER#2:",
            {
                "action": second_dispatch.get("action"),
                "session_id": second_dispatch.get("kernel_session_id"),
                "run_id": second_dispatch.get("run_id"),
                "dispatch_id": second_dispatch.get("thinker_dispatch_id"),
                "requires_thinker": second_dispatch.get("requires_thinker"),
            },
            flush=True,
        )

        sent_texts = [item["content"] for item in adapter.sent if isinstance(item.get("content"), str)]
        print("ASSISTANT_OUTPUTS_AFTER_STATUS_QUERY:", flush=True)
        for idx, text in enumerate(sent_texts, start=1):
            print(f"  [{idx}] {text}", flush=True)

        kernel_session_id = runner._kernel_session_ids.get(session_key, "")
        thinker_mid = await engine.get_thinker_view(kernel_session_id)
        dispatches_mid = await store.list_thinker_dispatches(kernel_session_id=kernel_session_id)
        print("ACTIVE_RUN_AFTER_STATUS_QUERY:", thinker_mid["cancellation"]["active_run_id"], flush=True)
        print(
            "DISPATCHES_AFTER_STATUS_QUERY:",
            [(item.dispatch_id, item.run_id, item.status.value) for item in dispatches_mid],
            flush=True,
        )

        assert first_dispatch.get("action") == "start_new_task"
        assert second_dispatch.get("action") == "respond_from_kernel"
        assert second_dispatch.get("requires_thinker") is False
        assert second_dispatch.get("run_id") == first_dispatch.get("run_id")
        assert not second_dispatch.get("thinker_dispatch_id")
        assert thinker_mid["cancellation"]["active_run_id"] == first_dispatch.get("run_id")
        assert len(dispatches_mid) == 1
        assert dispatches_mid[0].dispatch_id == first_dispatch.get("thinker_dispatch_id")
        assert not running_agent.is_interrupted
        assert any(
            "thinker is still working" in text or "等待任务开始" in text
            for text in sent_texts
        )
        assert not any("FINAL:current status" in text for text in sent_texts)

        for _ in range(60):
            pending = adapter._session_tasks.get(session_key)
            active = session_key in adapter._active_sessions
            if not active and (pending is None or pending.done()):
                break
            await asyncio.sleep(0.1)

        sent_texts = [item["content"] for item in adapter.sent if isinstance(item.get("content"), str)]
        thinker_done = await engine.get_thinker_view(kernel_session_id)
        dispatches_done = await store.list_thinker_dispatches(kernel_session_id=kernel_session_id)
        print("ASSISTANT_OUTPUTS_AFTER_ORIGINAL_DONE:", flush=True)
        for idx, text in enumerate(sent_texts, start=1):
            print(f"  [{idx}] {text}", flush=True)
        print("ACTIVE_RUN_AFTER_ORIGINAL_DONE:", thinker_done["cancellation"]["active_run_id"], flush=True)
        print(
            "DISPATCHES_AFTER_ORIGINAL_DONE:",
            [(item.dispatch_id, item.run_id, item.status.value) for item in dispatches_done],
            flush=True,
        )

        assert any("FINAL:first long task" in text for text in sent_texts)
        assert not any("FINAL:current status" in text for text in sent_texts)
        assert thinker_done["cancellation"]["active_run_id"] == ""
        assert len(dispatches_done) == 1
        assert dispatches_done[0].status.value == "completed"
    finally:
        kernel_api_server._store = previous_store
        kernel_api_server._engine = previous_engine
        kernel_api_server._kms_manager = previous_kms_manager
        await store.close()
