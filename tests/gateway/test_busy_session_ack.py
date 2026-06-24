"""Tests for busy-session acknowledgment when user sends messages during active agent runs.

Verifies that users get an immediate status response instead of total silence
when the agent is working on a task. See PR fix for the @Lonely__MH report.
"""
import asyncio
import os
import time
import uuid
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

# ---------------------------------------------------------------------------
# Minimal stubs so we can import gateway code without heavy deps
# ---------------------------------------------------------------------------
import sys, types

_tg = types.ModuleType("telegram")
_tg.constants = types.ModuleType("telegram.constants")
_ct = MagicMock()
_ct.SUPERGROUP = "supergroup"
_ct.GROUP = "group"
_ct.PRIVATE = "private"
_tg.constants.ChatType = _ct
sys.modules.setdefault("telegram", _tg)
sys.modules.setdefault("telegram.constants", _tg.constants)
sys.modules.setdefault("telegram.ext", types.ModuleType("telegram.ext"))

from gateway.platforms.base import (
    MessageEvent,
    MessageType,
    Platform,
    SessionSource,
    build_session_key,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_event(text="hello", chat_id="123", platform_val="telegram"):
    """Build a minimal MessageEvent."""
    source = SessionSource(
        platform=MagicMock(value=platform_val),
        chat_id=chat_id,
        chat_type="private",
        user_id="user1",
    )
    evt = MessageEvent(
        text=text,
        message_type=MessageType.TEXT,
        source=source,
        message_id="msg1",
    )
    return evt


def _make_runner():
    """Build a minimal GatewayRunner-like object for testing."""
    from gateway.run import GatewayRunner, _AGENT_PENDING_SENTINEL

    runner = object.__new__(GatewayRunner)
    runner._running_agents = {}
    runner._running_agents_ts = {}
    runner._pending_messages = {}
    runner._busy_ack_ts = {}
    runner._draining = False
    runner._busy_text_mode = "interrupt"
    runner.adapters = {}
    runner._kernel_active_dispatch_ids = {}
    runner.config = MagicMock()
    runner.config.group_sessions_per_user = True
    runner.config.thread_sessions_per_user = False
    runner.session_store = None
    runner.hooks = MagicMock()
    runner.hooks.emit = AsyncMock()
    runner.pairing_store = MagicMock()
    runner.pairing_store.is_approved.return_value = True
    runner._is_user_authorized = lambda _source: True
    return runner, _AGENT_PENDING_SENTINEL


def _make_adapter(platform_val="telegram"):
    """Build a minimal adapter mock."""
    adapter = MagicMock()
    adapter._pending_messages = {}
    adapter._send_with_retry = AsyncMock()
    adapter.config = MagicMock()
    adapter.config.extra = {}
    adapter.platform = MagicMock(value=platform_val)
    adapter._text_debounce = {}
    adapter._busy_text_debounce_seconds = 0.6
    return adapter


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestBusySessionAck:
    """User sends a message while agent is running — should get acknowledgment."""

    @pytest.mark.asyncio
    async def test_handle_message_queue_mode_queues_without_interrupt(self):
        """Runner queue mode must not interrupt an active agent for text follow-ups."""
        from gateway.run import GatewayRunner

        runner, _sentinel = _make_runner()
        adapter = _make_adapter()

        event = _make_event(text="follow up in queue mode")
        sk = build_session_key(event.source)

        running_agent = MagicMock()
        runner._busy_input_mode = "queue"
        runner._running_agents[sk] = running_agent
        runner.adapters[event.source.platform] = adapter

        result = await GatewayRunner._handle_message(runner, event)

        assert result is None
        assert sk in adapter._pending_messages
        assert adapter._pending_messages[sk] is event
        assert sk not in runner._pending_messages
        running_agent.interrupt.assert_not_called()

    @pytest.mark.asyncio
    async def test_telegram_grace_followups_respect_queue_fifo(self, monkeypatch):
        """Rapid Telegram text follow-ups in queue mode must not merge."""
        from gateway.run import GatewayRunner

        monkeypatch.setenv("HERMES_TELEGRAM_FOLLOWUP_GRACE_SECONDS", "3.0")

        runner, _sentinel = _make_runner()
        runner._busy_input_mode = "queue"
        runner._queued_events = {}
        adapter = _make_adapter()

        source = SessionSource(
            platform=Platform.TELEGRAM,
            chat_id="123",
            chat_type="dm",
            user_id="user1",
        )
        sk = build_session_key(source)
        runner.adapters[source.platform] = adapter

        agent = MagicMock()
        agent.get_activity_summary.return_value = {
            "seconds_since_activity": 0.0,
        }
        runner._running_agents[sk] = agent
        runner._running_agents_ts[sk] = time.time()

        events = [
            MessageEvent(
                text=text,
                message_type=MessageType.TEXT,
                source=source,
                message_id=f"m-{idx}",
            )
            for idx, text in enumerate(("first", "second", "third"), start=1)
        ]

        for event in events:
            result = await GatewayRunner._handle_message(runner, event)
            assert result is None

        assert adapter._pending_messages[sk].text == "first"
        assert [event.text for event in runner._queued_events[sk]] == [
            "second",
            "third",
        ]
        agent.interrupt.assert_not_called()

    @pytest.mark.asyncio
    async def test_sends_ack_when_agent_running(self):
        """First message during busy session should get a status ack."""
        runner, sentinel = _make_runner()
        runner._busy_input_mode = "interrupt"
        adapter = _make_adapter()

        event = _make_event(text="Are you working?")
        sk = build_session_key(event.source)

        # Simulate running agent
        agent = MagicMock()
        agent.get_activity_summary.return_value = {
            "api_call_count": 21,
            "max_iterations": 60,
            "current_tool": "terminal",
            "last_activity_ts": time.time(),
            "last_activity_desc": "terminal",
            "seconds_since_activity": 1.0,
        }
        runner._running_agents[sk] = agent
        runner._running_agents_ts[sk] = time.time() - 600  # 10 min ago
        runner.adapters[event.source.platform] = adapter

        result = await runner._handle_active_session_busy_message(event, sk)

        assert result is True  # handled
        # Verify ack was sent
        adapter._send_with_retry.assert_called_once()
        call_kwargs = adapter._send_with_retry.call_args
        content = call_kwargs.kwargs.get("content") or call_kwargs[1].get("content", "")
        if not content and call_kwargs.args:
            # positional args
            content = str(call_kwargs)
        assert "Interrupting" in content or "respond" in content
        assert "/stop" not in content  # no need — we ARE interrupting

        # Verify agent interrupt was called
        agent.interrupt.assert_called_once_with("Are you working?")

    @pytest.mark.asyncio
    async def test_interrupt_busy_message_sets_adapter_interrupt_event_when_agent_pending(self):
        """Pending agent startup still needs the adapter interrupt marker."""
        runner, sentinel = _make_runner()
        runner._busy_input_mode = "interrupt"
        adapter = _make_adapter()

        event = _make_event(text="replace the current task")
        sk = build_session_key(event.source)
        adapter._active_sessions = {sk: asyncio.Event()}
        runner._running_agents[sk] = sentinel
        runner.adapters[event.source.platform] = adapter

        result = await runner._handle_active_session_busy_message(event, sk)

        assert result is True
        assert adapter._active_sessions[sk].is_set()
        assert sk in adapter._pending_messages
        adapter._send_with_retry.assert_called_once()

    @pytest.mark.asyncio
    async def test_queue_mode_suppresses_interrupt_and_updates_ack(self):
        """When busy_input_mode is 'queue', message is queued WITHOUT interrupt."""
        runner, sentinel = _make_runner()
        runner._busy_input_mode = "queue"
        adapter = _make_adapter()

        event = _make_event(text="Add this to queue")
        sk = build_session_key(event.source)
        runner.adapters[event.source.platform] = adapter

        agent = MagicMock()
        runner._running_agents[sk] = agent

        with patch("gateway.run.merge_pending_message_event"):
            await runner._handle_active_session_busy_message(event, sk)

        # VERIFY: Agent was NOT interrupted
        agent.interrupt.assert_not_called()

        # VERIFY: Ack sent with queue-specific wording
        adapter._send_with_retry.assert_called_once()
        call_kwargs = adapter._send_with_retry.call_args
        content = call_kwargs.kwargs.get("content") or call_kwargs[1].get("content", "")
        assert "Queued for the next turn" in content
        assert "respond once the current task finishes" in content
        assert "Interrupting" not in content

    @pytest.mark.asyncio
    async def test_busy_text_mode_queue_delegates_to_adapter_handle_message(self):
        """busy_text_mode=queue lets the adapter debounce text silently."""
        runner, sentinel = _make_runner()
        runner._busy_input_mode = "interrupt"
        runner._busy_text_mode = "queue"
        adapter = _make_adapter()

        first = _make_event(text="part one")
        second = _make_event(text="part two")
        sk = build_session_key(first.source)

        agent = MagicMock()
        runner._running_agents[sk] = agent
        runner.adapters[first.source.platform] = adapter
        runner.adapters[second.source.platform] = adapter

        result1 = await runner._handle_active_session_busy_message(first, sk)
        result2 = await runner._handle_active_session_busy_message(second, sk)

        assert result1 is False
        assert result2 is False
        assert sk not in adapter._pending_messages
        agent.interrupt.assert_not_called()
        adapter._send_with_retry.assert_not_called()

    @pytest.mark.asyncio
    async def test_steer_mode_calls_agent_steer_no_interrupt_no_queue(self):
        """busy_input_mode='steer' injects via agent.steer() and skips queueing."""
        runner, sentinel = _make_runner()
        runner._busy_input_mode = "steer"
        adapter = _make_adapter()

        event = _make_event(text="also check the tests")
        sk = build_session_key(event.source)
        runner.adapters[event.source.platform] = adapter

        agent = MagicMock()
        agent.steer = MagicMock(return_value=True)
        runner._running_agents[sk] = agent

        with patch("gateway.run.merge_pending_message_event") as mock_merge:
            await runner._handle_active_session_busy_message(event, sk)

        # VERIFY: Agent was steered, NOT interrupted
        agent.steer.assert_called_once_with("also check the tests")
        agent.interrupt.assert_not_called()

        # VERIFY: No queueing — successful steer must NOT replay as next turn
        mock_merge.assert_not_called()

        # VERIFY: Ack mentions steer wording
        adapter._send_with_retry.assert_called_once()
        call_kwargs = adapter._send_with_retry.call_args
        content = call_kwargs.kwargs.get("content") or call_kwargs[1].get("content", "")
        assert "Steered" in content or "steer" in content.lower()
        assert "Interrupting" not in content

    @pytest.mark.asyncio
    async def test_steer_mode_falls_back_to_queue_when_agent_rejects(self):
        """If agent.steer() returns False, fall back to queue behavior."""
        runner, sentinel = _make_runner()
        runner._busy_input_mode = "steer"
        adapter = _make_adapter()

        event = _make_event(text="empty or rejected")
        sk = build_session_key(event.source)
        runner.adapters[event.source.platform] = adapter

        agent = MagicMock()
        agent.steer = MagicMock(return_value=False)  # rejected
        runner._running_agents[sk] = agent

        with patch("gateway.run.merge_pending_message_event") as mock_merge:
            await runner._handle_active_session_busy_message(event, sk)

        agent.steer.assert_called_once()
        agent.interrupt.assert_not_called()
        # Fell back to queue semantics: event was merged into pending messages
        mock_merge.assert_called_once()

        # Ack uses queue-mode wording (not steer, not interrupt)
        call_kwargs = adapter._send_with_retry.call_args
        content = call_kwargs.kwargs.get("content") or call_kwargs[1].get("content", "")
        assert "Queued for the next turn" in content
        assert "Steered" not in content

    @pytest.mark.asyncio
    async def test_steer_mode_falls_back_to_queue_when_agent_pending(self):
        """If agent is still starting (sentinel), steer mode falls back to queue."""
        runner, sentinel = _make_runner()
        runner._busy_input_mode = "steer"
        adapter = _make_adapter()

        event = _make_event(text="arrived too early")
        sk = build_session_key(event.source)
        runner.adapters[event.source.platform] = adapter

        # Agent is still being set up — sentinel in place
        runner._running_agents[sk] = sentinel

        with patch("gateway.run.merge_pending_message_event") as mock_merge:
            await runner._handle_active_session_busy_message(event, sk)

        # Event was queued instead of steered
        mock_merge.assert_called_once()

        call_kwargs = adapter._send_with_retry.call_args
        content = call_kwargs.kwargs.get("content") or call_kwargs[1].get("content", "")
        assert "Queued for the next turn" in content

    @pytest.mark.asyncio
    async def test_debounce_suppresses_rapid_acks(self):
        """Second message within 30s should NOT send another ack."""
        runner, sentinel = _make_runner()
        runner._busy_input_mode = "interrupt"
        adapter = _make_adapter()

        event1 = _make_event(text="hello?")
        # Reuse the same source so platform mock matches
        event2 = MessageEvent(
            text="still there?",
            message_type=MessageType.TEXT,
            source=event1.source,
            message_id="msg2",
        )
        sk = build_session_key(event1.source)

        agent = MagicMock()
        agent.get_activity_summary.return_value = {
            "api_call_count": 5,
            "max_iterations": 60,
            "current_tool": None,
            "last_activity_ts": time.time(),
            "last_activity_desc": "api_call",
            "seconds_since_activity": 0.5,
        }
        runner._running_agents[sk] = agent
        runner._running_agents_ts[sk] = time.time() - 60
        runner.adapters[event1.source.platform] = adapter

        # First message — should get ack
        result1 = await runner._handle_active_session_busy_message(event1, sk)
        assert result1 is True
        assert adapter._send_with_retry.call_count == 1

        # Second message within cooldown — should be queued but no ack
        result2 = await runner._handle_active_session_busy_message(event2, sk)
        assert result2 is True
        assert adapter._send_with_retry.call_count == 1  # still 1, no new ack

        # But interrupt should still be called for both (since we are in interrupt mode)
        assert agent.interrupt.call_count == 2

    @pytest.mark.asyncio
    async def test_ack_after_cooldown_expires(self):
        """After 30s cooldown, a new message should send a fresh ack."""
        runner, sentinel = _make_runner()
        runner._busy_input_mode = "interrupt"
        adapter = _make_adapter()

        event = _make_event(text="hello?")
        sk = build_session_key(event.source)

        agent = MagicMock()
        agent.get_activity_summary.return_value = {
            "api_call_count": 10,
            "max_iterations": 60,
            "current_tool": "web_search",
            "last_activity_ts": time.time(),
            "last_activity_desc": "tool",
            "seconds_since_activity": 0.5,
        }
        runner._running_agents[sk] = agent
        runner._running_agents_ts[sk] = time.time() - 120
        runner.adapters[event.source.platform] = adapter

        # First ack
        await runner._handle_active_session_busy_message(event, sk)
        assert adapter._send_with_retry.call_count == 1

        # Fake that cooldown expired
        runner._busy_ack_ts[sk] = time.time() - 31

        # Second ack should go through
        await runner._handle_active_session_busy_message(event, sk)
        assert adapter._send_with_retry.call_count == 2

    @pytest.mark.asyncio
    async def test_includes_status_detail_when_opted_in(self, monkeypatch):
        """Ack message should include iteration and tool info when available."""
        import gateway.run as _gr

        monkeypatch.setattr(
            _gr,
            "_load_gateway_config",
            lambda: {"display": {"platforms": {"telegram": {"busy_ack_detail": True}}}},
        )
        runner, sentinel = _make_runner()
        runner._busy_input_mode = "interrupt"
        adapter = _make_adapter()

        event = _make_event(text="yo")
        sk = build_session_key(event.source)

        agent = MagicMock()
        agent.get_activity_summary.return_value = {
            "api_call_count": 21,
            "max_iterations": 60,
            "current_tool": "terminal",
            "last_activity_ts": time.time(),
            "last_activity_desc": "terminal",
            "seconds_since_activity": 0.5,
        }
        runner._running_agents[sk] = agent
        runner._running_agents_ts[sk] = time.time() - 600  # 10 min
        runner.adapters[event.source.platform] = adapter

        await runner._handle_active_session_busy_message(event, sk)

        call_kwargs = adapter._send_with_retry.call_args
        content = call_kwargs.kwargs.get("content", "")
        assert "21/60" in content  # iteration
        assert "terminal" in content  # current tool
        assert "10 min" in content  # elapsed

    @pytest.mark.asyncio
    async def test_telegram_omits_status_detail_by_default(self, monkeypatch):
        """Telegram busy acks stay concise unless busy_ack_detail is enabled."""
        import gateway.run as _gr

        monkeypatch.setattr(_gr, "_load_gateway_config", lambda: {})
        runner, sentinel = _make_runner()
        runner._busy_input_mode = "interrupt"
        adapter = _make_adapter()

        event = _make_event(text="yo")
        sk = build_session_key(event.source)

        agent = MagicMock()
        agent.get_activity_summary.return_value = {
            "api_call_count": 21,
            "max_iterations": 60,
            "current_tool": "terminal",
            "last_activity_ts": time.time(),
            "last_activity_desc": "terminal",
            "seconds_since_activity": 0.5,
        }
        runner._running_agents[sk] = agent
        runner._running_agents_ts[sk] = time.time() - 600
        runner.adapters[event.source.platform] = adapter

        await runner._handle_active_session_busy_message(event, sk)

        content = adapter._send_with_retry.call_args.kwargs.get("content", "")
        assert "Interrupting current task" in content
        assert "21/60" not in content
        assert "terminal" not in content
        assert "10 min" not in content

    @pytest.mark.asyncio
    async def test_draining_still_works(self):
        """Draining case should still produce the drain-specific message."""
        runner, sentinel = _make_runner()
        runner._draining = True
        runner._busy_input_mode = "interrupt"
        adapter = _make_adapter()

        event = _make_event(text="hello")
        sk = build_session_key(event.source)
        runner.adapters[event.source.platform] = adapter

        # Mock the drain-specific methods
        runner._queue_during_drain_enabled = lambda: False
        runner._status_action_gerund = lambda: "restarting"

        result = await runner._handle_active_session_busy_message(event, sk)
        assert result is True

        call_kwargs = adapter._send_with_retry.call_args
        content = call_kwargs.kwargs.get("content", "")
        assert "restarting" in content

    @pytest.mark.asyncio
    async def test_pending_sentinel_no_interrupt(self):
        """When agent is PENDING_SENTINEL, don't call interrupt (it has no method)."""
        runner, sentinel = _make_runner()
        runner._busy_input_mode = "interrupt"
        adapter = _make_adapter()

        event = _make_event(text="hey")
        sk = build_session_key(event.source)

        runner._running_agents[sk] = sentinel
        runner._running_agents_ts[sk] = time.time()
        runner.adapters[event.source.platform] = adapter

        result = await runner._handle_active_session_busy_message(event, sk)
        assert result is True
        # Should still send ack
        adapter._send_with_retry.assert_called_once()

    @pytest.mark.asyncio
    async def test_no_adapter_falls_through(self):
        """If adapter is missing, return False so default path handles it."""
        runner, sentinel = _make_runner()

        event = _make_event(text="hello")
        sk = build_session_key(event.source)

        # No adapter registered
        runner._running_agents[sk] = MagicMock()

        result = await runner._handle_active_session_busy_message(event, sk)
        assert result is False  # not handled, let default path try


class TestBusySessionKernelDispatch:
    """Kernel decisions must override the local busy-mode fallback."""

    @pytest.mark.asyncio
    async def test_kernel_respond_from_kernel_replies_without_interrupt(self):
        from gateway.run import GatewayRunner

        runner, _sentinel = _make_runner()
        runner._busy_input_mode = "queue"
        runner._busy_text_mode = "queue"
        runner._reply_anchor_for_event = lambda event: event.message_id
        runner._thread_metadata_for_source = lambda source, reply_anchor=None: {"reply": reply_anchor}
        adapter = _make_adapter()

        event = _make_event(text="现在进度如何")
        sk = build_session_key(event.source)
        runner.adapters[event.source.platform] = adapter

        agent = MagicMock()
        runner._running_agents[sk] = agent
        runner._dispatch_kernel_user_message = AsyncMock(
            return_value={
                "action": "respond_from_kernel",
                "requires_thinker": False,
                "kernel_response": "当前任务进行到第 2 步",
            }
        )

        result = await GatewayRunner._handle_active_session_busy_message(runner, event, sk)

        assert result is True
        agent.interrupt.assert_not_called()
        assert sk not in adapter._pending_messages
        adapter._send_with_retry.assert_awaited_once()
        assert adapter._send_with_retry.await_args.kwargs["content"] == "当前任务进行到第 2 步"

    @pytest.mark.asyncio
    async def test_kernel_interrupt_and_replan_forces_interrupt(self):
        """Kernel interrupt_and_replan should override queue defaults."""
        from gateway.run import GatewayRunner

        runner, _sentinel = _make_runner()
        runner._busy_input_mode = "queue"
        runner._busy_text_mode = "queue"
        adapter = _make_adapter()

        event = _make_event(text="switch to a different plan")
        sk = build_session_key(event.source)
        runner.adapters[event.source.platform] = adapter

        agent = MagicMock()
        runner._running_agents[sk] = agent
        runner._dispatch_kernel_user_message = AsyncMock(
            return_value={"action": "interrupt_and_replan"}
        )

        result = await GatewayRunner._handle_active_session_busy_message(runner, event, sk)

        assert result is True
        runner._dispatch_kernel_user_message.assert_awaited_once_with(event, sk)
        agent.interrupt.assert_called_once_with("switch to a different plan")
        assert adapter._pending_messages[sk] is event
        content = adapter._send_with_retry.call_args.kwargs.get("content", "")
        assert "Interrupting" in content

    @pytest.mark.asyncio
    async def test_kernel_start_new_task_resets_then_redispatches(self):
        """Kernel start_new_task should reset first, then redispatch in new_task mode."""
        from gateway.run import GatewayRunner

        runner, _sentinel = _make_runner()
        runner._busy_input_mode = "queue"
        adapter = _make_adapter()

        event = _make_event(text="start this as a fresh task")
        sk = build_session_key(event.source)
        runner.adapters[event.source.platform] = adapter

        agent = MagicMock()
        runner._running_agents[sk] = agent
        runner._reset_session_for_kernel_new_task = MagicMock(return_value=True)
        dispatches = [
            {"action": "start_new_task"},
            {
                    "action": "start_new_task",
                    "kernel_session_id": "ks-new",
                    "run_id": "run-new",
            },
        ]

        async def _dispatch(event_arg, _session_key, *, mode="auto"):
            data = dispatches.pop(0)
            setattr(event_arg, "_kernel_dispatch", data)
            return data

        runner._dispatch_kernel_user_message = AsyncMock(side_effect=_dispatch)

        result = await GatewayRunner._handle_active_session_busy_message(runner, event, sk)

        assert result is True
        runner._reset_session_for_kernel_new_task.assert_called_once_with(sk)
        assert runner._dispatch_kernel_user_message.await_count == 2
        assert runner._dispatch_kernel_user_message.await_args_list[0].args == (event, sk)
        assert runner._dispatch_kernel_user_message.await_args_list[1].args == (event, sk)
        assert runner._dispatch_kernel_user_message.await_args_list[1].kwargs == {
            "mode": "new_task"
        }
        assert getattr(event, "_kernel_dispatch", {})["run_id"] == "run-new"
        agent.interrupt.assert_called_once_with("start this as a fresh task")
        assert adapter._pending_messages[sk] is event


class TestBusySessionKernelLiveDispatch:
    """Live kernel smoke tests for the gateway busy-session interrupt path."""

    @pytest.mark.asyncio
    @pytest.mark.skipif(
        not os.environ.get("HERMES_GATEWAY_LIVE_KERNEL_URL", "").strip(),
        reason="set HERMES_GATEWAY_LIVE_KERNEL_URL=http://127.0.0.1:8420 to run",
    )
    async def test_live_kernel_interrupt_and_stale_run_rejection(self, monkeypatch):
        """Real gateway runner path should interrupt the old run and stale-reject it."""
        from gateway.run import GatewayRunner
        import gateway.run as _gr

        kernel_url = os.environ["HERMES_GATEWAY_LIVE_KERNEL_URL"].strip().rstrip("/")
        runner, _sentinel = _make_runner()
        runner._busy_input_mode = "queue"
        runner._busy_text_mode = "queue"
        runner._kernel_session_ids = {}
        runner._kernel_active_run_ids = {}
        runner._session_model_overrides = {}
        runner._pending_model_notes = {}
        runner._set_session_reasoning_override = lambda *_args, **_kwargs: None
        runner._clear_session_boundary_security_state = lambda *_args, **_kwargs: None
        runner._evict_cached_agent = lambda *_args, **_kwargs: None
        runner._load_kernel_url = lambda: kernel_url

        monkeypatch.setattr(
            _gr,
            "_load_gateway_config",
            lambda: {
                "display": {"platforms": {"telegram": {"busy_ack_detail": False}}},
                "onboarding": {"seen": {"busy_input_prompt": True}},
            },
        )

        adapter = _make_adapter(platform_val="telegram")
        source = SessionSource(
            platform=Platform.TELEGRAM,
            chat_id=f"live-kernel-{uuid.uuid4().hex[:8]}",
            chat_type="dm",
            user_id="live-user",
        )
        sk = build_session_key(source)
        runtime_session_id = f"live-gateway-{uuid.uuid4().hex[:12]}"
        runner.session_store = types.SimpleNamespace(
            _entries={sk: types.SimpleNamespace(session_id=runtime_session_id)}
        )
        runner.adapters[source.platform] = adapter

        first_event = MessageEvent(
            text="请开始一个长任务",
            message_type=MessageType.TEXT,
            source=source,
            message_id="live-msg-1",
        )
        second_event = MessageEvent(
            text="现在改成处理这条新请求",
            message_type=MessageType.TEXT,
            source=source,
            message_id="live-msg-2",
        )

        kernel_session_id = ""
        try:
            first_dispatch = await GatewayRunner._dispatch_kernel_user_message(
                runner,
                first_event,
                sk,
            )
            assert first_dispatch["action"] == "start_new_task"
            kernel_session_id = first_dispatch["kernel_session_id"]
            first_run_id = first_dispatch["run_id"]
            assert kernel_session_id
            assert first_run_id
            assert runner._kernel_session_ids[sk] == kernel_session_id
            assert runner._kernel_active_run_ids[sk] == first_run_id

            running_agent = MagicMock()
            runner._running_agents[sk] = running_agent
            runner._running_agents_ts[sk] = time.time()

            handled = await GatewayRunner._handle_active_session_busy_message(
                runner,
                second_event,
                sk,
            )
            assert handled is True

            second_dispatch = getattr(second_event, "_kernel_dispatch", {})
            assert second_dispatch["action"] == "interrupt_and_replan"
            second_run_id = second_dispatch["run_id"]
            assert second_run_id
            assert second_run_id != first_run_id
            assert runner._kernel_active_run_ids[sk] == second_run_id
            running_agent.interrupt.assert_called_once_with("现在改成处理这条新请求")
            assert adapter._pending_messages[sk] is second_event

            stale_ok = await GatewayRunner._submit_kernel_event(
                runner,
                kernel_session_id,
                request_type="RawResultAvailable",
                payload={
                    "result_id": first_run_id,
                    "ref": first_run_id,
                    "status": "interrupted",
                    "summary": "stale run should be rejected",
                    "error": "",
                },
                kernel_run_id=first_run_id,
            )
            assert stale_ok is False

            current_ok = await GatewayRunner._submit_kernel_event(
                runner,
                kernel_session_id,
                request_type="RawResultAvailable",
                payload={
                    "result_id": second_run_id,
                    "ref": second_run_id,
                    "status": "completed",
                    "summary": "current run should be accepted",
                    "error": "",
                },
                kernel_run_id=second_run_id,
            )
            assert current_ok is True

            await GatewayRunner._complete_kernel_run(
                runner,
                sk,
                kernel_session_id,
                second_run_id,
            )
            assert sk not in runner._kernel_active_run_ids
        finally:
            if kernel_session_id:
                async with httpx.AsyncClient(timeout=5.0) as client:
                    await client.delete(f"{kernel_url}/kernel/sessions/{kernel_session_id}")


class TestKernelRunReporting:
    """Kernel run-result reporting must preserve stale-run safety."""

    @pytest.mark.asyncio
    async def test_submit_kernel_event_returns_false_for_stale_run(self, monkeypatch):
        from gateway.run import GatewayRunner

        runner, _sentinel = _make_runner()
        runner._load_kernel_url = lambda: "http://kernel.local"
        submit = AsyncMock(return_value=None)
        monkeypatch.setattr("gateway.run.async_submit_runtime_event", submit)

        ok = await GatewayRunner._submit_kernel_event(
            runner,
            "ks-1",
            request_type="RawResultAvailable",
            payload={"status": "interrupted"},
            kernel_run_id="run-old",
        )

        assert ok is False
        submit.assert_awaited_once_with(
            "http://kernel.local",
            session_id="ks-1",
            request_type="RawResultAvailable",
            payload={"status": "interrupted"},
            run_id="run-old",
            intent_version=0,
        )

    @pytest.mark.asyncio
    async def test_submit_kernel_event_uses_shared_runtime_helper(self, monkeypatch):
        from gateway.run import GatewayRunner

        runner, _sentinel = _make_runner()
        runner._load_kernel_url = lambda: "http://kernel.local"
        submit = AsyncMock(return_value={"ok": True})
        monkeypatch.setattr("gateway.run.async_submit_runtime_event", submit)

        ok = await GatewayRunner._submit_kernel_event(
            runner,
            "ks-2",
            request_type="ToolStarted",
            payload={"action_id": "call-1"},
            kernel_run_id="run-2",
            intent_version=4,
        )

        assert ok is True
        submit.assert_awaited_once_with(
            "http://kernel.local",
            session_id="ks-2",
            request_type="ToolStarted",
            payload={"action_id": "call-1"},
            run_id="run-2",
            intent_version=4,
        )

    @pytest.mark.asyncio
    async def test_submit_kernel_tool_events_use_specific_helpers(self, monkeypatch):
        from gateway.run import GatewayRunner

        runner, _sentinel = _make_runner()
        runner._load_kernel_url = lambda: "http://kernel.local"
        started = AsyncMock(return_value={"ok": True})
        completed = AsyncMock(return_value={"ok": True})
        failed = AsyncMock(return_value={"ok": True})
        blocked = AsyncMock(return_value={"ok": True})
        monkeypatch.setattr("gateway.run.async_submit_tool_started", started)
        monkeypatch.setattr("gateway.run.async_submit_tool_completed", completed)
        monkeypatch.setattr("gateway.run.async_submit_tool_failed", failed)
        monkeypatch.setattr("gateway.run.async_submit_action_blocked", blocked)

        assert await GatewayRunner._submit_kernel_tool_started(
            runner,
            "ks-2",
            "run-2",
            action_id="call-1",
            step_id="step-1",
            tool="shell",
            input_summary="echo hi",
            runtime_refs={"tool_call_id": "call-1"},
        ) is True
        assert await GatewayRunner._submit_kernel_tool_completed(
            runner,
            "ks-2",
            "run-2",
            action_id="call-1",
            step_id="step-1",
            output_summary="hi",
            runtime_refs={"tool_call_id": "call-1"},
        ) is True
        assert await GatewayRunner._submit_kernel_tool_failed(
            runner,
            "ks-2",
            "run-2",
            action_id="call-2",
            step_id="step-1",
            tool="shell",
            error="boom",
            runtime_refs={"tool_call_id": "call-2"},
        ) is True
        assert await GatewayRunner._submit_kernel_action_blocked(
            runner,
            "ks-2",
            "run-2",
            action_id="step-1",
            step_id="step-1",
            tool="agent_run",
            reason="interrupted",
            runtime_refs={"run_id": "run-2"},
        ) is True

        started.assert_awaited_once_with(
            "http://kernel.local",
            session_id="ks-2",
            action_id="call-1",
            step_id="step-1",
            tool="shell",
            input_summary="echo hi",
            run_id="run-2",
            runtime_refs={"tool_call_id": "call-1"},
        )
        completed.assert_awaited_once_with(
            "http://kernel.local",
            session_id="ks-2",
            action_id="call-1",
            step_id="step-1",
            output_summary="hi",
            output_ref="",
            run_id="run-2",
            runtime_refs={"tool_call_id": "call-1"},
        )
        failed.assert_awaited_once_with(
            "http://kernel.local",
            session_id="ks-2",
            action_id="call-2",
            step_id="step-1",
            tool="shell",
            error="boom",
            run_id="run-2",
            runtime_refs={"tool_call_id": "call-2"},
        )
        blocked.assert_awaited_once_with(
            "http://kernel.local",
            session_id="ks-2",
            action_id="step-1",
            step_id="step-1",
            tool="agent_run",
            reason="interrupted",
            run_id="run-2",
            runtime_refs={"run_id": "run-2"},
        )

    @pytest.mark.asyncio
    async def test_submit_kernel_run_result_reports_status_summary(self):
        from gateway.run import GatewayRunner

        runner, _sentinel = _make_runner()
        runner._submit_kernel_event = AsyncMock(return_value=True)

        result = {
            "final_response": "final answer for user",
            "failed": False,
            "interrupted": False,
            "error": "",
        }

        await GatewayRunner._submit_kernel_run_result(runner, "ks-2", "run-2", result)

        runner._submit_kernel_event.assert_awaited_once_with(
            "ks-2",
            request_type="RawResultAvailable",
            payload={
                "result_id": "run-2",
                "ref": "run-2",
                "status": "completed",
                "summary": "final answer for user",
                "error": "",
            },
            kernel_run_id="run-2",
        )

    def test_kernel_step_id_from_agent_prefers_in_progress_todo(self):
        from gateway.run import GatewayRunner

        runner, _sentinel = _make_runner()
        agent = SimpleNamespace(
            _todo_store=SimpleNamespace(
                read=lambda: [
                    {"id": "step_todo_1", "content": "inspect repo", "status": "in_progress"},
                ]
            )
        )

        resolved = GatewayRunner._kernel_step_id_from_agent(
            runner,
            agent,
            "run-2",
        )

        assert resolved == "step_todo_1"

    @pytest.mark.asyncio
    async def test_submit_kernel_task_terminal_event_reports_completed(self):
        from gateway.run import GatewayRunner

        runner, _sentinel = _make_runner()
        runner._submit_kernel_event = AsyncMock(return_value=True)

        result = {
            "final_response": "done",
            "failed": False,
            "interrupted": False,
            "error": "",
        }

        await GatewayRunner._submit_kernel_task_terminal_event(
            runner,
            "ks-3",
            "run-3",
            result,
        )

        runner._submit_kernel_event.assert_awaited_once_with(
            "ks-3",
            request_type="TaskCompleted",
            payload={"step_id": "run-3"},
            kernel_run_id="run-3",
        )

    @pytest.mark.asyncio
    async def test_submit_kernel_task_terminal_event_reports_failed(self):
        from gateway.run import GatewayRunner

        runner, _sentinel = _make_runner()
        runner._submit_kernel_event = AsyncMock(return_value=True)

        result = {
            "final_response": "",
            "failed": True,
            "interrupted": False,
            "error": "boom",
        }

        await GatewayRunner._submit_kernel_task_terminal_event(
            runner,
            "ks-4",
            "run-4",
            result,
        )

        runner._submit_kernel_event.assert_awaited_once_with(
            "ks-4",
            request_type="TaskFailed",
            payload={"step_id": "run-4", "error": "boom"},
            kernel_run_id="run-4",
        )

    @pytest.mark.asyncio
    async def test_submit_kernel_task_terminal_event_reports_interrupted_action_blocked(self):
        from gateway.run import GatewayRunner

        runner, _sentinel = _make_runner()
        runner._submit_kernel_event = AsyncMock(return_value=True)
        runner._submit_kernel_action_blocked = AsyncMock(return_value=True)

        result = {
            "final_response": "",
            "failed": False,
            "interrupted": True,
            "interrupt_message": "new user request",
            "error": "",
        }

        await GatewayRunner._submit_kernel_task_terminal_event(
            runner,
            "ks-6",
            "run-6",
            result,
            step_id="step-6",
        )

        runner._submit_kernel_action_blocked.assert_awaited_once_with(
            "ks-6",
            "run-6",
            action_id="step-6",
            step_id="step-6",
            tool="agent_run",
            reason="new user request",
            runtime_refs={"run_id": "run-6"},
        )
        runner._submit_kernel_event.assert_awaited_once_with(
            "ks-6",
            request_type="TaskFailed",
            payload={"step_id": "step-6", "error": "new user request"},
            kernel_run_id="run-6",
        )

    @pytest.mark.asyncio
    async def test_submit_kernel_task_terminal_event_prefers_explicit_step_id(self):
        from gateway.run import GatewayRunner

        runner, _sentinel = _make_runner()
        runner._submit_kernel_event = AsyncMock(return_value=True)

        result = {
            "final_response": "done",
            "failed": False,
            "interrupted": False,
            "error": "",
        }

        await GatewayRunner._submit_kernel_task_terminal_event(
            runner,
            "ks-5",
            "run-5",
            result,
            step_id="step_todo_5",
        )

        runner._submit_kernel_event.assert_awaited_once_with(
            "ks-5",
            request_type="TaskCompleted",
            payload={"step_id": "step_todo_5"},
            kernel_run_id="run-5",
        )

    @pytest.mark.asyncio
    async def test_claim_kernel_dispatch_claims_and_heartbeats(self, monkeypatch):
        from gateway.run import GatewayRunner

        runner, _sentinel = _make_runner()
        runner._load_kernel_url = lambda: "http://kernel.local"
        claim = AsyncMock(return_value={"dispatch_id": "td_1"})
        heartbeat = AsyncMock(return_value={"dispatch_id": "td_1"})
        monkeypatch.setattr("gateway.run.async_claim_thinker_dispatch", claim)
        monkeypatch.setattr("gateway.run.async_heartbeat_thinker_dispatch", heartbeat)

        dispatch_id = await GatewayRunner._claim_kernel_dispatch(
            runner,
            "session-key",
            {
                "thinker_dispatch_id": "td_1",
                "kernel_session_id": "ks_1",
                "task_id": "task_1",
            },
        )

        assert dispatch_id == "td_1"
        claim.assert_awaited_once_with(
            "http://kernel.local",
            dispatch_id="td_1",
            thinker_id="hermes-gateway",
            kernel_session_id="ks_1",
            task_id="task_1",
        )
        heartbeat.assert_awaited_once_with(
            "http://kernel.local",
            dispatch_id="td_1",
        )
        assert runner._kernel_active_dispatch_ids["session-key"] == "td_1"

    @pytest.mark.asyncio
    async def test_finish_kernel_dispatch_completes_without_old_complete_run(self, monkeypatch):
        from gateway.run import GatewayRunner

        runner, _sentinel = _make_runner()
        runner._load_kernel_url = lambda: "http://kernel.local"
        runner._kernel_active_run_ids = {"session-key": "run_1"}
        runner._kernel_active_dispatch_ids = {"session-key": "td_1"}
        complete = AsyncMock(return_value={"dispatch_id": "td_1", "status": "completed"})
        fail = AsyncMock()
        monkeypatch.setattr("gateway.run.async_complete_thinker_dispatch", complete)
        monkeypatch.setattr("gateway.run.async_fail_thinker_dispatch", fail)

        await GatewayRunner._finish_kernel_dispatch(
            runner,
            "session-key",
            "td_1",
            "run_1",
            {"final_response": "done", "failed": False, "interrupted": False},
        )

        complete.assert_awaited_once_with(
            "http://kernel.local",
            dispatch_id="td_1",
            session_status="running",
            response_summary="done",
            runtime_refs={"runtime_session_id": "session-key"},
        )
        fail.assert_not_awaited()
        assert "session-key" not in runner._kernel_active_run_ids
        assert "session-key" not in runner._kernel_active_dispatch_ids

    @pytest.mark.asyncio
    async def test_finish_kernel_dispatch_marks_interrupted_as_failed(self, monkeypatch):
        from gateway.run import GatewayRunner

        runner, _sentinel = _make_runner()
        runner._load_kernel_url = lambda: "http://kernel.local"
        complete = AsyncMock()
        fail = AsyncMock(return_value={"dispatch_id": "td_2", "status": "failed"})
        monkeypatch.setattr("gateway.run.async_complete_thinker_dispatch", complete)
        monkeypatch.setattr("gateway.run.async_fail_thinker_dispatch", fail)

        await GatewayRunner._finish_kernel_dispatch(
            runner,
            "session-key",
            "td_2",
            "run_2",
            {"interrupted": True, "interrupt_message": "new request"},
        )

        complete.assert_not_awaited()
        fail.assert_awaited_once_with(
            "http://kernel.local",
            dispatch_id="td_2",
            error="new request",
            session_status="running",
        )

    @pytest.mark.asyncio
    async def test_post_delivery_callback_records_gateway_reply_ref(self):
        from gateway.run import GatewayRunner

        runner, _sentinel = _make_runner()
        runner._load_kernel_url = lambda: "http://kernel.local"
        adapter = _make_adapter()
        callbacks = {}

        def register_post_delivery_callback(session_key, callback, *, generation=None):
            callbacks["session_key"] = session_key
            callbacks["callback"] = callback
            callbacks["generation"] = generation

        adapter.register_post_delivery_callback = register_post_delivery_callback
        source = _make_event().source
        runner.adapters = {source.platform: adapter}

        with patch("gateway.run.async_record_conversation_ref", new_callable=AsyncMock) as record_ref:
            GatewayRunner._register_kernel_conversation_ref_callback(
                runner,
                session_key="session-key",
                kernel_dispatch={
                    "user_session_id": "us_1",
                    "kernel_session_id": "ks_1",
                    "task_id": "task_1",
                    "run_id": "run_1",
                    "thinker_dispatch_id": "td_1",
                },
                text_summary="final answer",
                source_platform=source.platform,
                run_generation=7,
            )
            await callbacks["callback"](
                SimpleNamespace(success=True, message_id="reply_2")
            )

        assert callbacks["session_key"] == "session-key"
        assert callbacks["generation"] == 7
        record_ref.assert_awaited_once_with(
            "http://kernel.local",
            user_session_id="us_1",
            kernel_session_id="ks_1",
            task_id="task_1",
            run_id="run_1",
            role="assistant",
            source="gateway_final_reply",
            message_ref_id="reply_2",
            text_summary="final answer",
            runtime_refs={"message_id": "reply_2"},
            metadata={"thinker_dispatch_id": "td_1"},
        )


class TestKernelDispatchConsumption:
    @pytest.mark.asyncio
    async def test_handle_message_with_agent_returns_kernel_response_without_running_agent(self):
        from gateway.run import GatewayRunner

        runner, _sentinel = _make_runner()
        runner.config = MagicMock()
        runner.session_store = MagicMock()
        session_entry = SimpleNamespace(
            session_id="runtime-session",
            session_key="agent:main:telegram:private:123:user1",
            created_at=datetime.now(timezone.utc),
            updated_at=datetime.now(timezone.utc),
            was_auto_reset=False,
            auto_reset_reason=None,
        )
        runner.session_store.get_or_create_session.return_value = session_entry
        runner._session_key_for_source = lambda source: build_session_key(source)
        runner._set_session_env = lambda context: []
        runner._bind_adapter_run_generation = MagicMock()
        runner._recover_telegram_topic_thread_id = lambda source: None
        runner._prepare_inbound_message_text = AsyncMock(return_value="status?")
        runner._dispatch_kernel_user_message = AsyncMock(
            return_value={
                "action": "respond_from_kernel",
                "requires_thinker": False,
                "kernel_response": "当前任务进行到第 2 步",
                "user_session_id": "us_1",
                "kernel_session_id": "ks_1",
                "task_id": "task_1",
                "run_id": "run_1",
            }
        )
        runner._load_kernel_url = lambda: "http://kernel.local"
        runner._thread_metadata_for_source = lambda source, reply_anchor=None: {"reply": reply_anchor}
        runner._reply_anchor_for_event = lambda event: event.message_id
        runner._run_agent = AsyncMock()
        runner.adapters = {MagicMock(value="telegram"): _make_adapter()}
        runner.hooks.emit = AsyncMock()

        event = _make_event(text="现在进度如何")
        source = event.source
        adapter = _make_adapter()
        adapter._send_with_retry.return_value = SimpleNamespace(
            success=True,
            message_id="reply_1",
        )
        runner.adapters = {source.platform: adapter}

        with patch("gateway.run.build_session_context", return_value={}), \
             patch("gateway.run.build_session_context_prompt", return_value="base context"), \
             patch("gateway.run._load_gateway_config", return_value={}), \
             patch("gateway.run.async_record_conversation_ref", new_callable=AsyncMock) as record_ref:
            result = await GatewayRunner._handle_message_with_agent(
                runner,
                event,
                source,
                build_session_key(source),
                1,
            )

        assert result["final_response"] == "当前任务进行到第 2 步"
        assert result["kernel_handled"] is True
        runner._run_agent.assert_not_awaited()
        adapter._send_with_retry.assert_awaited_once()
        record_ref.assert_awaited_once_with(
            "http://kernel.local",
            user_session_id="us_1",
            kernel_session_id="ks_1",
            task_id="task_1",
            run_id="run_1",
            role="assistant",
            source="gateway_kernel_response",
            message_ref_id="reply_1",
            text_summary="当前任务进行到第 2 步",
            runtime_refs={"message_id": "reply_1"},
            metadata={"thinker_dispatch_id": ""},
        )

    @pytest.mark.asyncio
    async def test_handle_message_with_agent_appends_resume_context_before_run(self):
        from gateway.run import GatewayRunner

        runner, _sentinel = _make_runner()
        runner.config = MagicMock()
        runner.session_store = MagicMock()
        session_entry = SimpleNamespace(
            session_id="runtime-session",
            session_key="agent:main:telegram:private:123:user1",
            created_at=datetime.now(timezone.utc),
            updated_at=datetime.now(timezone.utc),
            was_auto_reset=False,
            auto_reset_reason=None,
        )
        runner.session_store.get_or_create_session.return_value = session_entry
        runner._session_key_for_source = lambda source: build_session_key(source)
        runner._set_session_env = lambda context: []
        runner._bind_adapter_run_generation = MagicMock()
        runner._recover_telegram_topic_thread_id = lambda source: None
        runner._prepare_inbound_message_text = AsyncMock(return_value="继续处理")
        runner._dispatch_kernel_user_message = AsyncMock(
            return_value={
                "action": "interrupt_and_replan",
                "requires_thinker": True,
                "resume_context": {
                    "task_id": "task_9",
                    "goal": "finish the report",
                    "current_step_name": "write summary",
                },
            }
        )
        runner._reply_anchor_for_event = lambda event: event.message_id
        runner._run_agent = AsyncMock(
            return_value={
                "final_response": "done",
                "messages": [],
                "api_calls": 0,
                "failed": False,
                "partial": False,
                "completed": True,
                "response_previewed": False,
            }
        )
        runner.adapters = {}
        event = _make_event(text="继续刚才的任务")
        source = event.source

        with patch("gateway.run.build_session_context", return_value={}), \
             patch("gateway.run.build_session_context_prompt", return_value="base context"), \
             patch("gateway.run._load_gateway_config", return_value={}):
            await GatewayRunner._handle_message_with_agent(
                runner,
                event,
                source,
                build_session_key(source),
                1,
            )

        _, kwargs = runner._run_agent.await_args
        assert kwargs["context_prompt"].startswith("base context")
        assert "[Kernel resume context]" in kwargs["context_prompt"]
        assert "task_id=task_9" in kwargs["context_prompt"]


class TestBusySessionOnboardingHint:
    """First-touch hint appended to the busy-ack the first time it fires."""

    @pytest.mark.asyncio
    async def test_first_busy_ack_appends_interrupt_hint(self, tmp_path, monkeypatch):
        """First busy-while-running message gets an extra hint about /busy."""
        import gateway.run as _gr

        monkeypatch.setattr(_gr, "_hermes_home", tmp_path)
        # mark_seen imports utils.atomic_yaml_write; make sure it resolves
        # against a writable dir by pointing _hermes_home at tmp_path.
        monkeypatch.setattr(_gr, "_load_gateway_config", lambda: {})

        runner, _sentinel = _make_runner()
        runner._busy_input_mode = "interrupt"
        adapter = _make_adapter()

        event = _make_event(text="ping")
        sk = build_session_key(event.source)

        agent = MagicMock()
        agent.get_activity_summary.return_value = {
            "api_call_count": 3, "max_iterations": 60,
            "current_tool": None, "last_activity_ts": time.time(),
            "last_activity_desc": "api", "seconds_since_activity": 0.1,
        }
        runner._running_agents[sk] = agent
        runner._running_agents_ts[sk] = time.time() - 5
        runner.adapters[event.source.platform] = adapter

        await runner._handle_active_session_busy_message(event, sk)

        call_kwargs = adapter._send_with_retry.call_args
        content = call_kwargs.kwargs.get("content", "")

        # Normal ack body
        assert "Interrupting" in content
        # First-touch hint appended
        assert "First-time tip" in content
        assert "/busy queue" in content

        # The flag is now persisted to tmp_path/config.yaml
        import yaml
        cfg = yaml.safe_load((tmp_path / "config.yaml").read_text())
        assert cfg["onboarding"]["seen"]["busy_input_prompt"] is True

    @pytest.mark.asyncio
    async def test_second_busy_ack_omits_hint(self, tmp_path, monkeypatch):
        """Once the flag is marked, the hint never appears again."""
        import gateway.run as _gr
        import yaml

        monkeypatch.setattr(_gr, "_hermes_home", tmp_path)
        # Pre-populate the config so is_seen() returns True from the start.
        (tmp_path / "config.yaml").write_text(yaml.safe_dump({
            "onboarding": {"seen": {"busy_input_prompt": True}},
        }))
        monkeypatch.setattr(
            _gr, "_load_gateway_config",
            lambda: yaml.safe_load((tmp_path / "config.yaml").read_text()),
        )

        runner, _sentinel = _make_runner()
        runner._busy_input_mode = "interrupt"
        adapter = _make_adapter()

        event = _make_event(text="ping again")
        sk = build_session_key(event.source)

        agent = MagicMock()
        agent.get_activity_summary.return_value = {
            "api_call_count": 3, "max_iterations": 60,
            "current_tool": None, "last_activity_ts": time.time(),
            "last_activity_desc": "api", "seconds_since_activity": 0.1,
        }
        runner._running_agents[sk] = agent
        runner._running_agents_ts[sk] = time.time() - 5
        runner.adapters[event.source.platform] = adapter

        await runner._handle_active_session_busy_message(event, sk)

        call_kwargs = adapter._send_with_retry.call_args
        content = call_kwargs.kwargs.get("content", "")

        assert "Interrupting" in content
        assert "First-time tip" not in content
        assert "/busy queue" not in content

    @pytest.mark.asyncio
    async def test_queue_mode_hint_points_to_interrupt(self, tmp_path, monkeypatch):
        """In queue mode the hint should suggest /busy interrupt, not /busy queue."""
        import gateway.run as _gr

        monkeypatch.setattr(_gr, "_hermes_home", tmp_path)
        monkeypatch.setattr(_gr, "_load_gateway_config", lambda: {})

        runner, _sentinel = _make_runner()
        runner._busy_input_mode = "queue"
        adapter = _make_adapter()

        event = _make_event(text="queue me")
        sk = build_session_key(event.source)
        runner.adapters[event.source.platform] = adapter

        agent = MagicMock()
        runner._running_agents[sk] = agent

        with patch("gateway.run.merge_pending_message_event"):
            await runner._handle_active_session_busy_message(event, sk)

        content = adapter._send_with_retry.call_args.kwargs.get("content", "")
        assert "Queued for the next turn" in content
        assert "First-time tip" in content
        assert "/busy interrupt" in content
        # Must NOT tell the user to /busy queue when they're already on queue.
        assert "/busy queue" not in content
