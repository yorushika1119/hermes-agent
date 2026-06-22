"""Tests for HermesCLI initialization -- catches configuration bugs
that only manifest at runtime (not in mocked unit tests)."""

import os
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def _make_cli(env_overrides=None, config_overrides=None, **kwargs):
    """Create a HermesCLI instance with minimal mocking."""
    import importlib

    _clean_config = {
        "model": {
            "default": "anthropic/claude-opus-4.6",
            "base_url": "https://openrouter.ai/api/v1",
            "provider": "auto",
        },
        "display": {"compact": False, "tool_progress": "all"},
        "agent": {},
        "terminal": {"env_type": "local"},
    }
    if config_overrides:
        _clean_config.update(config_overrides)
    clean_env = {"LLM_MODEL": "", "HERMES_MAX_ITERATIONS": ""}
    if env_overrides:
        clean_env.update(env_overrides)
    prompt_toolkit_stubs = {
        "prompt_toolkit": MagicMock(),
        "prompt_toolkit.history": MagicMock(),
        "prompt_toolkit.styles": MagicMock(),
        "prompt_toolkit.patch_stdout": MagicMock(),
        "prompt_toolkit.application": MagicMock(),
        "prompt_toolkit.layout": MagicMock(),
        "prompt_toolkit.layout.processors": MagicMock(),
        "prompt_toolkit.filters": MagicMock(),
        "prompt_toolkit.layout.dimension": MagicMock(),
        "prompt_toolkit.layout.menus": MagicMock(),
        "prompt_toolkit.widgets": MagicMock(),
        "prompt_toolkit.key_binding": MagicMock(),
        "prompt_toolkit.completion": MagicMock(),
        "prompt_toolkit.formatted_text": MagicMock(),
        "prompt_toolkit.auto_suggest": MagicMock(),
    }
    with patch.dict(sys.modules, prompt_toolkit_stubs), \
         patch.dict("os.environ", clean_env, clear=False):
        import cli as _cli_mod
        _cli_mod = importlib.reload(_cli_mod)
        with patch.object(_cli_mod, "get_tool_definitions", return_value=[]), \
             patch.dict(_cli_mod.__dict__, {"CLI_CONFIG": _clean_config}):
            return _cli_mod.HermesCLI(**kwargs)


class TestMaxTurnsResolution:
    """max_turns must always resolve to a positive integer, never None."""

    def test_default_max_turns_is_integer(self):
        cli = _make_cli()
        assert isinstance(cli.max_turns, int)
        assert cli.max_turns == 90

    def test_explicit_max_turns_honored(self):
        cli = _make_cli(max_turns=25)
        assert cli.max_turns == 25

    def test_none_max_turns_gets_default(self):
        cli = _make_cli(max_turns=None)
        assert isinstance(cli.max_turns, int)
        assert cli.max_turns == 90

    def test_env_var_max_turns(self):
        """Env var is used when config file doesn't set max_turns."""
        cli_obj = _make_cli(env_overrides={"HERMES_MAX_ITERATIONS": "42"})
        assert cli_obj.max_turns == 42

    def test_invalid_env_var_max_turns_falls_back_to_default(self):
        """Invalid env values should not crash CLI init."""
        cli_obj = _make_cli(env_overrides={"HERMES_MAX_ITERATIONS": "not-a-number"})
        assert cli_obj.max_turns == 90

    def test_legacy_root_max_turns_is_used_when_agent_key_exists_without_value(self):
        cli_obj = _make_cli(config_overrides={"agent": {}, "max_turns": 77})
        assert cli_obj.max_turns == 77

    def test_max_turns_never_none_for_agent(self):
        """The value passed to AIAgent must never be None (causes TypeError in run_conversation)."""
        cli = _make_cli()
        assert isinstance(cli.max_turns, int) and cli.max_turns == 90


class TestVerboseAndToolProgress:
    def test_default_verbose_is_bool(self):
        cli = _make_cli()
        assert isinstance(cli.verbose, bool)

    def test_tool_progress_mode_is_string(self):
        cli = _make_cli()
        assert isinstance(cli.tool_progress_mode, str)
        assert cli.tool_progress_mode in {"off", "new", "all", "verbose"}


class TestFallbackChainInit:
    def test_merges_new_and_legacy_fallback_config(self):
        cli = _make_cli(config_overrides={
            "fallback_providers": [
                {"provider": "openrouter", "model": "anthropic/claude-sonnet-4.6"},
            ],
            "fallback_model": {"provider": "nous", "model": "Hermes-4"},
        })
        assert cli._fallback_model == [
            {"provider": "openrouter", "model": "anthropic/claude-sonnet-4.6"},
            {"provider": "nous", "model": "Hermes-4"},
        ]


class TestBusyInputMode:
    def test_default_busy_input_mode_is_interrupt(self):
        cli = _make_cli()
        assert cli.busy_input_mode == "interrupt"

    def test_busy_input_mode_queue_is_honored(self):
        cli = _make_cli(config_overrides={"display": {"busy_input_mode": "queue"}})
        assert cli.busy_input_mode == "queue"

    def test_unknown_busy_input_mode_falls_back_to_interrupt(self):
        cli = _make_cli(config_overrides={"display": {"busy_input_mode": "bogus"}})
        assert cli.busy_input_mode == "interrupt"

    def test_queue_command_works_while_busy(self):
        """When agent is running, /queue should still put the prompt in _pending_input."""
        cli = _make_cli()
        cli._agent_running = True
        cli.process_command("/queue follow up")
        assert cli._pending_input.get_nowait() == "follow up"

    def test_queue_command_works_while_idle(self):
        """When agent is idle, /queue should still queue (not reject)."""
        cli = _make_cli()
        cli._agent_running = False
        cli.process_command("/queue follow up")
        assert cli._pending_input.get_nowait() == "follow up"

    def test_q_alias_queues_prompt(self):
        """The /q alias should resolve to /queue, not /quit."""
        cli = _make_cli()
        cli._agent_running = False
        assert cli.process_command("/q follow up") is True
        assert cli._pending_input.get_nowait() == "follow up"

    def test_queue_mode_routes_busy_enter_to_pending(self):
        """In queue mode, Enter while busy should go to _pending_input, not _interrupt_queue."""
        cli = _make_cli(config_overrides={"display": {"busy_input_mode": "queue"}})
        cli._agent_running = True
        # Simulate what handle_enter does for non-command input while busy
        text = "follow up"
        if cli.busy_input_mode == "queue":
            cli._pending_input.put(text)
        else:
            cli._interrupt_queue.put(text)
        assert cli._pending_input.get_nowait() == "follow up"
        assert cli._interrupt_queue.empty()

    def test_interrupt_mode_routes_busy_enter_to_interrupt(self):
        """In interrupt mode (default), Enter while busy goes to _interrupt_queue."""
        cli = _make_cli()
        cli._agent_running = True
        text = "redirect"
        if cli.busy_input_mode == "queue":
            cli._pending_input.put(text)
        else:
            cli._interrupt_queue.put(text)
        assert cli._interrupt_queue.get_nowait() == "redirect"
        assert cli._pending_input.empty()

    def test_kernel_interrupt_decision_forces_busy_input_to_interrupt(self):
        cli = _make_cli()
        cli._agent_running = True
        cli.busy_input_mode = "queue"

        with patch.object(cli, "_dispatch_kernel_user_message", return_value={
            "action": "interrupt_and_replan",
            "kernel_session_id": "ks_1",
            "run_id": "run_2",
        }):
            text = "follow up"
            effective_mode = cli.busy_input_mode
            kernel_dispatch = cli._dispatch_kernel_user_message(text)
            kernel_action = str(kernel_dispatch.get("action") or "").strip()
            if kernel_action in {"interrupt_and_replan", "start_new_task"}:
                cli._queued_kernel_dispatch = kernel_dispatch
                effective_mode = "interrupt"
            if effective_mode == "queue":
                cli._pending_input.put(text)
            else:
                cli._interrupt_queue.put(text)

        assert cli._pending_input.empty()
        assert cli._interrupt_queue.get_nowait() == "follow up"
        assert cli._queued_kernel_dispatch["run_id"] == "run_2"

    def test_combined_interrupt_messages_should_refresh_queued_kernel_dispatch(self):
        cli = _make_cli()
        cli._queued_kernel_dispatch = {
            "action": "interrupt_and_replan",
            "kernel_session_id": "ks_1",
            "run_id": "run_old",
        }
        pending_message = "first"
        combined = "first\nsecond"

        with patch.object(cli, "_dispatch_kernel_user_message", return_value={
            "action": "interrupt_and_replan",
            "kernel_session_id": "ks_1",
            "run_id": "run_new",
        }) as mock_dispatch:
            if isinstance(combined, str):
                if not cli._queued_kernel_dispatch or combined != pending_message:
                    cli._queued_kernel_dispatch = cli._dispatch_kernel_user_message(combined)

        mock_dispatch.assert_called_once_with(combined)
        assert cli._queued_kernel_dispatch["run_id"] == "run_new"


class TestKernelEventBridge:
    def test_kernel_resume_system_message_formats_resume_context(self):
        cli = _make_cli()

        message = cli._kernel_resume_system_message(
            {
                "task_id": "task_1",
                "goal": "finish the report",
                "current_step": "step_2",
                "current_step_name": "write summary",
                "resume_summary": "already collected evidence",
                "last_run_id": "run_1",
                "last_interrupted_run_id": "run_0",
            }
        )

        assert message.startswith("[Kernel resume context]")
        assert "task_id=task_1" in message
        assert "goal=finish the report" in message
        assert "current_step_name=write summary" in message

    def test_activate_kernel_dispatch_resets_cached_step_id(self):
        cli = _make_cli()
        cli._kernel_current_step_id = "step_old"

        cli._activate_kernel_dispatch({
            "kernel_session_id": "ks_2",
            "run_id": "run_2",
            "thinker_dispatch_id": "td_2",
        })

        assert cli._kernel_active_run_id == "run_2"
        assert cli._kernel_active_dispatch_id == "td_2"
        assert cli._kernel_current_step_id == ""

    def test_dispatch_user_message_does_not_overwrite_active_dispatch(self):
        import cli as cli_mod

        cli = _make_cli()
        cli._kernel_session_id = "ks_old"
        cli._kernel_active_run_id = "run_old"
        cli._kernel_active_dispatch_id = "td_old"

        resp = MagicMock()
        resp.raise_for_status.return_value = None
        resp.json.return_value = {
            "kernel_session_id": "ks_old",
            "run_id": "run_new",
            "thinker_dispatch_id": "td_new",
        }

        with patch.object(cli, "_kernel_url_from_config", return_value="http://kernel.test"), \
             patch.object(cli_mod.httpx, "post", return_value=resp):
            data = cli._dispatch_kernel_user_message("new request")

        assert data["thinker_dispatch_id"] == "td_new"
        assert cli._kernel_active_run_id == "run_old"
        assert cli._kernel_active_dispatch_id == "td_old"

    def test_claim_kernel_dispatch_claims_and_heartbeats(self):
        cli = _make_cli()
        cli._kernel_session_id = "ks_1"
        cli._kernel_active_dispatch_id = "td_1"
        cli._current_turn_kernel_dispatch = {"task_id": "task_1"}

        with patch.object(cli, "_kernel_url_from_config", return_value="http://kernel.test"), \
             patch("cli.claim_thinker_dispatch", return_value={"dispatch_id": "td_1"}) as mock_claim, \
             patch("cli.heartbeat_thinker_dispatch") as mock_heartbeat:
            cli._claim_kernel_dispatch()

        mock_claim.assert_called_once_with(
            "http://kernel.test",
            dispatch_id="td_1",
            thinker_id="hermes-cli",
            kernel_session_id="ks_1",
            task_id="task_1",
        )
        mock_heartbeat.assert_called_once_with(
            "http://kernel.test",
            dispatch_id="td_1",
        )

    def test_finish_kernel_dispatch_completes_and_clears_active_state(self):
        cli = _make_cli()
        cli._kernel_runtime_session_id = "runtime_session_1"
        cli._kernel_active_run_id = "run_1"
        cli._kernel_active_dispatch_id = "td_1"
        cli._kernel_current_step_id = "step_1"

        with patch.object(cli, "_kernel_url_from_config", return_value="http://kernel.test"), \
             patch("cli.complete_thinker_dispatch") as mock_complete, \
             patch("cli.fail_thinker_dispatch") as mock_fail:
            finished = cli._finish_kernel_dispatch({
                "final_response": "done",
                "failed": False,
                "interrupted": False,
            })

        assert finished is True
        mock_complete.assert_called_once_with(
            "http://kernel.test",
            dispatch_id="td_1",
            session_status="running",
            response_summary="done",
            runtime_refs={"runtime_session_id": "runtime_session_1"},
        )
        mock_fail.assert_not_called()
        assert cli._kernel_active_run_id == ""
        assert cli._kernel_active_dispatch_id == ""
        assert cli._kernel_current_step_id == ""

    def test_finish_kernel_dispatch_marks_interrupted_as_failed(self):
        cli = _make_cli()
        cli._kernel_active_dispatch_id = "td_2"

        with patch.object(cli, "_kernel_url_from_config", return_value="http://kernel.test"), \
             patch("cli.complete_thinker_dispatch") as mock_complete, \
             patch("cli.fail_thinker_dispatch") as mock_fail:
            cli._finish_kernel_dispatch({
                "interrupted": True,
                "interrupt_message": "new request",
            })

        mock_complete.assert_not_called()
        mock_fail.assert_called_once_with(
            "http://kernel.test",
            dispatch_id="td_2",
            error="new request",
            session_status="running",
        )

    def test_tool_start_callback_reports_tool_started(self):
        cli = _make_cli()
        cli._kernel_active_run_id = "run_1"

        with patch.object(cli, "_kernel_submit_event", return_value=True) as mock_submit:
            cli._cli_tool_start_callback("call_1", "web.search", {"q": "kernel"})

        mock_submit.assert_called_once_with(
            "ToolStarted",
            {
                "action_id": "call_1",
                "step_id": "run_1",
                "tool": "web.search",
                "input_summary": '{"q": "kernel"}',
                "runtime_refs": {
                    "tool_call_id": "call_1",
                },
            },
            run_id="run_1",
        )

    def test_tool_start_callback_prefers_in_progress_todo_step_id(self):
        cli = _make_cli()
        cli._kernel_active_run_id = "run_1"
        cli.agent = SimpleNamespace(
            _todo_store=SimpleNamespace(
                read=lambda: [
                    {"id": "step_todo_1", "content": "inspect repo", "status": "in_progress"},
                ]
            )
        )

        with patch.object(cli, "_kernel_submit_event", return_value=True) as mock_submit:
            cli._cli_tool_start_callback("call_1", "web.search", {"q": "kernel"})

        mock_submit.assert_called_once_with(
            "ToolStarted",
            {
                "action_id": "call_1",
                "step_id": "step_todo_1",
                "tool": "web.search",
                "input_summary": '{"q": "kernel"}',
                "runtime_refs": {
                    "tool_call_id": "call_1",
                },
            },
            run_id="run_1",
        )

    def test_tool_complete_callback_reports_tool_completed(self):
        cli = _make_cli()
        cli._kernel_active_run_id = "run_1"

        with patch.object(cli, "_kernel_submit_event", return_value=True) as mock_submit:
            cli._cli_tool_complete_callback(
                "call_1",
                "web.search",
                {"q": "kernel"},
                "found relevant results",
            )

        mock_submit.assert_called_once_with(
            "ToolCompleted",
            {
                "action_id": "call_1",
                "step_id": "run_1",
                "output_summary": "found relevant results",
                "runtime_refs": {
                    "tool_call_id": "call_1",
                },
            },
            run_id="run_1",
        )

    def test_tool_complete_callback_reports_tool_failed(self):
        cli = _make_cli()
        cli._kernel_active_run_id = "run_1"

        with patch("agent.display._detect_tool_failure", return_value=(True, "")), \
             patch.object(cli, "_kernel_submit_event", return_value=True) as mock_submit:
            cli._cli_tool_complete_callback(
                "call_1",
                "browser.open",
                {"url": "https://example.com"},
                "timed out",
            )

        mock_submit.assert_called_once_with(
            "ToolFailed",
            {
                "action_id": "call_1",
                "step_id": "run_1",
                "error": "timed out",
                "runtime_refs": {
                    "tool_call_id": "call_1",
                },
            },
            run_id="run_1",
        )

    def test_reasoning_callback_reports_reasoning_summary(self):
        cli = _make_cli()
        cli._kernel_active_run_id = "run_1"
        cli._kernel_reasoning_last_sent = ""
        cli._kernel_reasoning_last_sent_at = 0.0

        with patch.object(cli, "_kernel_url_from_config", return_value="http://kernel.test"), \
             patch.object(cli, "_kernel_submit_event", return_value=True) as mock_submit:
            callback = cli._build_reasoning_callback()
            assert callback is not None
            callback("  I'll inspect the repo first.  ")

        mock_submit.assert_called_once()
        args, kwargs = mock_submit.call_args
        assert args[0] == "ReasoningSummary"
        payload = args[1]
        assert kwargs["run_id"] == "run_1"
        assert payload["summary"] == "I'll inspect the repo first."
        assert payload["reasoning_id"].startswith("reason_")

    def test_kernel_submit_turn_result_reports_completed_terminal_events(self):
        cli = _make_cli()
        cli._kernel_session_id = "ks_1"
        cli._kernel_active_run_id = "run_1"

        with patch.object(cli, "_kernel_submit_event", return_value=True) as mock_submit:
            cli._kernel_submit_turn_result({
                "final_response": "done",
                "failed": False,
                "interrupted": False,
                "error": "",
            })

        mock_submit.assert_has_calls([
            call(
                "RawResultAvailable",
                {
                    "result_id": "run_1",
                    "ref": "run_1",
                    "status": "completed",
                    "summary": "done",
                    "error": "",
                },
                run_id="run_1",
            ),
            call(
                "TaskCompleted",
                {"step_id": "run_1"},
                run_id="run_1",
            ),
        ])

    def test_kernel_submit_turn_result_prefers_in_progress_todo_step_id(self):
        cli = _make_cli()
        cli._kernel_session_id = "ks_1"
        cli._kernel_active_run_id = "run_1"
        cli.agent = SimpleNamespace(
            _todo_store=SimpleNamespace(
                read=lambda: [
                    {"id": "step_todo_9", "content": "write tests", "status": "in_progress"},
                ]
            )
        )

        with patch.object(cli, "_kernel_submit_event", return_value=True) as mock_submit:
            cli._kernel_submit_turn_result({
                "final_response": "done",
                "failed": False,
                "interrupted": False,
                "error": "",
            })

        mock_submit.assert_has_calls([
            call(
                "RawResultAvailable",
                {
                    "result_id": "run_1",
                    "ref": "run_1",
                    "status": "completed",
                    "summary": "done",
                    "error": "",
                },
                run_id="run_1",
            ),
            call(
                "TaskCompleted",
                {"step_id": "step_todo_9"},
                run_id="run_1",
            ),
        ])

    def test_kernel_submit_turn_result_reports_interrupted_task_failed(self):
        cli = _make_cli()
        cli._kernel_session_id = "ks_1"
        cli._kernel_active_run_id = "run_1"

        with patch.object(cli, "_kernel_submit_event", return_value=True) as mock_submit:
            cli._kernel_submit_turn_result({
                "final_response": "",
                "failed": False,
                "interrupted": True,
                "interrupt_message": "redirected by user",
                "error": "",
            })

        mock_submit.assert_has_calls([
            call(
                "RawResultAvailable",
                {
                    "result_id": "run_1",
                    "ref": "run_1",
                    "status": "interrupted",
                    "summary": "",
                    "error": "",
                },
                run_id="run_1",
            ),
            call(
                "TaskFailed",
                {"step_id": "run_1", "error": "redirected by user"},
                run_id="run_1",
            ),
        ])


class TestKernelDispatchConsumption:
    def test_chat_returns_kernel_response_without_initializing_agent(self):
        cli = _make_cli()
        cli._ensure_runtime_credentials = MagicMock(return_value=True)
        cli._begin_kernel_turn = MagicMock(
            side_effect=lambda _msg: setattr(
                cli,
                "_current_turn_kernel_dispatch",
                {
                    "action": "respond_from_kernel",
                    "requires_thinker": False,
                    "kernel_response": "当前任务进行到第 2 步",
                },
            )
        )
        cli._init_agent = MagicMock()

        with patch("cli._cprint") as mock_cprint:
            response = cli.chat("现在进度如何")

        assert response == "当前任务进行到第 2 步"
        cli._init_agent.assert_not_called()
        assert mock_cprint.call_count <= 1

    def test_chat_passes_resume_context_as_system_message(self):
        cli = _make_cli()
        cli._ensure_runtime_credentials = MagicMock(return_value=True)
        cli._active_agent_route_signature = "sig"
        cli._begin_kernel_turn = MagicMock(
            side_effect=lambda _msg: setattr(
                cli,
                "_current_turn_kernel_dispatch",
                {
                    "action": "interrupt_and_replan",
                    "requires_thinker": True,
                    "resume_context": {
                        "task_id": "task_9",
                        "goal": "finish the report",
                        "current_step": "step_2",
                        "current_step_name": "write summary",
                    },
                },
            )
        )
        cli._resolve_turn_agent_config = MagicMock(
            return_value={
                "signature": "sig",
                "model": "demo-model",
                "runtime": {},
                "request_overrides": None,
            }
        )
        cli._init_agent = MagicMock(return_value=True)
        cli._reset_stream_state = MagicMock()
        cli._flush_stream = MagicMock()
        cli._flush_credit_notices = MagicMock()
        cli._invalidate = MagicMock()
        cli._kernel_submit_turn_result = MagicMock()
        cli._complete_kernel_run = MagicMock()
        cli._voice_speak_response_async = MagicMock()
        cli._scrollback_box_width = MagicMock(return_value=80)
        cli.agent = MagicMock()
        cli.agent.run_conversation.return_value = {
            "final_response": "done",
            "messages": [{"role": "assistant", "content": "done"}],
            "completed": True,
            "failed": False,
            "partial": False,
            "interrupted": False,
            "response_previewed": False,
        }

        with patch("cli.ChatConsole") as mock_console, \
             patch("cli.Panel", MagicMock()), \
             patch("cli._render_final_assistant_content", return_value="done"), \
             patch("cli.rich_box", SimpleNamespace(HORIZONTALS=object())), \
             patch("cli.cleanup_stale_async_clients", create=True), \
             patch("cli.time.sleep", return_value=None), \
             patch("cli.sys.stdout.flush", return_value=None):
            mock_console.return_value.print = MagicMock()
            response = cli.chat("继续刚才的任务")

        assert response == "done"
        _, kwargs = cli.agent.run_conversation.call_args
        assert kwargs["system_message"].startswith("[Kernel resume context]")
        assert "task_id=task_9" in kwargs["system_message"]
        assert "goal=finish the report" in kwargs["system_message"]


class TestPromptToolkitTerminalCompatibility:
    def test_lf_enter_binds_to_submit_handler_posix(self):
        """Some thin PTYs deliver Enter as LF/c-j instead of CR/enter.

        On a bare local POSIX TTY (no SSH/WSL/WT/Ghostty) we keep c-j → submit so
        Enter works on thin PTYs (docker exec, certain ssh configurations).
        On Windows, WSL, SSH sessions, Windows Terminal, and Ghostty we leave c-j
        unbound here so it can be used as the Ctrl+Enter newline keystroke
        without conflicting with submit. See issue #22379.
        """
        import sys as _sys
        import os as _os
        from unittest.mock import patch as _patch
        from prompt_toolkit.key_binding import KeyBindings

        from cli import _bind_prompt_submit_keys

        def submit_handler(event):
            return None

        # Bare local POSIX (no SSH/WSL markers): both enter and c-j submit.
        with _patch.object(_sys, "platform", "linux"), \
             _patch.dict(_os.environ, {}, clear=True), \
             _patch("builtins.open", side_effect=OSError("no /proc")):
            kb = KeyBindings()
            _bind_prompt_submit_keys(kb, submit_handler)
            bindings = {tuple(key.value for key in binding.keys): binding.handler for binding in kb.bindings}
            assert bindings[("c-m",)] is submit_handler
            assert bindings[("c-j",)] is submit_handler

        # POSIX over SSH: c-j stays free so Ctrl+Enter (sent as LF by
        # Windows Terminal / Kitty / mintty over SSH) inserts a newline.
        with _patch.object(_sys, "platform", "linux"), \
             _patch.dict(_os.environ, {"SSH_CONNECTION": "1.2.3.4 5 6.7.8.9 22"}, clear=True), \
             _patch("builtins.open", side_effect=OSError("no /proc")):
            kb = KeyBindings()
            _bind_prompt_submit_keys(kb, submit_handler)
            bindings = {tuple(key.value for key in binding.keys): binding.handler for binding in kb.bindings}
            assert bindings[("c-m",)] is submit_handler
            assert ("c-j",) not in bindings

        # Ghostty through tmux: TERM_PROGRAM is tmux, but Ghostty exports a
        # stable env marker. Keep c-j free so Ctrl+J inserts a newline.
        with _patch.object(_sys, "platform", "linux"), \
             _patch.dict(_os.environ, {"TERM": "tmux-256color", "TERM_PROGRAM": "tmux", "GHOSTTY_RESOURCES_DIR": "/usr/share/ghostty"}, clear=True), \
             _patch("builtins.open", side_effect=OSError("no /proc")):
            kb = KeyBindings()
            _bind_prompt_submit_keys(kb, submit_handler)
            bindings = {tuple(key.value for key in binding.keys): binding.handler for binding in kb.bindings}
            assert bindings[("c-m",)] is submit_handler
            assert ("c-j",) not in bindings

        # Windows: only enter submits; c-j is free for the newline binding
        # added separately in the prompt setup.
        with _patch.object(_sys, "platform", "win32"):
            kb = KeyBindings()
            _bind_prompt_submit_keys(kb, submit_handler)
            bindings = {tuple(key.value for key in binding.keys): binding.handler for binding in kb.bindings}
            assert bindings[("c-m",)] is submit_handler
            assert ("c-j",) not in bindings

    def test_cpr_warning_callback_is_disabled(self):
        from cli import _disable_prompt_toolkit_cpr_warning

        renderer = SimpleNamespace(cpr_not_supported_callback=lambda: None)
        app = SimpleNamespace(renderer=renderer)

        _disable_prompt_toolkit_cpr_warning(app)

        assert renderer.cpr_not_supported_callback is None


class TestSingleQueryState:
    def test_voice_and_interrupt_state_initialized_before_run(self):
        """Single-query mode calls chat() without going through run()."""
        cli = _make_cli()
        assert cli._voice_tts is False
        assert cli._voice_mode is False
        assert cli._voice_tts_done.is_set()
        assert hasattr(cli, "_interrupt_queue")
        assert hasattr(cli, "_pending_input")


class TestHistoryDisplay:
    def test_history_numbers_only_visible_messages_and_summarizes_tools(self, capsys):
        cli = _make_cli()
        cli.conversation_history = [
            {"role": "system", "content": "system prompt"},
            {"role": "user", "content": "Hello"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "call_1"}, {"id": "call_2"}],
            },
            {"role": "tool", "content": "tool output 1"},
            {"role": "tool", "content": "tool output 2"},
            {"role": "assistant", "content": "All set."},
            {"role": "user", "content": "A" * 250},
        ]

        cli.show_history()
        output = capsys.readouterr().out

        assert "[You #1]" in output
        assert "[Hermes #2]" in output
        assert "(requested 2 tool calls)" in output
        assert "[Tools]" in output
        assert "(2 tool messages hidden)" in output
        assert "[Hermes #3]" in output
        assert "[You #4]" in output
        assert "[You #5]" not in output
        assert "A" * 250 in output
        assert "A" * 250 + "..." not in output

    def test_history_shows_recent_sessions_when_current_chat_is_empty(self, capsys):
        cli = _make_cli()
        cli.session_id = "current"
        cli._session_db = MagicMock()
        cli._session_db.list_sessions_rich.return_value = [
            {
                "id": "current",
                "title": "Current",
                "preview": "Current preview",
                "last_active": 0,
            },
            {
                "id": "20260401_201329_d85961",
                "title": "Checking Running Hermes Agent",
                "preview": "check running gateways for hermes agent",
                "last_active": 0,
            },
        ]

        cli.show_history()
        output = capsys.readouterr().out

        assert "No messages in the current chat yet" in output
        assert "Checking Running Hermes Agent" in output
        assert "20260401_201329_d85961" in output
        assert "/resume" in output
        assert "Current preview" not in output

    def test_resume_without_target_lists_recent_sessions(self, capsys):
        cli = _make_cli()
        cli.session_id = "current"
        cli._session_db = MagicMock()
        cli._session_db.list_sessions_rich.return_value = [
            {
                "id": "current",
                "title": "Current",
                "preview": "Current preview",
                "last_active": 0,
            },
            {
                "id": "20260401_201329_d85961",
                "title": "Checking Running Hermes Agent",
                "preview": "check running gateways for hermes agent",
                "last_active": 0,
            },
        ]

        cli._handle_resume_command("/resume")
        output = capsys.readouterr().out

        assert "Recent sessions" in output
        assert "Checking Running Hermes Agent" in output
        assert "Use /resume" in output
        assert "session title" in output

    def test_resume_updates_hermes_session_id_env_and_context(self, tmp_path):
        from gateway.session_context import _UNSET, _VAR_MAP, get_session_env
        from hermes_state import SessionDB

        cli = _make_cli()
        cli.session_id = "current_session"
        cli.conversation_history = []
        cli.agent = None
        cli._session_db = SessionDB(db_path=tmp_path / "state.db")
        cli._session_db.create_session("current_session", "cli")
        cli._session_db.create_session("target_session", "cli")
        cli._session_db.append_message("target_session", "user", "hello from resumed session")

        os.environ["HERMES_SESSION_ID"] = "current_session"
        _VAR_MAP["HERMES_SESSION_ID"].set("current_session")

        try:
            cli._handle_resume_command("/resume target_session")

            assert cli.session_id == "target_session"
            assert os.environ["HERMES_SESSION_ID"] == "target_session"
            assert get_session_env("HERMES_SESSION_ID") == "target_session"
        finally:
            cli._session_db.close()
            os.environ.pop("HERMES_SESSION_ID", None)
            _VAR_MAP["HERMES_SESSION_ID"].set(_UNSET)

    def test_resume_list_shows_full_long_titles(self, capsys):
        """Long session titles render in full in the /resume table — not
        truncated to 30 chars (fixes #14082)."""
        cli = _make_cli()
        cli.session_id = "current"
        cli._session_db = MagicMock()
        long_title = "Salvage BytePlus Volcengine PR With Fixes"
        cli._session_db.list_sessions_rich.return_value = [
            {
                "id": "current",
                "title": "Current",
                "preview": "Current preview",
                "last_active": 0,
            },
            {
                "id": "20260401_201329_d85961",
                "title": long_title,
                "preview": "fix byteplus pr and resume",
                "last_active": 0,
            },
        ]

        cli._handle_resume_command("/resume")
        output = capsys.readouterr().out

        assert long_title in output
        assert "20260401_201329_d85961" in output

    def test_sessions_command_no_args_lists_recent_sessions(self, capsys):
        """/sessions with no args prints the recent-sessions table (TUI parity).

        Regression test: `sessions` was registered in the central command
        registry and surfaced by /help and tab-completion, but the classic
        CLI dispatcher had no elif branch for it, so the canonical name fell
        through and printed `Unknown command: sessions`.
        """
        cli = _make_cli()
        cli.session_id = "current"
        cli._session_db = MagicMock()
        cli._session_db.list_sessions_rich.return_value = [
            {
                "id": "20260401_201329_d85961",
                "title": "Checking Running Hermes Agent",
                "preview": "check running gateways for hermes agent",
                "last_active": 0,
            },
        ]

        # Drive it through the public dispatcher to also lock in the
        # process_command wiring, not just the handler in isolation.
        cli.process_command("/sessions")
        output = capsys.readouterr().out

        assert "Unknown command" not in output
        assert "Recent sessions" in output
        assert "Checking Running Hermes Agent" in output
        assert "20260401_201329_d85961" in output

    def test_sessions_list_subcommand_lists_recent_sessions(self, capsys):
        """/sessions list is an explicit alias for the no-arg list view."""
        cli = _make_cli()
        cli.session_id = "current"
        cli._session_db = MagicMock()
        cli._session_db.list_sessions_rich.return_value = [
            {
                "id": "20260401_201329_d85961",
                "title": "Checking Running Hermes Agent",
                "preview": "check running gateways for hermes agent",
                "last_active": 0,
            },
        ]

        cli.process_command("/sessions list")
        output = capsys.readouterr().out

        assert "Unknown command" not in output
        assert "Recent sessions" in output
        assert "Checking Running Hermes Agent" in output

    def test_sessions_with_target_delegates_to_resume(self):
        """/sessions <id_or_title> behaves identically to /resume <id_or_title>.

        We intercept `_handle_resume_command` rather than the full resume
        machinery (which would otherwise require simulating an entire session
        switch). The contract under test is the dispatch wiring.
        """
        cli = _make_cli()
        with patch.object(cli, "_handle_resume_command") as mock_resume:
            cli.process_command("/sessions Checking Running Hermes Agent")

        mock_resume.assert_called_once_with(
            "/resume Checking Running Hermes Agent"
        )

    def test_sessions_command_is_dispatched(self):
        """/sessions must hit _handle_sessions_command, not fall through.

        Direct test that the process_command elif chain routes the canonical
        name to the handler. Without this wiring, /sessions printed
        `Unknown command: sessions` even though it was a registered command.
        """
        cli = _make_cli()
        cli._session_db = None  # exercise the no-db path too

        with patch.object(cli, "_handle_sessions_command") as mock_handler:
            cli.process_command("/sessions")

        mock_handler.assert_called_once()
        called_with = mock_handler.call_args.args[0]
        assert called_with.lower().startswith("/sessions")


class TestRootLevelProviderOverride:
    """Root-level provider/base_url in config.yaml must NOT override model.provider."""

    def test_model_provider_wins_over_root_provider(self, tmp_path, monkeypatch):
        """model.provider takes priority — root-level provider is only a fallback."""
        import yaml

        hermes_home = tmp_path / ".hermes"
        hermes_home.mkdir()
        monkeypatch.setenv("HERMES_HOME", str(hermes_home))

        config_path = hermes_home / "config.yaml"
        config_path.write_text(yaml.safe_dump({
            "provider": "opencode-go",  # stale root-level key
            "model": {
                "default": "google/gemini-3-flash-preview",
                "provider": "openrouter",  # correct canonical key
            },
        }))

        import cli
        monkeypatch.setattr(cli, "_hermes_home", hermes_home)
        cfg = cli.load_cli_config()

        assert cfg["model"]["provider"] == "openrouter"

    def test_root_provider_used_as_fallback_when_model_provider_missing(self, tmp_path, monkeypatch):
        """Legacy root-level provider still populates model.provider in the CLI loader."""
        import yaml

        hermes_home = tmp_path / ".hermes"
        hermes_home.mkdir()
        monkeypatch.setenv("HERMES_HOME", str(hermes_home))

        config_path = hermes_home / "config.yaml"
        config_path.write_text(yaml.safe_dump({
            "provider": "opencode-go",  # stale root key
            "model": {
                "default": "google/gemini-3-flash-preview",
                # no explicit model.provider — defaults provide "auto"
            },
        }))

        import cli
        monkeypatch.setattr(cli, "_hermes_home", hermes_home)
        cfg = cli.load_cli_config()

        assert cfg["model"]["provider"] == "opencode-go"

    def test_root_base_url_used_as_fallback_when_model_base_url_missing(self, tmp_path, monkeypatch):
        """Legacy root-level base_url still populates model.base_url in the CLI loader."""
        import yaml

        hermes_home = tmp_path / ".hermes"
        hermes_home.mkdir()
        monkeypatch.setenv("HERMES_HOME", str(hermes_home))

        config_path = hermes_home / "config.yaml"
        config_path.write_text(yaml.safe_dump({
            "base_url": "https://example.com/v1",
            "model": {
                "default": "google/gemini-3-flash-preview",
            },
        }))

        import cli
        monkeypatch.setattr(cli, "_hermes_home", hermes_home)
        cfg = cli.load_cli_config()

        assert cfg["model"]["base_url"] == "https://example.com/v1"

    def test_normalize_root_model_keys_moves_to_model(self):
        """_normalize_root_model_keys migrates root keys into model section."""
        from hermes_cli.config import _normalize_root_model_keys

        config = {
            "provider": "opencode-go",
            "base_url": "https://example.com/v1",
            "model": {
                "default": "some-model",
            },
        }
        result = _normalize_root_model_keys(config)
        # Root keys removed
        assert "provider" not in result
        assert "base_url" not in result
        # Migrated into model section
        assert result["model"]["provider"] == "opencode-go"
        assert result["model"]["base_url"] == "https://example.com/v1"

    def test_normalize_root_model_keys_does_not_override_existing(self):
        """Existing model.provider is never overridden by root-level key."""
        from hermes_cli.config import _normalize_root_model_keys

        config = {
            "provider": "stale-provider",
            "model": {
                "default": "some-model",
                "provider": "correct-provider",
            },
        }
        result = _normalize_root_model_keys(config)
        assert result["model"]["provider"] == "correct-provider"
        assert "provider" not in result  # root key still cleaned up

    def test_normalize_root_context_length_migrates_to_model(self):
        """Root-level context_length is migrated into the model section."""
        from hermes_cli.config import _normalize_root_model_keys

        config = {
            "context_length": 128000,
            "model": {
                "default": "my-model",
            },
        }
        result = _normalize_root_model_keys(config)
        assert result["model"]["context_length"] == 128000
        assert "context_length" not in result  # root key cleaned up

    def test_normalize_root_context_length_does_not_override_existing(self):
        """Existing model.context_length is not overridden by root-level key."""
        from hermes_cli.config import _normalize_root_model_keys

        config = {
            "context_length": 256000,
            "model": {
                "default": "my-model",
                "context_length": 128000,
            },
        }
        result = _normalize_root_model_keys(config)
        assert result["model"]["context_length"] == 128000  # preserved
        assert "context_length" not in result  # root key still cleaned up

    def test_normalize_root_context_length_with_string_model(self):
        """Root-level context_length is migrated even when model is a string."""
        from hermes_cli.config import _normalize_root_model_keys

        config = {
            "context_length": 128000,
            "model": "my-model",
        }
        result = _normalize_root_model_keys(config)
        assert isinstance(result["model"], dict)
        assert result["model"]["default"] == "my-model"
        assert result["model"]["context_length"] == 128000
        assert "context_length" not in result


class TestProviderResolution:
    def test_api_key_is_string_or_none(self):
        cli = _make_cli()
        assert cli.api_key is None or isinstance(cli.api_key, str)

    def test_base_url_is_string(self):
        cli = _make_cli()
        assert isinstance(cli.base_url, str)
        assert cli.base_url.startswith("http")

    def test_model_is_string(self):
        cli = _make_cli()
        assert isinstance(cli.model, str)
        assert isinstance(cli.model, str) and '/' in cli.model
