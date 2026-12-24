# Copyright 2026 Juan Pablo de la Cruz Gutiérrez
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import llm
import sqlite_utils
from IPython.core.error import UsageError
from IPython.core.interactiveshell import InteractiveShell
from llm.migrations import migrate

from ipyllm import load_ipython_extension, unload_ipython_extension
from ipyllm.diagnostics import _truncate_command_output
from ipyllm.magics import IpyllmMagics, _display_response, _display_tool_result
from ipyllm.outcomes import (
    EXECUTION_FAILED,
    INTERNAL_ERROR,
    INVALID_ARGUMENT,
    OK,
    PERMISSION_DENIED,
    RESOURCE_MISSING,
    TRUNCATED,
    ToolOutcome,
)
from ipyllm.recorder import _read_saved_requests


class FakeResponse:
    def __init__(self, text="model response", *, input=0, output=0):
        self._text = text
        self._input = input
        self._output = output

    def text(self):
        return self._text

    def stream_events(self):
        yield SimpleNamespace(type="text", chunk=self._text)

    def usage(self):
        return SimpleNamespace(input=self._input, output=self._output)


class FakeChainResponse:
    def __init__(self, responses):
        self._responses = responses

    def responses(self):
        return iter(self._responses)

    def stream_events(self):
        for response in self._responses:
            yield from response.stream_events()

    def usage(self):
        return SimpleNamespace(
            input=sum(r.usage().input for r in self._responses),
            output=sum(r.usage().output for r in self._responses),
        )


class FakeConversation:
    def __init__(self, **kwargs):
        self.options = kwargs
        self.prompt = None
        self.system = None
        self.model = SimpleNamespace(model_id="fake-model")
        self.next_tokens = (0, 0)  # (input, output) for the next chain() call

    def chain(self, prompt, *, system, fragments=None, attachments=None, chain_limit=None):
        self.prompt = prompt
        self.system = system
        self.fragments = fragments
        self.attachments = attachments
        self.chain_limit = chain_limit
        input_tokens, output_tokens = self.next_tokens
        return FakeResponse(input=input_tokens, output=output_tokens)


class FakeModel:
    def conversation(self, **kwargs):
        self.created_conversation = FakeConversation(**kwargs)
        return self.created_conversation


class FakeLoggableResponse(FakeResponse):
    """A chain response carrying the llm logging API (per-round hook)."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.logged_to = None

    def log_to_db(self, db):
        self.logged_to = db

    def on_response(self, callback):
        # A real chain fires the callback as each round completes while the
        # consumer drives it; the fake prompt completes immediately.
        callback(self)


@contextmanager
def _color_state(on: bool):
    """Force deterministic color detection by controlling NO_COLOR/FORCE_COLOR."""
    saved = {
        key: os.environ.get(key)
        for key in ("NO_COLOR", "FORCE_COLOR")
        if key in os.environ
    }
    os.environ.pop("NO_COLOR", None)
    os.environ.pop("FORCE_COLOR", None)
    if on:
        os.environ["FORCE_COLOR"] = "1"
    else:
        os.environ["NO_COLOR"] = "1"
    try:
        yield
    finally:
        os.environ.pop("NO_COLOR", None)
        os.environ.pop("FORCE_COLOR", None)
        for key, value in saved.items():
            if value is not None:
                os.environ[key] = value


class IpyllmMagicsTests(unittest.TestCase):
    def setUp(self):
        self.shell = InteractiveShell.instance()
        self.shell.user_ns["visible_test_value"] = [1, 2, 3]
        self.shell.user_ns["_hidden_test_value"] = "secret"
        self.magics = IpyllmMagics(self.shell)
        self.fake_model = FakeModel()
        self.model_patcher = patch(
            "ipyllm.magics.llm.get_model", return_value=self.fake_model
        )
        self.get_model = self.model_patcher.start()
        self.addCleanup(self.model_patcher.stop)

    def tearDown(self):
        self.shell.user_ns.pop("visible_test_value", None)
        self.shell.user_ns.pop("_hidden_test_value", None)

    def test_extension_registers_magic(self):
        load_ipython_extension(self.shell)
        self.assertIsNotNone(self.shell.find_line_magic("llm"))
        unload_ipython_extension(self.shell)
        self.assertIsNone(self.shell.find_line_magic("llm"))

    def test_prompt_includes_only_namespace_names_and_types(self):
        self.magics.llm("Tell me about visible_test_value")

        prompt = self.fake_model.created_conversation.prompt
        self.assertIn("visible_test_value: list", prompt)
        self.assertNotIn("[1, 2, 3]", prompt)
        self.assertNotIn("_hidden_test_value", prompt)
        self.assertIn("Tell me about visible_test_value", prompt)
        tools = self.fake_model.created_conversation.options["tools"]
        self.assertEqual([tool.__name__ for tool in tools][-1], "execute_code")
        for tool in tools:
            llm.Tool.function(tool)

    def test_model_request_executes_in_live_namespace(self):
        response = self.magics.execute_code("visible_test_value.append(4)")

        self.assertEqual(self.shell.user_ns["visible_test_value"], [1, 2, 3, 4])
        self.assertEqual(response, "Execution completed successfully.")

    def test_successful_execution_output_remains_visible(self):
        stdout = StringIO()
        with redirect_stdout(stdout):
            response = self.magics.execute_code("print('visible output')")

        # Visible in the tool result the panel renders — not as a raw replay.
        self.assertIn("visible output", response)
        self.assertEqual(stdout.getvalue(), "")

    def test_execution_errors_are_returned_to_the_model(self):
        stdout = StringIO()
        stderr = StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            response = self.magics.execute_code("raise ValueError('broken')")

        self.assertIn("Execution failed: ValueError: broken", response)
        self.assertNotIn("ValueError", stdout.getvalue())
        self.assertNotIn("ValueError", stderr.getvalue())

    def test_execution_error_includes_bounded_traceback_tail(self):
        stdout = StringIO()
        stderr = StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            response = self.magics.execute_code("def f(x):\n    return x[5]\nf([1, 2])")

        self.assertIn("Execution failed: IndexError", response)
        # The model gets the fault's location (frame + line), not just the message.
        self.assertIn("Traceback", response)
        self.assertIn("in f", response)
        self.assertIn("return x[5]", response)
        # The signal stays bounded and is routed to the model, not the terminal.
        self.assertLessEqual(len(response), 3000)
        self.assertNotIn("IndexError", stdout.getvalue() + stderr.getvalue())

    def test_debug_mode_displays_execution_tracebacks(self):
        self.magics.debug = True
        stdout = StringIO()
        stderr = StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            response = self.magics.execute_code("raise ValueError('broken')")

        self.assertIn("Execution failed: ValueError: broken", response)
        output = stdout.getvalue() + stderr.getvalue()
        self.assertIn("Traceback", output)
        self.assertIn("broken", output)

    def test_execution_returns_captured_output_to_the_model(self):
        stdout = StringIO()
        stderr = StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            response = self.magics.execute_code(
                "print('to stdout')\nimport sys\nprint('to stderr', file=sys.stderr)"
            )

        self.assertIn("--- stdout ---", response)
        self.assertIn("to stdout", response)
        self.assertIn("--- stderr ---", response)
        self.assertIn("to stderr", response)
        # The panel is the only surface: no raw replay to the terminal.
        self.assertEqual(stdout.getvalue(), "")
        self.assertEqual(stderr.getvalue(), "")

    def test_execution_returns_last_expression_without_out_prompt_duplication(self):
        stdout = StringIO()
        stderr = StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            response = self.magics.execute_code("6 * 7")

        self.assertIn("--- result ---", response)
        self.assertIn("42", response)
        self.assertNotIn("Out[", response)
        # No raw replay: the result section is the only copy of the value.
        self.assertEqual(stdout.getvalue(), "")

    def test_execution_output_is_bounded_and_reports_omission(self):
        stdout = StringIO()
        stderr = StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            response = self.magics.execute_code("print('x' * 20_000)")

        self.assertLessEqual(len(response), 4_200)
        self.assertIn("characters omitted", response)
        self.assertIn("code: truncated", response)
        # No raw replay: the bounded result is the only copy.
        self.assertEqual(stdout.getvalue(), "")

    def test_execution_output_containing_omitted_phrase_is_not_partial(self):
        # User output that merely says "characters omitted" must not be
        # misread as truncation; only the truncation flag counts.
        stdout = StringIO()
        with redirect_stdout(stdout):
            response = self.magics.execute_code("print('characters omitted')")
        self.assertNotIn("code: truncated", response)
        self.assertIn("characters omitted", response)

    def test_describe_object_string_pagination(self):
        self.shell.user_ns["long_text"] = "abcdefgh" * 3_000
        self.addCleanup(self.shell.user_ns.pop, "long_text", None)

        first = self.magics.describe_object("long_text", detail="full")
        self.assertIn("showing chars 0-12000 of 24000", first)
        self.assertIn("offset=12000", first)

        second = self.magics.describe_object("long_text", detail="full", offset=12000)
        self.assertIn("showing chars 12000-24000 of 24000", second)
        self.assertNotIn("omitted", second)

    def test_debug_command_can_be_toggled_and_validates_values(self):
        self.assertFalse(self.magics.debug)
        self.magics._handle_command("--debug on")
        self.assertTrue(self.magics.debug)
        self.magics._handle_command("--debug off")
        self.assertFalse(self.magics.debug)

        with self.assertRaises(UsageError):
            self.magics._handle_command("--debug sometimes")

    def test_describe_object_unknown_variable(self):
        response = self.magics.describe_object("does_not_exist")
        self.assertIn("No visible user variable", response)

    def test_describe_object_fallback_is_bounded(self):
        class LargeRepresentation:
            def __repr__(self):
                return "x" * 10_000

        self.shell.user_ns["large_test_value"] = LargeRepresentation()
        self.addCleanup(self.shell.user_ns.pop, "large_test_value", None)

        response = self.magics.describe_object("large_test_value")
        self.assertIn("LargeRepresentation", response)
        self.assertLess(len(response), 5_000)

    def test_describe_object_progressive_numpy(self):
        import numpy as np

        self.shell.user_ns["array_test"] = np.arange(24.0).reshape(4, 6)
        self.addCleanup(self.shell.user_ns.pop, "array_test", None)

        summary = self.magics.describe_object("array_test")
        detail = self.magics.describe_object("array_test", detail="detail")
        full = self.magics.describe_object("array_test", detail="full")

        self.assertIn("shape=[4, 6]", summary)
        self.assertNotIn("stats:", summary)
        self.assertIn("stats:", detail)
        self.assertIn("sample:", full)
        self.assertGreaterEqual(len(detail), len(summary))
        self.assertGreaterEqual(len(full), len(detail))

    def test_describe_object_pandas_float_stats(self):
        import pandas as pd

        self.shell.user_ns["frame_test"] = pd.DataFrame(
            {"x": [1.0, 2.0, 3.0, 100.0], "y": [1.0, 2.0, None, 4.0]}
        )
        self.addCleanup(self.shell.user_ns.pop, "frame_test", None)

        summary = self.magics.describe_object("frame_test")
        detail = self.magics.describe_object("frame_test", detail="detail")

        self.assertIn("DataFrame shape=(4, 2)", summary)
        self.assertNotIn("mean=", summary)
        self.assertIn("mean=", detail)
        self.assertIn("outlier_fence=", detail)
        self.assertIn("missing=1", detail)

    def test_describe_object_invalid_detail_is_invalid_argument(self):
        self.shell.user_ns["scalar_test"] = 3.5
        self.addCleanup(self.shell.user_ns.pop, "scalar_test", None)

        response = self.magics.describe_object("scalar_test", detail="nonsense")
        self.assertIn("code: invalid_argument", response)
        self.assertNotIn("float", response)
        # Negative offsets are rejected the same way.
        response = self.magics.describe_object(
            "scalar_test", detail="summary", offset=-1
        )
        self.assertIn("code: invalid_argument", response)

    def test_describe_object_is_registered_tool(self):
        self.magics.llm("hello")
        tools = {
            tool.__name__
            for tool in self.fake_model.created_conversation.options["tools"]
        }
        self.assertIn("describe_object", tools)
        self.assertNotIn("inspect_variable", tools)

    def test_history_range_is_read_and_bounded(self):
        history = self.shell.history_manager
        entries = [(1, number, f"value = {number}") for number in range(40)]
        with patch.object(
            history, "get_range_by_str", return_value=iter(entries)
        ) as get_range:
            response = self.magics.get_history("1-40")

        get_range.assert_called_once_with("1-40", raw=True)
        self.assertIn("In [1:0]:", response)
        self.assertNotIn("In [1:30]:", response)

    def test_history_over_cap_is_partial(self):
        history = self.shell.history_manager
        entries = [(1, number, "x" * 2_000) for number in range(30)]
        with patch.object(
            history, "get_range_by_str", return_value=iter(entries)
        ):
            response = self.magics.get_history("1-30")
        self.assertIn("code: truncated", response)
        self.assertIn("(earlier history truncated)", response)

    def test_approval_mode_requires_exact_yes(self):
        self.magics.require_approval = True
        call = SimpleNamespace(name="execute_code", arguments={"code": "x = 1"})

        with patch("builtins.input", return_value="no"):
            with self.assertRaises(llm.CancelToolCall):
                self.magics._before_tool_call(None, call)
        with patch("builtins.input", return_value="yes"):
            self.magics._before_tool_call(None, call)

    def test_approval_can_be_overridden_and_commands_validate(self):
        self.magics.require_approval = True
        self.magics._handle_command("--approval off")
        self.assertFalse(self.magics._current_approval_policy())

        with self.assertRaises(UsageError):
            self.magics._handle_command("--approval sometimes")

    def test_chain_limit_defaults_to_ten_and_is_passed_to_model(self):
        self.magics.llm("Do a small task.")
        conversation = self.fake_model.created_conversation
        self.assertEqual(conversation.chain_limit, 10)

        self.magics._handle_command("--chain-limit 25")
        self.magics.llm("Continue with a larger task.")
        self.assertEqual(conversation.chain_limit, 25)

    def test_chain_limit_must_be_a_positive_integer(self):
        for value in ("0", "-2", "many"):
            with self.subTest(value=value), self.assertRaisesRegex(
                UsageError, "positive integer"
            ):
                self.magics._handle_command(f"--chain-limit {value}")

    def test_help_command_does_not_send_a_prompt(self):
        self.assertTrue(self.magics._handle_command("--help"))
        self.assertIsNone(self.magics._conversation)

    def test_response_display_shows_reasoning_then_answer(self):
        class ReasoningResponse:
            def stream_events(self):
                yield SimpleNamespace(type="reasoning", chunk="thinking about it")
                yield SimpleNamespace(type="text", chunk="the final answer")

        stdout = StringIO()
        with redirect_stdout(stdout):
            _display_response(ReasoningResponse())

        output = stdout.getvalue()
        self.assertIn("thinking about it", output)
        self.assertIn("the final answer", output)
        # The model's reasoning is shown before its answer.
        self.assertLess(output.index("thinking about it"), output.index("the final answer"))

    def test_response_display_plain_when_color_disabled(self):
        class PlainResponse:
            def stream_events(self):
                yield SimpleNamespace(type="reasoning", chunk="thinking")
                yield SimpleNamespace(type="text", chunk="the answer")

        stdout = StringIO()
        with redirect_stdout(stdout), _color_state(False):
            _display_response(PlainResponse())

        output = stdout.getvalue()
        self.assertNotIn("\x1b[2m", output)
        self.assertIn("thinking", output)
        self.assertIn("the answer", output)

    def test_display_response_returns_single_round_usage(self):
        response = FakeResponse(text="done", input=12, output=4)

        stdout = StringIO()
        with redirect_stdout(stdout), _color_state(False):
            result = _display_response(response)

        self.assertEqual(result, (12, 4))

    def test_display_response_sums_all_chain_rounds(self):
        first = FakeResponse(text="Let me check.", input=10, output=5)
        second = FakeResponse(text="It is done.", input=7, output=3)
        chain = FakeChainResponse([first, second])

        stdout = StringIO()
        with redirect_stdout(stdout), _color_state(False):
            result = _display_response(chain)

        self.assertEqual(result, (17, 8))
        output = stdout.getvalue()
        self.assertIn("Let me check.", output)
        self.assertIn("It is done.", output)
        # Consecutive rounds are kept on separate lines.
        self.assertIn("Let me check.\nIt is done.", output)

    def test_display_response_without_usage_reports_zero(self):
        class NoUsageResponse:
            def stream_events(self):
                yield SimpleNamespace(type="text", chunk="answer")

        stdout = StringIO()
        with redirect_stdout(stdout), _color_state(False):
            result = _display_response(NoUsageResponse())

        self.assertEqual(result, (0, 0))
        self.assertIn("answer", stdout.getvalue())

    def test_ask_records_and_accumulates_tokens_per_model(self):
        conversation = self.magics._get_conversation()
        conversation.next_tokens = (10, 5)
        stdout = StringIO()
        with redirect_stdout(stdout):
            self.magics.llm("first prompt")
        output = stdout.getvalue()
        self.assertIn("last prompt: 15 (10 in, 5 out)", output)
        self.assertIn("session: 15 (10 in, 5 out)", output)
        self.assertIn("model: fake-model", output)
        self.assertEqual(
            self.magics._token_usage["fake-model"],
            {"in": 10, "out": 5, "prompts": 1},
        )

        conversation.next_tokens = (7, 3)
        stdout = StringIO()
        with redirect_stdout(stdout):
            self.magics.llm("second prompt")
        output = stdout.getvalue()
        self.assertIn("last prompt: 10 (7 in, 3 out)", output)
        self.assertIn("session: 25 (17 in, 8 out)", output)
        self.assertEqual(
            self.magics._token_usage["fake-model"],
            {"in": 17, "out": 8, "prompts": 2},
        )

    def test_chain_limit_error_shows_bounded_message(self):
        conversation = self.magics._get_conversation()

        class LimitResponse:
            def stream_events(self):
                yield SimpleNamespace(type="text", chunk="partial work so far")
                raise ValueError("Chain limit of 10 exceeded.")

        conversation.chain = lambda *args, **kwargs: LimitResponse()
        stdout = StringIO()
        with redirect_stdout(stdout):
            self.magics.llm("hard prompt")
        output = stdout.getvalue()
        self.assertIn("partial work so far", output)
        self.assertIn("Chain limit reached", output)
        self.assertIn("%llm", output)
        self.assertIn("--chain-limit", output)
        self.assertNotIn("Traceback", output)
        self.assertNotIn("last prompt:", output)
        self.assertEqual(self.magics._token_usage, {})

    def test_other_value_errors_still_propagate(self):
        conversation = self.magics._get_conversation()

        class OtherError:
            def stream_events(self):
                yield SimpleNamespace(type="text", chunk="partial")
                raise ValueError("unrelated provider failure")

        conversation.chain = lambda *args, **kwargs: OtherError()
        with self.assertRaises(ValueError):
            with redirect_stdout(StringIO()):
                self.magics.llm("prompt")

    def test_provider_connection_error_shows_targeted_diagnostic(self):
        conversation = self.magics._get_conversation()

        class DownResponse:
            def stream_events(self):
                yield SimpleNamespace(type="text", chunk="partial")
                raise ConnectionError("Failed to connect to Ollama.")

        conversation.chain = lambda *args, **kwargs: DownResponse()
        stdout = StringIO()
        with redirect_stdout(stdout):
            self.magics.llm("prompt")
        output = stdout.getvalue()
        self.assertIn("Cannot reach the model server", output)
        self.assertIn("ollama serve", output)
        self.assertNotIn("Traceback", output)
        self.assertEqual(self.magics._token_usage, {})

    def test_provider_not_found_error_shows_model_hint(self):
        from ollama import ResponseError

        conversation = self.magics._get_conversation()

        class NotFoundResponse:
            def stream_events(self):
                yield SimpleNamespace(type="text", chunk="partial")
                raise ResponseError("model 'nope' not found", 404)

        conversation.chain = lambda *args, **kwargs: NotFoundResponse()
        stdout = StringIO()
        with redirect_stdout(stdout):
            self.magics.llm("prompt")
        output = stdout.getvalue()
        self.assertIn("Model not found", output)
        self.assertIn("ollama list", output)
        self.assertNotIn("Traceback", output)
        self.assertEqual(self.magics._token_usage, {})

    def test_nested_llm_during_active_request_is_rejected(self):
        conversation = self.magics._get_conversation()
        outer = self  # the test case; the fake's own `self` can't reach it

        class ReentersDuringRun:
            def stream_events(self):
                yield SimpleNamespace(type="text", chunk="outer work")
                # Model-executed code calling %llm again must be rejected.
                with outer.assertRaises(UsageError) as ctx:
                    outer.magics.llm("nested request")
                outer.assertIn("already in progress", str(ctx.exception))

        conversation.chain = lambda *args, **kwargs: ReentersDuringRun()
        stdout = StringIO()
        with redirect_stdout(stdout):
            self.magics.llm("outer request")
        self.assertIn("outer work", stdout.getvalue())
        # The busy flag must be released once the outer request completes.
        self.assertFalse(self.magics._busy)

    def test_tokens_command_lists_per_model_totals(self):
        conversation = self.magics._get_conversation()
        conversation.next_tokens = (10, 5)
        with redirect_stdout(StringIO()):
            self.magics.llm("first prompt")

        stdout = StringIO()
        with redirect_stdout(stdout):
            self.magics._handle_command("--tokens")
        output = stdout.getvalue()
        self.assertIn("fake-model", output)
        self.assertIn("15 tokens (10 in, 5 out)", output)
        self.assertIn("over 1 prompt(s)", output)

    def test_tokens_command_empty_before_any_prompt(self):
        stdout = StringIO()
        with redirect_stdout(stdout):
            self.magics._handle_command("--tokens")
        self.assertIn("No token usage recorded yet.", stdout.getvalue())

    def test_tool_result_is_shown_in_a_titled_panel(self):
        stdout = StringIO()
        tool_call = SimpleNamespace(name="execute_code")
        tool_result = SimpleNamespace(output="Execution completed successfully.")
        with redirect_stdout(stdout):
            _display_tool_result(None, tool_call, tool_result)

        output = stdout.getvalue()
        self.assertIn("execute_code", output)
        self.assertIn("Execution completed successfully.", output)
        # Rendered as a bordered panel (box-drawing characters).
        self.assertIn("╭", output)
        self.assertIn("╰", output)

    def test_tool_result_shows_full_output(self):
        stdout = StringIO()
        tool_call = SimpleNamespace(name="get_history")
        tool_result = SimpleNamespace(output="x" * 1000)
        with redirect_stdout(stdout):
            _display_tool_result(None, tool_call, tool_result)

        # The whole tool output is shown, not truncated.
        self.assertEqual(stdout.getvalue().count("x"), 1000)

    def test_save_records_requests_as_comments_and_executed_code(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "session_file.py"
            self.magics._recorder.enable(str(path))
            self.magics._recorder.record_request("Plot `data`.\nUse two lines.")
            self.magics._recorder.record_executed_code("result = len(data)\nprint(result)")

            content = path.read_text(encoding="utf-8")

        self.assertIn("# Request:\n# Plot `data`.\n# Use two lines.\n\n", content)
        self.assertIn("result = len(data)\nprint(result)\n", content)
        self.assertLess(content.index("# Request:"), content.index("result = len(data)"))
        compile(content, str(path), "exec")

    def test_save_command_refuses_existing_file_and_can_be_disabled(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "session.py"
            path.write_text("existing = True\n", encoding="utf-8")

            with self.assertRaisesRegex(UsageError, "Refusing to overwrite"):
                self.magics._handle_command(f"--save {path}")
            self.assertEqual(path.read_text(encoding="utf-8"), "existing = True\n")

            new_path = Path(temporary_directory) / "new_session.py"
            self.magics._handle_command(f"--save {new_path}")
            self.assertEqual(self.magics._recorder.save_path, new_path)
            self.magics._handle_command("--save off")
            self.assertIsNone(self.magics._recorder.save_path)

    def test_trace_flag_writes_model_output_and_tool_calls(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "trace.log"
            self.magics._handle_command(f"--trace {path}")
            self.addCleanup(self.magics.set_trace, None)
            conversation = self.magics._get_conversation()
            conversation.next_tokens = (5, 3)
            with redirect_stdout(StringIO()):
                self.magics.llm("Describe the variables.")
            tool_call = SimpleNamespace(
                name="execute_code", arguments={"code": "x = 1\nprint(x)"}
            )
            tool_result = SimpleNamespace(output="Execution completed successfully.")
            with redirect_stdout(StringIO()):
                self.magics._on_tool_result(None, tool_call, tool_result)
            content = path.read_text(encoding="utf-8")

        # Model output, the tool call (name, input code, output), and the
        # tool-call count are all captured for diagnosis.
        self.assertIn("model response", content)
        self.assertIn("execute_code", content)
        self.assertIn("x = 1", content)
        self.assertIn("Execution completed successfully.", content)
        self.assertIn("tool call(s)", content)

    def test_trace_accepts_a_file_like_object(self):
        stream = StringIO()
        self.magics.set_trace(stream)
        self.addCleanup(self.magics.set_trace, None)
        self.assertFalse(self.magics._trace_owned)
        with redirect_stdout(StringIO()):
            self.magics.llm("Say something.")
        self.assertIn("model response", stream.getvalue())

    def test_trace_off_stops_writing_to_the_log(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "trace.log"
            self.magics._handle_command(f"--trace {path}")
            self.addCleanup(self.magics.set_trace, None)
            self.magics._handle_command("--trace off")
            self.assertIsNone(self.magics._trace_stream)
            with redirect_stdout(StringIO()):
                self.magics.llm("Another prompt.")
            content = path.read_text(encoding="utf-8")
        self.assertEqual(content, "")

    def test_trace_refuses_an_invalid_target(self):
        with self.assertRaisesRegex(UsageError, "file path or a file-like"):
            self.magics.set_trace(123)

    def test_resume_replays_script_and_appends_new_activity(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "saved session.py"
            previous_conversation = self.magics._get_conversation()
            missing = object()
            previous_file = self.shell.user_ns.get("__file__", missing)
            if previous_file is missing:
                self.addCleanup(self.shell.user_ns.pop, "__file__", None)
            else:
                self.addCleanup(
                    self.shell.user_ns.__setitem__, "__file__", previous_file
                )
            path.write_text(
                "# Request:\n"
                "# Create the baseline value.\n\n"
                "baseline_value = 41\n",
                encoding="utf-8",
            )
            output = StringIO()
            with redirect_stdout(output):
                self.magics._handle_command(f'--resume "{path}"')

            self.assertIsNone(self.magics._conversation)
            self.assertIsNotNone(previous_conversation)
            self.assertEqual(self.shell.user_ns["baseline_value"], 41)
            self.assertEqual(self.magics._recorder.save_path, path)
            self.assertEqual(
                self.magics._resume_requests, ["Create the baseline value."]
            )
            self.assertEqual(self.shell.user_ns["__file__"], str(path))

            with redirect_stdout(output):
                self.magics.llm("Add one to the baseline.")
            prompt = self.magics._conversation.prompt
            updated_source = path.read_text(encoding="utf-8")

        self.assertIn("Create the baseline value.", prompt)
        self.assertIn("previous model responses were not saved", prompt)
        self.assertIn("baseline_value = 41", updated_source)
        self.assertIn("# Add one to the baseline.", updated_source)
        self.assertEqual(self.magics._resume_requests, [])
        self.shell.user_ns.pop("baseline_value", None)

    def test_resume_requires_valid_existing_python_and_no_active_save(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            invalid = root / "invalid.py"
            invalid.write_text("if True\n", encoding="utf-8")
            missing = root / "missing.py"

            with self.assertRaisesRegex(UsageError, "Cannot read session file"):
                self.magics._recorder.resume(str(missing))
            with self.assertRaisesRegex(UsageError, "not valid Python"):
                self.magics._recorder.resume(str(invalid))
            with self.assertRaisesRegex(UsageError, "Stop recording"):
                self.magics._recorder.enable(str(root / "active.py"))
                self.magics._recorder.resume(str(invalid))

    def test_resume_execution_failure_does_not_enable_recording(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "fails.py"
            path.write_text(
                "partial_resume_value = 1\n"
                "raise RuntimeError('resume failed')\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(RuntimeError, "resume failed"):
                self.magics._recorder.resume(str(path))

        self.assertIsNone(self.magics._recorder.save_path)
        self.assertNotIn("partial_resume_value", self.magics._resume_requests)
        self.assertEqual(self.shell.user_ns["partial_resume_value"], 1)
        self.shell.user_ns.pop("partial_resume_value", None)

    def test_read_saved_requests_preserves_multiline_prompts(self):
        source = (
            "# Request:\n"
            "# First line\n"
            "#\n"
            "# Third line\n\n"
            "value = 1\n\n"
            "# Request:\n"
            "# Second request\n\n"
        )

        self.assertEqual(
            _read_saved_requests(source),
            ["First line\n\nThird line", "Second request"],
        )

    def test_ipython_syntax_is_saved_as_comments(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "session.py"
            self.magics._recorder.enable(str(path))
            with redirect_stdout(StringIO()):
                self.magics._recorder.record_executed_code("%time print('hello')")
            content = path.read_text(encoding="utf-8")

        self.assertIn("# %time print('hello')", content)
        self.assertIn("IPython-only input", content)
        compile(content, str(path), "exec")

    def test_execute_code_records_code_before_execution(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "session.py"
            self.magics._recorder.enable(str(path))
            self.magics._recorder.record_request("Set up the result.")

            response = self.magics.execute_code("saved_value = 42")

            content = path.read_text(encoding="utf-8")

        self.assertEqual(response, "Execution completed successfully.")
        self.assertIn("saved_value = 42", content)
        self.assertLess(content.index("# Set up the result."), content.index("saved_value = 42"))
        compile(content, str(path), "exec")
        self.assertEqual(self.shell.user_ns["saved_value"], 42)
        self.shell.user_ns.pop("saved_value", None)

    def test_reset_discards_conversation(self):
        self.magics._get_conversation()
        self.magics.model = "configured-model"
        self.magics.require_approval = True
        self.magics._approval_override = False
        self.magics.debug = True
        self.magics.chain_limit = 17
        self.magics._resume_requests = ["saved request"]
        self.magics._token_usage["fake-model"] = {
            "in": 3,
            "out": 4,
            "prompts": 1,
        }
        self.assertIsNotNone(self.magics._conversation)

        with redirect_stdout(StringIO()):
            self.magics.llm("--reset")

        self.assertIsNone(self.magics._conversation)
        self.assertEqual(self.magics.model, "configured-model")
        self.assertTrue(self.magics.require_approval)
        self.assertFalse(self.magics._approval_override)
        self.assertTrue(self.magics.debug)
        self.assertEqual(self.magics.chain_limit, 17)
        self.assertEqual(self.magics._resume_requests, ["saved request"])
        self.assertEqual(
            self.magics._token_usage["fake-model"],
            {"in": 3, "out": 4, "prompts": 1},
        )

    def test_changing_model_invalidates_conversation(self):
        previous_conversation = self.magics._get_conversation()

        with redirect_stdout(StringIO()):
            self.magics._handle_command("--model another-model")

        self.assertEqual(self.magics._model_id, "another-model")
        self.assertIsNone(self.magics._conversation)
        new_conversation = self.magics._get_conversation()
        self.assertIsNot(new_conversation, previous_conversation)
        self.get_model.assert_called_with("another-model")

    def test_failed_response_keeps_resume_context(self):
        conversation = self.magics._get_conversation()
        self.magics._resume_requests = ["saved request"]
        with patch.object(conversation, "chain", side_effect=RuntimeError("failed")):
            with self.assertRaisesRegex(RuntimeError, "failed"):
                self.magics.llm("new request")

        self.assertEqual(self.magics._resume_requests, ["saved request"])

    def test_run_cell_captures_command_output_for_diagnosis(self):
        conversation = FakeConversation()
        self.magics._conversation = conversation
        completed = subprocess.CompletedProcess(
            args="pytest -q",
            returncode=1,
            stdout="2 failed\n",
            stderr="ImportError: missing package\n",
        )
        output = StringIO()
        with patch("ipyllm.diagnostics.subprocess.run", return_value=completed) as run:
            with redirect_stdout(output):
                self.magics.llm(
                    "--run Explain the failure",
                    "pytest -q",
                )

        run.assert_called_once_with(
            "pytest -q",
            shell=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
            check=False,
        )
        self.assertIn("stdout:\n2 failed", output.getvalue())
        self.assertIn("stderr:\nImportError: missing package", output.getvalue())
        self.assertIn("Command:\npytest -q", conversation.prompt)
        self.assertIn("exit status: 1", conversation.prompt)
        self.assertIn("Explain the failure", conversation.prompt)
        self.assertIn("ImportError: missing package", conversation.prompt)

    def test_run_cell_handles_timeouts_and_bounds_output_context(self):
        conversation = FakeConversation()
        self.magics._conversation = conversation
        timeout = subprocess.TimeoutExpired(
            cmd="slow-command",
            timeout=120,
            output=b"partial stdout",
            stderr=b"partial stderr",
        )
        output = StringIO()
        with patch("ipyllm.diagnostics.subprocess.run", side_effect=timeout):
            with redirect_stdout(output):
                self.magics.llm("--run", "slow-command")

        self.assertIn("timed out after 120 seconds", conversation.prompt)
        self.assertIn("partial stdout", conversation.prompt)
        self.assertIn("partial stderr", conversation.prompt)

        large_output = "first" + ("x" * 20_000) + "last"
        truncated = _truncate_command_output(large_output)
        self.assertLessEqual(len(truncated), 12_100)
        self.assertIn("characters omitted", truncated)
        self.assertTrue(truncated.startswith("first"))
        self.assertTrue(truncated.endswith("last"))

    def test_run_cell_requires_a_command_body(self):
        with self.assertRaisesRegex(UsageError, "shell command"):
            self.magics.llm("--run", " \n")

    def test_registered_cell_magic_runs_diagnostic_syntax(self):
        load_ipython_extension(self.shell)
        magics = self.shell.magics_manager.registry["IpyllmMagics"]
        conversation = FakeConversation()
        magics._conversation = conversation
        completed = subprocess.CompletedProcess(
            args="python -V",
            returncode=0,
            stdout="Python 3\n",
            stderr="",
        )
        with patch("ipyllm.diagnostics.subprocess.run", return_value=completed):
            result = self.shell.run_cell(
                "%%llm --run Explain this output.\npython -V",
                store_history=False,
                silent=True,
            )
        unload_ipython_extension(self.shell)

        self.assertTrue(result.success)
        self.assertIn("Python 3", conversation.prompt)
        self.assertIn("Explain this output.", conversation.prompt)


class ConfigFileTests(unittest.TestCase):
    """Cover ``.ipyllmrc`` discovery, partial loading, and saving."""

    def setUp(self):
        self.shell = InteractiveShell.instance()
        self.workdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.workdir.cleanup)
        self.home = tempfile.TemporaryDirectory()
        self.addCleanup(self.home.cleanup)
        self.old_cwd = os.getcwd()
        self.addCleanup(os.chdir, self.old_cwd)
        os.chdir(self.workdir.name)

    def _new_magics(self):
        with patch("ipyllm.magics.Path.home", return_value=Path(self.home.name)):
            return IpyllmMagics(self.shell)

    def test_config_in_current_directory_is_loaded(self):
        (Path(self.workdir.name) / ".ipyllmrc").write_text(
            "[ipyllm]\n"
            "model = test-model\n"
            "require_approval = on\n"
            "debug = on\n"
            "chain_limit = 25\n",
            encoding="utf-8",
        )
        magics = self._new_magics()
        self.assertEqual(magics._model_id, "test-model")
        self.assertTrue(magics.require_approval)
        self.assertTrue(magics.debug)
        self.assertEqual(magics.chain_limit, 25)
        self.assertEqual(magics._config_path, Path(self.workdir.name) / ".ipyllmrc")

    def test_config_in_home_when_none_in_current_directory(self):
        (Path(self.home.name) / ".ipyllmrc").write_text(
            "[ipyllm]\nchain_limit = 7\n", encoding="utf-8"
        )
        magics = self._new_magics()
        self.assertEqual(magics.chain_limit, 7)
        self.assertFalse(magics.debug)  # missing entry keeps default

    def test_current_directory_config_wins_over_home(self):
        (Path(self.home.name) / ".ipyllmrc").write_text(
            "[ipyllm]\nchain_limit = 3\n", encoding="utf-8"
        )
        (Path(self.workdir.name) / ".ipyllmrc").write_text(
            "[ipyllm]\nchain_limit = 9\n", encoding="utf-8"
        )
        magics = self._new_magics()
        self.assertEqual(magics.chain_limit, 9)

    def test_flat_file_without_section_is_accepted(self):
        (Path(self.workdir.name) / ".ipyllmrc").write_text(
            "debug = on\n", encoding="utf-8"
        )
        magics = self._new_magics()
        self.assertTrue(magics.debug)

    def test_partial_config_uses_defaults_for_missing_entries(self):
        (Path(self.workdir.name) / ".ipyllmrc").write_text(
            "[ipyllm]\ndebug = on\n", encoding="utf-8"
        )
        magics = self._new_magics()
        self.assertTrue(magics.debug)
        self.assertIsNone(magics._model_id)
        self.assertEqual(magics.chain_limit, 10)

    def test_no_config_file_uses_defaults(self):
        magics = self._new_magics()
        self.assertIsNone(magics._config_path)
        self.assertIsNone(magics._model_id)
        self.assertEqual(magics.chain_limit, 10)
        self.assertFalse(magics.require_approval)

    def test_invalid_values_warn_and_fall_back_to_defaults(self):
        (Path(self.workdir.name) / ".ipyllmrc").write_text(
            "[ipyllm]\n"
            "chain_limit = notanumber\n"
            "require_approval = maybe\n"
            "bogus_key = 1\n",
            encoding="utf-8",
        )
        stderr = StringIO()
        with redirect_stderr(stderr):
            magics = self._new_magics()
        self.assertEqual(magics.chain_limit, 10)
        self.assertFalse(magics.require_approval)
        reported = stderr.getvalue()
        self.assertIn("chain_limit", reported)
        self.assertIn("require_approval", reported)
        self.assertIn("bogus_key", reported)

    def test_save_config_writes_current_values_and_reloads(self):
        magics = self._new_magics()
        magics._model_id = "my-model"
        magics.debug = True
        magics.chain_limit = 42
        with redirect_stdout(StringIO()):
            self.assertTrue(magics._handle_command("--save-config"))

        config_path = Path(self.workdir.name) / ".ipyllmrc"
        self.assertTrue(config_path.is_file())
        content = config_path.read_text(encoding="utf-8")
        self.assertIn("model = my-model", content)
        self.assertIn("debug = on", content)
        self.assertIn("chain_limit = 42", content)

        reloaded = self._new_magics()
        self.assertEqual(reloaded._model_id, "my-model")
        self.assertEqual(reloaded.chain_limit, 42)
        self.assertTrue(reloaded.debug)

    def test_save_config_to_explicit_path(self):
        magics = self._new_magics()
        magics.chain_limit = 5
        target = Path(self.workdir.name) / "custom.rc"
        with redirect_stdout(StringIO()):
            self.assertTrue(magics._handle_command(f"--save-config {target}"))
        self.assertIn("chain_limit = 5", target.read_text(encoding="utf-8"))

    def test_config_trace_file_enables_the_log(self):
        trace_target = Path(self.workdir.name) / "diagnostics.log"
        (Path(self.workdir.name) / ".ipyllmrc").write_text(
            "[ipyllm]\ntrace_file = " + str(trace_target) + "\n",
            encoding="utf-8",
        )
        magics = self._new_magics()
        self.addCleanup(magics.set_trace, None)
        self.assertEqual(magics._trace_file, str(trace_target))
        self.assertTrue(magics._trace_owned)
        self.assertIsNotNone(magics._trace_stream)

    def test_config_command_shows_trace_target(self):
        magics = self._new_magics()
        target = Path(self.workdir.name) / "diag.log"
        magics.set_trace(str(target))
        self.addCleanup(magics.set_trace, None)
        stdout = StringIO()
        with redirect_stdout(stdout):
            magics._handle_command("--config")
        self.assertIn(f"Trace log: {target}", stdout.getvalue())


class LastErrorTests(unittest.TestCase):
    """Cover ``%llm --last-error``: diagnose the most recent shell exception."""

    def setUp(self):
        self.shell = InteractiveShell.instance()
        self.magics = IpyllmMagics(self.shell)
        self.fake_model = FakeModel()
        self.model_patcher = patch(
            "ipyllm.magics.llm.get_model", return_value=self.fake_model
        )
        self.get_model = self.model_patcher.start()
        self.addCleanup(self.model_patcher.stop)
        # ``sys.last_*`` is global; snapshot and clear it so tests are isolated.
        self._saved = {
            attr: getattr(sys, attr, None)
            for attr in ("last_type", "last_value", "last_traceback", "last_exc")
        }
        for attr in self._saved:
            sys.__dict__.pop(attr, None)
        self.addCleanup(self._restore_last_error)

    def _restore_last_error(self):
        for attr, value in self._saved.items():
            if value is None:
                sys.__dict__.pop(attr, None)
            else:
                setattr(sys, attr, value)

    def _raise_in_cell(self, code: str) -> None:
        """Run ``code`` the way a user cell does, so IPython records the failure."""
        self.shell.run_cell(code, store_history=False, silent=True)

    def test_requires_a_prior_error(self):
        with self.assertRaisesRegex(UsageError, "No error has occurred"):
            self.magics.llm("--last-error")

    def test_captures_most_recent_exception(self):
        conversation = FakeConversation()
        self.magics._conversation = conversation
        self._raise_in_cell("raise ValueError('boom at x=1')")
        output = StringIO()
        with redirect_stdout(output):
            self.magics.llm("--last-error")

        self.assertIn("Last error:", output.getvalue())
        self.assertIn("ValueError: boom at x=1", output.getvalue())
        self.assertIn("Diagnose the most recent exception", conversation.prompt)
        self.assertIn("ValueError: boom at x=1", conversation.prompt)

    def test_includes_custom_request(self):
        conversation = FakeConversation()
        self.magics._conversation = conversation
        self._raise_in_cell("raise ValueError('boom')")
        self.magics.llm("--last-error why did this fail and how do I fix it")
        self.assertIn("why did this fail and how do I fix it", conversation.prompt)

    def test_exception_groups_list_sub_exceptions(self):
        conversation = FakeConversation()
        self.magics._conversation = conversation
        self._raise_in_cell(
            "raise BaseExceptionGroup("
            "'group', [ValueError('a'), RuntimeError('b')])"
        )
        self.magics.llm("--last-error")
        self.assertIn("group", conversation.prompt)
        self.assertIn("ValueError: a", conversation.prompt)
        self.assertIn("RuntimeError: b", conversation.prompt)

    def test_help_lists_last_error(self):
        output = StringIO()
        with redirect_stdout(output):
            self.magics.llm("--help")
        self.assertIn("--last-error", output.getvalue())


class AtReferenceTests(unittest.TestCase):
    """Cover ``@`` file references: content fragments, attachments, and safety."""

    def setUp(self):
        self.shell = InteractiveShell.instance()
        self.magics = IpyllmMagics(self.shell)
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        (self.root / "alpha.py").write_text("alpha = 1\n", encoding="utf-8")
        (self.root / "beta.txt").write_text("beta text", encoding="utf-8")
        self.sub = self.root / "sub"
        self.sub.mkdir()
        (self.sub / "gamma.py").write_text("gamma = 3\n", encoding="utf-8")
        self.photo = self.root / "photo.png"
        self.photo.write_bytes(b"\x89PNG\r\n\x1a\n" + b"image-bytes")
        self._old_cwd = os.getcwd()
        os.chdir(self.root)
        self.addCleanup(os.chdir, self._old_cwd)

    def tearDown(self):
        self._tmp.cleanup()

    def test_text_file_becomes_a_content_fragment(self):
        prompt, fragments, attachments = self.magics._parse_resources(
            "Summarize @alpha.py"
        )
        self.assertEqual(prompt, "Summarize [file: alpha.py]")
        self.assertEqual(len(fragments), 1)
        # Raw content only: the label lives in the prompt marker, and
        # provenance travels via Fragment.source.
        self.assertEqual(fragments[0], "alpha = 1\n")
        self.assertEqual(fragments[0].source, str((self.root / "alpha.py").resolve()))
        self.assertEqual(attachments, [])

    def test_image_becomes_an_attachment(self):
        prompt, fragments, attachments = self.magics._parse_resources(
            "Describe @photo.png"
        )
        self.assertEqual(prompt, "Describe [file: photo.png]")
        self.assertEqual(fragments, [])
        self.assertEqual(len(attachments), 1)
        self.assertTrue(attachments[0].path.endswith("photo.png"))

    def test_directory_expands_to_its_files(self):
        prompt, fragments, attachments = self.magics._parse_resources(
            "Inspect @sub/ and tell me what is there"
        )
        self.assertIn("[directory: sub", prompt)
        self.assertEqual(len(fragments), 1)
        self.assertIn("gamma = 3", fragments[0])
        self.assertEqual(attachments, [])

    def test_directory_skips_hidden_entries(self):
        with_hidden = self.root / "withhidden"
        with_hidden.mkdir()
        (with_hidden / "ok.py").write_text("ok = 1\n", encoding="utf-8")
        hidden_dir = with_hidden / ".git"
        hidden_dir.mkdir()
        (hidden_dir / "cfg.py").write_text("hidden = 2\n", encoding="utf-8")

        prompt, fragments, _ = self.magics._parse_resources("Check @withhidden")

        self.assertEqual(len(fragments), 1)
        self.assertIn("ok = 1", fragments[0])
        self.assertNotIn("hidden = 2", "".join(fragments))
        self.assertIn("[directory: withhidden", prompt)

    def test_multiple_references_mixed_types(self):
        prompt, fragments, attachments = self.magics._parse_resources(
            "Compare @alpha.py and @beta.txt against @photo.png"
        )
        self.assertEqual(
            prompt,
            "Compare [file: alpha.py] and [file: beta.txt] against [file: photo.png]",
        )
        self.assertEqual(len(fragments), 2)
        self.assertEqual(len(attachments), 1)

    def test_nonexistent_reference_is_left_literal(self):
        prompt, fragments, attachments = self.magics._parse_resources(
            "See @missing.xyz here"
        )
        self.assertEqual(prompt, "See @missing.xyz here")
        self.assertEqual(fragments, [])
        self.assertEqual(attachments, [])

    def test_in_word_at_is_preserved(self):
        prompt, fragments, attachments = self.magics._parse_resources(
            "Email user@example.com please"
        )
        self.assertEqual(prompt, "Email user@example.com please")
        self.assertEqual(fragments, [])
        self.assertEqual(attachments, [])

    def test_repeated_reference_is_deduplicated(self):
        prompt, fragments, attachments = self.magics._parse_resources(
            "@alpha.py and again @alpha.py"
        )
        self.assertEqual(len(fragments), 1)
        self.assertEqual(attachments, [])

    def test_binary_non_media_file_is_rejected(self):
        blob = self.root / "data.bin"
        blob.write_bytes(b"\x00\x01\x02\x03\x04binary")
        with self.assertRaisesRegex(UsageError, "not a text file"):
            self.magics._parse_resources("Read @data.bin")

    def test_content_is_capped(self):
        big = self.root / "big.txt"
        big.write_text("x" * 20_000, encoding="utf-8")
        _, fragments, _ = self.magics._parse_resources("Read @big.txt")
        self.assertLessEqual(len(fragments[0]), 12_000)
        self.assertEqual(fragments[0].source, str(big.resolve()))

    def test_empty_file_is_not_a_budget_omission(self):
        (self.root / "empty.txt").write_text("", encoding="utf-8")
        prompt, fragments, _ = self.magics._parse_resources("Read @empty.txt")
        self.assertEqual(prompt, "Read [file: empty.txt]")
        self.assertEqual(fragments, [])

    def test_total_fragment_budget_is_enforced(self):
        names = []
        for index in range(5):
            name = f"big{index}.txt"
            (self.root / name).write_text("x" * 12_000, encoding="utf-8")
            names.append(f"@{name}")
        prompt, fragments, _ = self.magics._parse_resources("Read " + " ".join(names))
        # Four files at the per-file cap exhaust the 48,000-char total.
        self.assertEqual(len(fragments), 4)
        self.assertIn("omitted", prompt)

    def test_llm_passes_fragments_and_attachments_to_the_conversation(self):
        self.magics._conversation = FakeConversation()
        with redirect_stdout(StringIO()):
            self.magics.llm("Compare @alpha.py with @photo.png")

        conversation = self.magics._conversation
        self.assertIn("[file: alpha.py]", conversation.prompt)
        self.assertIn("[file: photo.png]", conversation.prompt)
        self.assertEqual(len(conversation.fragments), 1)
        self.assertIn("alpha = 1", conversation.fragments[0])
        self.assertEqual(len(conversation.attachments), 1)
        self.assertTrue(conversation.attachments[0].path.endswith("photo.png"))

    def test_prompt_ending_in_question_mark_is_preserved(self):
        self.magics._conversation = FakeConversation()
        with redirect_stdout(StringIO()):
            self.magics.llm("@alpha.py what do you think of this plan?")

        conversation = self.magics._conversation
        self.assertIn("[file: alpha.py]", conversation.prompt)
        self.assertIn("what do you think of this plan?", conversation.prompt)
        self.assertIn("alpha = 1", conversation.fragments[0])


class ToolOutcomeRenderingTests(unittest.TestCase):
    """Cover the ToolOutcome shape and its two renderings (model vs. user)."""

    def test_success_to_model_is_plain_summary(self):
        outcome = ToolOutcome.success("Execution completed successfully.")
        self.assertEqual(outcome.to_model(), "Execution completed successfully.")

    def test_error_to_model_keeps_stable_field_order(self):
        outcome = ToolOutcome.error(
            code=EXECUTION_FAILED,
            summary="Execution failed: ValueError: broken",
            evidence="Traceback (most recent call last):\n  File 'x'\nValueError: broken",
            next_step="Read the traceback, fix the code, and call execute_code again.",
            retryable=False,
        )
        lines = outcome.to_model().splitlines()
        self.assertEqual(lines[0], "Execution failed: ValueError: broken")
        self.assertEqual(lines[1], "code: execution_failed")
        self.assertEqual(lines[2], "Traceback (most recent call last):")
        self.assertIn("next: Read the traceback, fix the code, and call execute_code again.", lines)
        self.assertEqual(lines[-1], "retryable: no")

    def test_error_to_user_is_readable(self):
        outcome = ToolOutcome.error(
            code=EXECUTION_FAILED,
            summary="Execution failed: ValueError: broken",
            evidence="line one\nline two",
            next_step="Fix the code and retry.",
        )
        text = outcome.to_user()
        self.assertIn("Execution failed: ValueError: broken", text)
        self.assertIn("    line one", text)  # evidence indented
        self.assertIn("Next: Fix the code and retry.", text)

    def test_resource_missing_omits_evidence(self):
        outcome = ToolOutcome.error(
            code=RESOURCE_MISSING,
            summary="No visible user variable named 'x'.",
            next_step="List visible names with list_variables.",
        )
        # No traceback or raw dump leaks into either form for a non-execution error.
        self.assertNotIn("Traceback", outcome.to_model())
        self.assertNotIn("Traceback", outcome.to_user())
        self.assertIn("code: resource_missing", outcome.to_model())

    def test_from_exception_classifies_and_sets_retryable(self):
        self.assertEqual(
            ToolOutcome.from_exception(KeyError("x"), "describe_object").code,
            RESOURCE_MISSING,
        )
        self.assertEqual(
            ToolOutcome.from_exception(ValueError("bad"), "get_history").code,
            INVALID_ARGUMENT,
        )
        conn = ToolOutcome.from_exception(ConnectionError("no"), "execute_code")
        self.assertEqual(conn.code, EXECUTION_FAILED)
        self.assertTrue(conn.retryable)  # transient -> retrying is sensible
        runtime = ToolOutcome.from_exception(RuntimeError("boom"), "list_variables")
        self.assertEqual(runtime.code, INTERNAL_ERROR)
        self.assertFalse(runtime.retryable)
        # Permission and bare-OSError failures are not "server is down".
        self.assertEqual(
            ToolOutcome.from_exception(PermissionError("denied"), "execute_code").code,
            PERMISSION_DENIED,
        )
        self.assertEqual(
            ToolOutcome.from_exception(OSError("nope"), "execute_code").code,
            INTERNAL_ERROR,
        )

    def test_from_exception_bounds_detail(self):
        outcome = ToolOutcome.from_exception(RuntimeError("s" * 2000), "list_variables")
        self.assertLessEqual(len(outcome.summary), 550)
        self.assertTrue(outcome.summary.endswith("… (truncated)"))

    def test_rejects_unknown_status(self):
        with self.assertRaises(ValueError):
            ToolOutcome(status="mystery", code=OK, summary="x")

    def test_rejects_bad_code_and_status_code_pairings(self):
        with self.assertRaises(ValueError):
            ToolOutcome(status="success", code="bogus", summary="x")
        with self.assertRaises(ValueError):
            ToolOutcome(status="success", code=INTERNAL_ERROR, summary="x")
        with self.assertRaises(ValueError):
            ToolOutcome(status="error", code=OK, summary="x")

    def test_partial_renders_as_truncated(self):
        outcome = ToolOutcome.partial(
            code=TRUNCATED,
            summary="output",
            next_step="Re-run with smaller prints.",
        )
        self.assertIn("code: truncated", outcome.to_model())
        self.assertIn("next: Re-run with smaller prints.", outcome.to_model())
        self.assertIn("◐", outcome.to_user())


class ToolOutcomeIntegrationTests(unittest.TestCase):
    """Cover tools routing failures through ToolOutcome and the panel rendering."""

    def setUp(self):
        self.shell = InteractiveShell.instance()
        self.shell.user_ns["visible_test_value"] = [1, 2, 3]
        self.magics = IpyllmMagics(self.shell)

    def tearDown(self):
        self.shell.user_ns.pop("visible_test_value", None)

    def test_execute_code_failure_is_structured_and_stashed(self):
        stdout, stderr = StringIO(), StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            response = self.magics.execute_code("raise ValueError('broken')")

        self.assertIn("Execution failed: ValueError: broken", response)
        self.assertIn("code: execution_failed", response)
        self.assertIn("retryable: no", response)
        outcome = self.magics._last_outcome
        self.assertIsNotNone(outcome)
        self.assertEqual(outcome.code, EXECUTION_FAILED)
        self.assertFalse(outcome.retryable)

    def test_execute_code_failure_panel_shows_user_form(self):
        self.magics.execute_code("raise ValueError('broken')")
        outcome = self.magics._last_outcome
        self.assertIsNotNone(outcome)

        tool_call = SimpleNamespace(name="execute_code", arguments={"code": "raise ValueError('broken')"})
        tool_result = SimpleNamespace(output=self.magics._last_outcome and outcome.to_model())
        stdout = StringIO()
        with redirect_stdout(stdout):
            self.magics._on_tool_result(None, tool_call, tool_result)

        panel = stdout.getvalue()
        # The readable user form (marker + next step) is shown, not the raw model string.
        self.assertIn("Execution failed: ValueError: broken", panel)
        self.assertIn("Next: Read the traceback", panel)
        # The panel consumed the stashed outcome.
        self.assertIsNone(self.magics._last_outcome)

    def test_tool_exception_becomes_structured_outcome(self):
        with patch.object(IpyllmMagics, "_get_shell", side_effect=RuntimeError("shell gone")):
            response = self.magics.describe_object("visible_test_value")

        self.assertIn("describe_object failed: RuntimeError: shell gone", response)
        self.assertIn("code: internal_error", response)
        self.assertIn("retryable: no", response)
        self.assertEqual(self.magics._last_outcome.code, INTERNAL_ERROR)

    def test_display_renders_outcome_user_form(self):
        outcome = ToolOutcome.error(
            code=EXECUTION_FAILED,
            summary="Execution failed: ValueError: broken",
            next_step="Fix the code and retry.",
        )
        tool_call = SimpleNamespace(name="execute_code")
        tool_result = SimpleNamespace(output=outcome.to_model())
        stdout = StringIO()
        with redirect_stdout(stdout):
            _display_tool_result(None, tool_call, tool_result, outcome=outcome)

        panel = stdout.getvalue()
        self.assertIn("Execution failed: ValueError: broken", panel)
        self.assertIn("Next: Fix the code and retry.", panel)

    def test_display_falls_back_without_outcome(self):
        tool_call = SimpleNamespace(name="get_history")
        tool_result = SimpleNamespace(output="raw output text")
        stdout = StringIO()
        with redirect_stdout(stdout):
            _display_tool_result(None, tool_call, tool_result)
        self.assertIn("raw output text", stdout.getvalue())


class LoggingTests(unittest.TestCase):
    """Prompts and responses are logged to ``<project root>/.ipyllm/logs.db``."""

    def setUp(self):
        self.shell = InteractiveShell.instance()
        self.magics = IpyllmMagics(self.shell)
        self.fake_model = FakeModel()
        self.model_patcher = patch(
            "ipyllm.magics.llm.get_model", return_value=self.fake_model
        )
        self.model_patcher.start()
        self.addCleanup(self.model_patcher.stop)

        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db = sqlite_utils.Database(Path(self.tmp.name) / "logs.db")
        migrate(self.db)
        self.db_patcher = patch(
            "ipyllm.magics.open_log_database", return_value=self.db
        )
        self.db_patcher.start()
        self.addCleanup(self.db_patcher.stop)

    def _run_prompt_with(self, response):
        stdout = StringIO()
        with patch.object(FakeConversation, "chain", return_value=response), redirect_stdout(stdout):
            self.magics.llm("Say hello")
        return stdout.getvalue()

    def test_logging_is_on_by_default(self):
        self.assertTrue(self.magics._logging_enabled)

    def test_responses_are_logged_to_the_project_database(self):
        response = FakeLoggableResponse()
        self._run_prompt_with(response)

        self.assertIs(response.logged_to, self.db)
        self.assertIs(self.magics._log_db, self.db)

    def test_log_off_stops_logging_and_defers_opening(self):
        self.magics._handle_command("--log off")
        response = FakeLoggableResponse()
        self._run_prompt_with(response)

        self.assertIsNone(response.logged_to)
        self.assertIsNone(self.magics._log_db)

    def test_log_command_toggles_logging(self):
        self.magics._handle_command("--log off")
        self.assertFalse(self.magics._logging_enabled)
        self.magics._handle_command("--log on")
        self.assertTrue(self.magics._logging_enabled)

    def test_log_command_validates_value(self):
        with self.assertRaises(UsageError):
            self.magics._handle_command("--log sometimes")

    def test_log_failure_does_not_break_the_prompt(self):
        class BrokenLoggingResponse(FakeLoggableResponse):
            def log_to_db(self, db):
                raise RuntimeError("disk on fire")

        response = BrokenLoggingResponse()
        stderr = StringIO()
        with patch.object(FakeConversation, "chain", return_value=response), redirect_stderr(stderr):
            self.magics.llm("Say hello")

        self.assertIn("failed to log", stderr.getvalue())

    def test_log_path_reports_the_project_database_location(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            subprocess.run(["git", "init", "-q"], cwd=root, check=True, capture_output=True)
            subdir = root / "src" / "pkg"
            subdir.mkdir(parents=True)
            old = Path.cwd()
            os.chdir(subdir)
            try:
                stdout = StringIO()
                with redirect_stdout(stdout):
                    self.magics._handle_command("--log-path")
            finally:
                os.chdir(old)
            self.assertEqual(
                stdout.getvalue().strip(), str(root / ".ipyllm" / "logs.db")
            )

    def test_config_reports_log_state(self):
        stdout = StringIO()
        with redirect_stdout(stdout):
            self.magics._handle_command("--config")
        self.assertIn(".ipyllm/logs.db (on)", stdout.getvalue())

        self.magics._handle_command("--log off")
        stdout = StringIO()
        with redirect_stdout(stdout):
            self.magics._handle_command("--config")
        self.assertIn(".ipyllm/logs.db (off)", stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
