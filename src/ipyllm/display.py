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
"""Rich-based rendering for model output, tool calls, and the trace log.

Every piece the model produces is rendered twice:

* to the terminal, with Rich styling (dimmed reasoning, a bordered panel per
  tool call, and syntax-highlighted code), and
* to an optional trace stream (any file-like object: a named file, a
  ``StringIO``, a pty, ...), as clean, ANSI-free text that is easy to read
  later to diagnose what the model did and how often it called tools.

The trace stream is owned by the caller (it opens/closes it); this module only
writes to it. When no trace stream is supplied, only the terminal is written.
"""

from __future__ import annotations

import json
import sys

from rich.console import Console, Group
from rich.panel import Panel
from rich.rule import Rule
from rich.syntax import Syntax
from rich.text import Text

_TOOL_BORDER = "cyan"


def _response_rounds(response):
    """Yield the individual responses making up ``response``.

    A chained (tool-call) response yields one entry per model round; a single
    response yields itself. Every yielded object exposes ``stream_events()``
    and, when the provider supports it, ``usage()``.
    """
    rounds = getattr(response, "responses", None)
    if rounds is None:
        yield response
        return
    yield from rounds()


class Display:
    """Render a model conversation to a terminal and an optional trace log."""

    def __init__(self, stream=None, trace_file=None, *, width: int | None = None):
        self._stream = stream if stream is not None else sys.stdout
        self._console = Console(file=self._stream, width=width)
        self._trace = None
        if trace_file is not None:
            # A fixed width keeps the trace readable regardless of the size of
            # whatever terminal (if any) the process was launched from.
            self._trace = Console(
                file=trace_file, width=80, no_color=True, highlight=False
            )
        self.tool_count = 0

    # --- terminal + trace helpers ---------------------------------------

    def _emit(self, renderable) -> None:
        """Write ``renderable`` to the terminal and, when set, the trace log."""
        self._console.print(renderable)
        if self._trace is not None:
            self._trace.print(renderable)

    def note(self, text: str) -> None:
        """Show a short status line (token totals, warnings) dimmed in the
        terminal and verbatim in the trace log."""
        self._console.print(text, style="dim", markup=False, highlight=False)
        if self._trace is not None:
            self._trace.print(text, markup=False, highlight=False)

    def error(self, text: str) -> None:
        """Show a diagnostic or failure, prominent in the terminal and
        verbatim in the trace log (unlike :meth:`note`, which is dimmed)."""
        self._console.print(text, style="bold red", markup=False, highlight=False)
        if self._trace is not None:
            self._trace.print(text, markup=False, highlight=False)

    # --- model output ---------------------------------------------------

    def response(self, response) -> tuple[int, int]:
        """Render a (possibly chained) response; return its (in, out) tokens.

        Each model round is streamed live to the terminal so the user sees the
        model work as it happens; tool calls are rendered by
        :meth:`tool_result` (wired in as the ``after_call`` callback) between
        rounds. The full text of every round is also written to the trace log.
        """
        total_in = 0
        total_out = 0
        for round_response in _response_rounds(response):
            in_tokens, out_tokens = self._render_round(round_response)
            total_in += in_tokens
            total_out += out_tokens
        if self._trace is not None:
            self._trace.print(
                Text(
                    f"[prompt] {self.tool_count} tool call(s), "
                    f"{total_in} in / {total_out} out tokens",
                    style="dim",
                )
            )
        return total_in, total_out

    def _render_round(self, round_response) -> tuple[int, int]:
        """Stream one model round to the terminal and the trace log.

        The model's answer text streams as it is produced (progress), its
        reasoning is streamed dimmed on its own line, and a round that is
        nothing but a tool call leaves no blank line behind.
        """
        saw_reasoning = False
        saw_text = False
        for event in round_response.stream_events():
            etype = getattr(event, "type", None)
            chunk = getattr(event, "chunk", "") or ""
            if etype == "reasoning" and chunk:
                self._stream_chunk(chunk, dim=True)
                saw_reasoning = True
            elif etype == "text" and chunk:
                if saw_reasoning and not saw_text:
                    # Put the answer on its own line after the reasoning.
                    self._console.print()
                    if self._trace is not None:
                        self._trace.print()
                self._stream_chunk(chunk, dim=False)
                saw_text = True
            # tool_call_* / tool_result events are rendered by tool_result
            # (the after_call callback), between rounds.
        if saw_reasoning or saw_text:
            self._console.print()
            if self._trace is not None:
                self._trace.print()
        return self._round_usage(round_response)

    def _stream_chunk(self, chunk: str, *, dim: bool) -> None:
        """Write one streamed chunk to the terminal and, when set, the trace."""
        if dim:
            self._console.print(chunk, end="", markup=False, highlight=False, style="dim")
        else:
            self._console.print(chunk, end="", markup=False, highlight=False)
        if self._trace is not None:
            self._trace.print(chunk, end="", markup=False, highlight=False)

    @staticmethod
    def _round_usage(round_response) -> tuple[int, int]:
        usage_fn = getattr(round_response, "usage", None)
        if not callable(usage_fn):
            return 0, 0
        usage = usage_fn()
        input_tokens = getattr(usage, "input", 0) or 0
        output_tokens = getattr(usage, "output", 0) or 0
        return input_tokens, output_tokens

    # --- tool calls -----------------------------------------------------

    def tool_result(self, tool, tool_call, tool_result, outcome=None) -> None:
        """Render one tool call as a bordered panel: input, a rule, output.

        Wired in as the ``after_call`` callback so the panel appears between
        the answer text that precedes and follows the call. When the tool
        produced a :class:`~ipyllm.outcomes.ToolOutcome`, its readable
        user-facing form is shown; otherwise the raw output (and any
        exception) is shown, preserving the pre-outcome rendering.
        """
        self.tool_count += 1
        name = self._tool_name(tool, tool_call)
        arguments = getattr(tool_call, "arguments", None)
        if arguments is None:
            arguments = {}
        output = str(getattr(tool_result, "output", "") or "")
        exception = getattr(tool_result, "exception", None)
        panel = Panel(self._tool_body(name, arguments, output, exception, outcome),
                      title=name, border_style=_TOOL_BORDER, expand=False)
        self._emit(panel)

    @staticmethod
    def _tool_name(tool, tool_call) -> str:
        name = getattr(tool_call, "name", None)
        if name:
            return str(name)
        return str(getattr(tool, "name", None) or "tool")

    def _tool_body(self, name, arguments, output, exception, outcome=None):
        parts = [self._input_renderable(name, arguments), Rule()]
        if outcome is not None:
            # A structured outcome: show its readable user form, which already
            # carries the bounded evidence and a next step.
            parts.append(Text(outcome.to_user()))
            return Group(*parts)
        if exception is not None:
            parts.append(
                Text(f"error: {type(exception).__name__}: {exception}", style="bold red")
            )
        if output:
            parts.append(Text(output))
        else:
            parts.append(Text("\u00b7 no output", style="dim"))
        return Group(*parts)

    def _input_renderable(self, name, arguments):
        if not arguments:
            return Text("· no input", style="dim")
        if isinstance(arguments, dict):
            if (
                name == "execute_code"
                and isinstance(arguments.get("code"), str)
                and set(arguments) == {"code"}
            ):
                return Syntax(
                    arguments["code"], "python", background_color="default"
                )
            payload = json.dumps(arguments, indent=2, default=str, ensure_ascii=False)
            return Syntax(payload, "json", background_color="default")
        if isinstance(arguments, str):
            return Text(arguments)
        return Text(str(arguments))


# --- Backwards-compatible module-level entry points ---------------------
# These keep the historical ``ipyllm.magics`` import surface working. Each call
# builds a fresh :class:`Display` bound to the current ``sys.stdout`` (so
# ``redirect_stdout`` in tests is honored) and no trace stream.


def _display_response(response, display: Display | None = None) -> tuple[int, int]:
    return (display or Display()).response(response)


def _display_tool_result(tool, tool_call, tool_result, display: Display | None = None,
                         outcome=None) -> None:
    (display or Display()).tool_result(tool, tool_call, tool_result, outcome=outcome)
