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
"""A small internal outcome shape for tool results.

A tool's result is modelled once as a :class:`ToolOutcome` and rendered in two
forms:

* :meth:`ToolOutcome.to_model` — a concise, consistent string handed to the
  model, with a stable category, a bounded evidence block (only when useful),
  a concrete next step, and whether a retry makes sense; and
* :meth:`ToolOutcome.to_user` — a readable account shown to the user.

Deriving both renderings from one object means the model gets stable,
actionable signal instead of a bare ``Error: ...`` (which leaves it guessing or
blindly retrying), while the user sees a human-friendly explanation. Raw
tracebacks are never dumped indiscriminately: they appear only as the bounded
evidence of an execution failure.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

# --- stable categories ------------------------------------------------------

# Outcome status.
SUCCESS = "success"
ERROR = "error"
PARTIAL = "partial"

# Stable failure categories (a success outcome uses :data:`OK`).
OK = "ok"
INVALID_ARGUMENT = "invalid_argument"
RESOURCE_MISSING = "resource_missing"
EXECUTION_FAILED = "execution_failed"
PERMISSION_DENIED = "permission_denied"
TRUNCATED = "truncated"
INTERNAL_ERROR = "internal_error"
_CODES = frozenset(
    {OK, INVALID_ARGUMENT, RESOURCE_MISSING, EXECUTION_FAILED, PERMISSION_DENIED, TRUNCATED, INTERNAL_ERROR}
)

# Human-facing markers for the user rendering (the trace log and terminal are
# UTF-8, and the display layer already uses Unicode such as ``·``).
_STATUS_MARKERS = {
    SUCCESS: "\u2713",  # ✓
    ERROR: "\u2717",  # ✗
    PARTIAL: "\u25d0",  # ◐
}

# A concrete recovery suggestion per category.
_NEXT_STEPS = {
    INVALID_ARGUMENT: "Fix the argument value and call the tool again.",
    RESOURCE_MISSING: (
        "Check the available names or paths with the listing tools, then retry "
        "with a valid one."
    ),
    EXECUTION_FAILED: (
        "Retry the call once; if it still fails, the dependency or server is "
        "unreachable."
    ),
    PERMISSION_DENIED: (
        "Check the path and its permissions; do not retry unchanged."
    ),
    TRUNCATED: (
        "Call again with a narrower request to see the omitted part."
    ),
    INTERNAL_ERROR: (
        "Unexpected failure: report the tool name and the error text."
    ),
}


def _classify_exception(exc: BaseException) -> str:
    """Map an exception to a stable category, most-specific first.

    Best-effort only, for uncaught exceptions reaching ``from_exception``:
    expected failures (a missing variable, a bad argument) should be
    returned as explicit outcomes by the tool itself, not inferred here.
    """
    if isinstance(exc, PermissionError):
        return PERMISSION_DENIED
    if isinstance(exc, (KeyError, LookupError, FileNotFoundError)):
        return RESOURCE_MISSING
    if isinstance(exc, (ValueError, TypeError)):
        return INVALID_ARGUMENT
    # Bare OSError (and other local filesystem errors) is deliberately not
    # EXECUTION_FAILED: that category means "unreachable dependency/server".
    if isinstance(exc, (ConnectionError, TimeoutError)):
        return EXECUTION_FAILED
    return INTERNAL_ERROR


@dataclass(frozen=True)
class ToolOutcome:
    """The single source of truth for one tool result.

    ``status`` is one of :data:`SUCCESS`/:data:`ERROR`/:data:`PARTIAL`;
    ``code`` is a stable category from this module; ``summary`` is a short,
    self-contained explanation; ``evidence`` is an optional bounded detail
    (for example a traceback tail) kept only when useful; ``next_step`` is a
    concrete recovery suggestion; ``retryable`` says whether repeating the same
    call is sensible.
    """

    status: str
    code: str
    summary: str
    evidence: str | None = None
    next_step: str | None = None
    retryable: bool = False

    def __post_init__(self) -> None:
        if self.status not in _STATUS_MARKERS:
            raise ValueError(f"Unknown outcome status: {self.status!r}")
        if self.code not in _CODES:
            raise ValueError(f"Unknown outcome code: {self.code!r}")
        if self.code == OK and self.status != SUCCESS:
            raise ValueError("Only a success outcome may use code OK")
        if self.status == SUCCESS and self.code != OK:
            raise ValueError("A success outcome must use code OK")

    # -- rendering ----------------------------------------------------------

    def to_model(self) -> str:
        """A concise, consistent tool result for the model.

        A success is just its summary, so an unchanged success string stays
        byte-identical for the model. A failure keeps a fixed field order the
        model can rely on: the summary, the stable category, the bounded
        evidence (only when present), a next step (only when present), and
        whether a retry is sensible.
        """
        if self.status == SUCCESS:
            return self.summary
        lines = [self.summary, f"code: {self.code}"]
        if self.evidence:
            lines.append(self.evidence)
        if self.next_step:
            lines.append(f"next: {self.next_step}")
        lines.append(f"retryable: {'yes' if self.retryable else 'no'}")
        return "\n".join(lines)

    def to_user(self) -> str:
        """A readable account for the user: what happened, the bounded detail,
        and what to do next."""
        marker = _STATUS_MARKERS.get(self.status, "\u2022")
        lines = [f"{marker} {self.summary}"]
        if self.evidence:
            lines.extend("    " + line for line in self.evidence.splitlines())
        if self.next_step:
            lines.append(f"    Next: {self.next_step}")
        return "\n".join(lines)

    # -- constructors -------------------------------------------------------

    @classmethod
    def success(cls, summary: str, **kwargs: Any) -> ToolOutcome:
        return cls(status=SUCCESS, code=OK, summary=summary, **kwargs)

    @classmethod
    def error(cls, code: str, summary: str, **kwargs: Any) -> ToolOutcome:
        return cls(status=ERROR, code=code, summary=summary, **kwargs)

    @classmethod
    def partial(cls, code: str, summary: str, **kwargs: Any) -> ToolOutcome:
        return cls(status=PARTIAL, code=code, summary=summary, **kwargs)

    @classmethod
    def from_exception(cls, exc: BaseException, tool_name: str) -> ToolOutcome:
        """Turn an uncaught tool exception into a structured error outcome.

        Only genuinely transient failures (network/timeout) are marked
        retryable; a deterministic failure (bad argument, missing resource)
        needs a different input, so retrying the same call is not sensible.
        The exception text is bounded: an error message can itself contain
        a secret, and an unbounded message would leak it verbatim.
        """
        code = _classify_exception(exc)
        transient = isinstance(exc, (ConnectionError, TimeoutError))
        detail = str(exc)
        if len(detail) > 500:
            detail = detail[:500] + "… (truncated)"
        return cls(
            status=ERROR,
            code=code,
            summary=f"{tool_name} failed: {type(exc).__name__}: {detail}",
            next_step=_NEXT_STEPS[code],
            retryable=transient,
        )
