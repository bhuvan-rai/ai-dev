# -*- coding: utf-8 -*-
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at http://mozilla.org/MPL/2.0/.

"""Custom exceptions for bugbug tools."""


class ModelResultError(Exception):
    """Occurs when the model returns an unexpected result."""


class FileNotInPatchError(ModelResultError):
    """Occurs when the file in the model result is not part of the patch."""


class HunkNotInPatchError(ModelResultError):
    """Occurs when the hunk in the model result is not part of the patch."""


class RunawayGenerationError(ModelResultError):
    """Occurs when the model produces a degenerate output.

    This typically happens when the model gets stuck in a next-token loop and
    repeats the same word or phrase many times, or otherwise emits an
    excessively long result (see https://github.com/mozilla/ai-dev/issues/5995).
    """


class RecursionLimitError(ModelResultError):
    """Occurs when the agent exceeds the maximum number of recursive steps."""


class ContextWindowExceededError(ModelResultError):
    """Occurs when the prompt is larger than the model's context window."""


_CONTEXT_WINDOW_ERROR_MARKERS = (
    "prompt is too long",
    "input is too long",
    "maximum context length",
    "exceed context limit",
    "exceeds the maximum number of tokens",
)


def is_context_window_exceeded_error(error: Exception) -> bool:
    """Return True if the error, or one of its causes, is a prompt-too-long error.

    Providers report this as a generic bad request (HTTP 400) with a message
    such as "prompt is too long" (Anthropic) or "maximum context length" (OpenAI).
    """
    seen = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if getattr(current, "status_code", None) == 400 and any(
            marker in str(current).lower() for marker in _CONTEXT_WINDOW_ERROR_MARKERS
        ):
            return True
        current = current.__cause__ or current.__context__
    return False
