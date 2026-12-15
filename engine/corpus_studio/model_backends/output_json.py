"""Linear-time JSON-object extraction from untrusted model output.

Evaluation scorers and the arena judge both need to pull one JSON object out of text that a model
produced: a bare object, an object inside a ```json fence, or an object surrounded by prose. They used
``re.search(r"\\{.*\\}", text, re.DOTALL)``, which is quadratic when the text holds many ``{`` and no
closing ``}``: every start position scans to the end and backtracks. Model and judge output is untrusted
and may be up to ``MAX_RESPONSE_BYTES`` (64 MiB), so one degenerate or hostile response could stall a
whole run for hours (issue #899).

:func:`widest_json_span` keeps the exact span the regex selected (the first ``{`` through the last
``}``) with two linear scans, so the parsing semantics of every caller are unchanged.
"""

from __future__ import annotations


def widest_json_span(text: str) -> str | None:
    """Return ``text`` from its first ``{`` through its last ``}``, or None when there is no such span.

    This is the span the leftmost, greedy, DOTALL pattern ``\\{.*\\}`` matches: the leftmost ``{`` is the
    only start position that can succeed whenever any can, and greedy ``.*`` then extends to the last
    ``}``. It runs in O(n) time on any input. None means no ``{`` exists, or no ``}`` follows the first
    ``{``; the caller decides what reason to report.
    """

    start = text.find("{")
    if start < 0:
        return None
    end = text.rfind("}")
    if end < start:
        return None
    return text[start : end + 1]
