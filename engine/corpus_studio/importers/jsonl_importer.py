import codecs
import io
import json
import math
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any

# orjson is a declared-but-OPTIONAL accelerator (see pyproject.toml). When it is
# importable we use it on the hot per-line path (several times faster on large
# datasets); when it is absent the engine falls back to the stdlib so it stays
# dependency-light and runnable anywhere. Both raise a ValueError subclass on a
# malformed line (stdlib: json.JSONDecodeError; orjson: orjson.JSONDecodeError,
# which is itself a subclass of json.JSONDecodeError), so every caller's
# (OSError, ValueError) handler keeps working unchanged either way.
#
# orjson returns an integer literal outside its exact range (below -2**63 or above 2**64 - 1) as a
# rounded float, or rejects it when it overflows a double, while stdlib json returns the exact int.
# When a line holds such a literal outside a string, the orjson path parses it with stdlib json, so
# large integers such as ids keep their exact value.

try:  # pragma: no cover - the chosen branch depends on the environment
    import orjson

    _HAVE_ORJSON = True
except ImportError:  # pragma: no cover - stdlib fallback path
    _HAVE_ORJSON = False


# The inclusive integer range orjson returns exactly; outside it orjson yields a float (or an error).
_ORJSON_INT_MIN = -(2**63)
_ORJSON_INT_MAX = 2**64 - 1
# No integer literal shorter than this can fall outside that range.
_MIN_WIDE_INT_DIGITS = 19
# JSON numbers use ASCII digits only; ``str.isdigit`` also accepts other Unicode digits.
_ASCII_DIGITS = frozenset("0123456789")
# A run of that many ASCII digits is necessary for such a literal. Mapping every digit to "0" with
# bytes.translate and searching for the run is done in C, so a line without one (nearly every line)
# skips the pure-Python character scan below and keeps orjson's speed on the per-line hot path.
_DIGITS_TO_ZERO = bytes.maketrans(b"123456789", b"000000000")
_WIDE_DIGIT_RUN = b"0" * _MIN_WIDE_INT_DIGITS


def _has_wide_digit_run(line: str) -> bool:
    """Cheap necessary condition for :func:`_has_integer_beyond_orjson_range`."""
    return _WIDE_DIGIT_RUN in line.encode("utf-8", "surrogatepass").translate(_DIGITS_TO_ZERO)


def _reject_constant(name: str) -> Any:
    """``json.loads`` callback for the bare ``NaN``, ``Infinity`` and ``-Infinity`` tokens."""
    raise ValueError(f"{name} is not valid JSON")


def _check_finite(value: Any) -> None:
    """Raise ``ValueError`` if ``value`` holds a non-finite float, such as one from ``1e400``.

    Walked iteratively, so a deeply nested row cannot exhaust the recursion limit here.
    """
    stack = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, float):
            if not math.isfinite(item):
                raise ValueError("non-finite number is not valid JSON")
        elif isinstance(item, dict):
            stack.extend(item.values())
        elif isinstance(item, list):
            stack.extend(item)


def _stdlib_loads(line: str) -> Any:
    value = json.loads(line, parse_constant=_reject_constant)
    _check_finite(value)
    return value


def _has_integer_beyond_orjson_range(line: str) -> bool:
    """Whether ``line`` holds an integer literal outside orjson's exact range, outside any string."""
    index = 0
    length = len(line)
    while index < length:
        char = line[index]
        if char == '"':
            index += 1
            while index < length and line[index] != '"':
                index += 2 if line[index] == "\\" else 1
            index += 1
            continue
        if char == "-" or char in _ASCII_DIGITS:
            start = index
            if char == "-":
                index += 1
                if index >= length or line[index] not in _ASCII_DIGITS:
                    continue
            digits_start = index
            while index < length and line[index] in _ASCII_DIGITS:
                index += 1
            is_float = False
            if index < length and line[index] == ".":
                is_float = True
                index += 1
                while index < length and line[index] in _ASCII_DIGITS:
                    index += 1
            if index < length and line[index] in "eE":
                is_float = True
                index += 1
                if index < length and line[index] in "+-":
                    index += 1
                while index < length and line[index] in _ASCII_DIGITS:
                    index += 1
            if not is_float and index - digits_start >= _MIN_WIDE_INT_DIGITS:
                number = int(line[start:index])
                if number < _ORJSON_INT_MIN or number > _ORJSON_INT_MAX:
                    return True
            continue
        index += 1
    return False


def _orjson_loads(line: str) -> Any:
    # A line holding an integer literal outside orjson's exact range is parsed by stdlib json, which
    # returns the exact int where orjson would round it to a float or reject it as overflowing a
    # double. The stdlib parse here also rejects NaN, Infinity and overflowing float literals, as
    # orjson does, so such a line is still rejected.
    if _has_wide_digit_run(line) and _has_integer_beyond_orjson_range(line):
        return _stdlib_loads(line)
    return orjson.loads(line)


if _HAVE_ORJSON:

    def _loads(line: str) -> Any:
        return _orjson_loads(line)

else:  # pragma: no cover - stdlib fallback path

    def _loads(line: str) -> Any:
        return _stdlib_loads(line)


def parse_json_value(text: str) -> Any:
    """Parse one value with the dataset reader's finite-number and integer precision rules."""
    return _loads(text)


@dataclass(frozen=True)
class JsonlLine:
    """One non-blank physical line of a JSONL file, parsed leniently.

    Exactly one of the parse outcomes is meaningful: when ``error`` is ``None``
    the line decoded and ``value`` holds the JSON value (any type); when
    ``error`` is set it is a human-readable reason and ``value`` is ``None``:
    ``"Invalid UTF-8: ..."`` for a line whose bytes are not UTF-8, otherwise
    ``"Invalid JSON: ..."``. An undecodable line's ``raw`` text carries U+FFFD
    in place of each invalid byte, so a preview or quarantine can still show it.

    Object-shape validation (a dataset row must be a JSON *object*) is left to
    the caller on purpose: strict readers raise on a non-object line while the
    tolerant import/validation readers record it — but both decisions are made
    off this one shared, identically-configured parse, so encoding, blank-line
    skipping, and malformed-line wording can never drift between them.
    """

    line_number: int
    raw: str
    value: Any
    error: str | None

    @property
    def ok(self) -> bool:
        return self.error is None


def _physical_lines(handle: IO[bytes]) -> Iterator[bytes]:
    """Split a binary stream into physical lines with text mode's universal-newline rules.

    Only ``\\n``, ``\\r`` and ``\\r\\n`` end a line, exactly as for a file opened in text mode (and as in
    :func:`_universal_lines`). The bytes pass through a ``latin-1`` text layer, which maps every byte to
    one code point and back without loss and can never fail, so splitting happens BEFORE any UTF-8
    decoding. That is safe because ``\\r`` and ``\\n`` never occur inside a multi-byte UTF-8 sequence. The
    yielded line keeps its terminator, normalized to ``\\n``; the stream is read incrementally.
    """

    text = io.TextIOWrapper(handle, encoding="latin-1", newline=None)
    try:
        for line in text:
            yield line.encode("latin-1")
    finally:
        # Leave closing the underlying handle to its owner.
        text.detach()


def iter_jsonl(path: Path) -> Iterator[JsonlLine]:
    """Stream a JSONL file leniently, one :class:`JsonlLine` per non-blank line.

    This is the single shared reader primitive. It defines — once — that the
    file is UTF-8 with an optional leading BOM (Excel/Windows exports) that is
    tolerated on line 1 only, that lines end at ``\\n``, ``\\r`` or ``\\r\\n``, that
    blank/whitespace-only lines are skipped, and that a malformed line is
    reported (never raised) so tolerant callers can collect every bad line in
    one pass. Each line is decoded on its own, so one invalid UTF-8 byte makes
    that line an ``Invalid UTF-8`` error instead of aborting the whole read
    (issue #878). It intentionally does NOT reject non-object rows; that is
    the caller's policy.
    """
    with path.open("rb") as handle:
        for line_number, raw_bytes in enumerate(_physical_lines(handle), start=1):
            if line_number == 1 and raw_bytes.startswith(codecs.BOM_UTF8):
                raw_bytes = raw_bytes[len(codecs.BOM_UTF8) :]
            try:
                line = raw_bytes.decode("utf-8")
            except UnicodeDecodeError as exc:
                # Never blank: each invalid byte shows as U+FFFD, which is not whitespace.
                yield JsonlLine(
                    line_number,
                    raw_bytes.decode("utf-8", errors="replace"),
                    None,
                    f"Invalid UTF-8: {exc.reason} at byte {exc.start} of the line",
                )
                continue
            if not line.strip():
                continue
            try:
                value = _loads(line)
            except ValueError as exc:
                # Covers stdlib json.JSONDecodeError and orjson.JSONDecodeError
                # (both ValueError subclasses). A non-JSON-error such as a
                # RecursionError from pathologically nested JSON deliberately
                # propagates, matching the previous behavior.
                yield JsonlLine(line_number, line, None, f"Invalid JSON: {exc}")
            else:
                yield JsonlLine(line_number, line, value, None)


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    """Strict streaming reader: yield each row as a ``dict``, raising ``ValueError``
    on the first malformed or non-object line.

    Consumers that must not proceed on bad data (training / evaluation / gates /
    fingerprinting) rely on this fail-fast contract. Import preview and file
    validation use :func:`iter_jsonl` directly so they can tolerate and report
    bad lines instead.
    """
    for parsed in iter_jsonl(path):
        if parsed.error is not None:
            raise ValueError(f"line {parsed.line_number}: {parsed.error}")
        if not isinstance(parsed.value, dict):
            # A JSONL dataset row must be a JSON object. A non-object line
            # (list/scalar/null) is malformed input — raise a ValueError so
            # callers' (OSError, ValueError) handlers surface it cleanly instead
            # of a downstream AttributeError from row.values()/row.items().
            raise ValueError(
                f"line {parsed.line_number}: expected a JSON object, "
                f"got {type(parsed.value).__name__}."
            )
        yield parsed.value


def _universal_lines(content: bytes) -> Iterator[str]:
    """Split JSONL bytes into lines exactly as :func:`iter_jsonl` splits a file opened in text mode.

    The bytes go through the same ``utf-8-sig`` decoder and universal-newline layer, so only ``\\n``,
    ``\\r`` and ``\\r\\n`` end a line. ``str.splitlines`` would also break on U+2028, U+2029, U+0085
    and the other Unicode line boundaries, which are legal raw characters inside a JSON string: a row
    the path reader and the planning conformance check accept would then fail here, and every later
    line number would shift. Decoding is incremental, so no second full-size text copy is held.
    """

    try:
        yield from io.TextIOWrapper(io.BytesIO(content), encoding="utf-8-sig", newline=None)
    except UnicodeDecodeError as exc:
        raise ValueError(
            f"dataset is not valid UTF-8 at byte offset {_invalid_utf8_offset(content, exc)}: "
            f"{exc.reason}"
        ) from exc


def _invalid_utf8_offset(content: bytes, chunk_error: UnicodeDecodeError) -> int:
    """The absolute byte offset of the first invalid UTF-8 sequence in ``content``.

    The incremental decoder reports a position relative to its internal chunk, which would point an
    operator at the wrong byte. Only this failure path re-decodes the whole buffer; ``utf-8-sig`` reports
    positions after a stripped BOM, so the BOM length is added back.
    """

    try:
        content.decode("utf-8-sig")
    except UnicodeDecodeError as whole_error:
        bom = len(codecs.BOM_UTF8) if content.startswith(codecs.BOM_UTF8) else 0
        return bom + whole_error.start
    # The whole buffer decoding cleanly after the incremental decoder failed would be a codec defect;
    # the chunk-relative position is then the only one available.
    return chunk_error.start  # pragma: no cover - unreachable with a conforming utf-8-sig codec


def read_jsonl_bytes(content: bytes) -> Iterator[dict[str, Any]]:
    """Strictly parse already-stabilized JSONL bytes without reopening a mutable path.

    Rows, blank-line skipping, line numbers and JSON error wording match :func:`read_jsonl` over a file
    holding the same bytes, so a dataset that planning accepted parses identically at execution. The
    one difference is invalid UTF-8: this reader rejects the whole buffer with its byte offset, where
    :func:`read_jsonl` names the offending line ("line N: Invalid UTF-8: ...").
    """

    for line_number, line in enumerate(_universal_lines(content), start=1):
        if not line.strip():
            continue
        try:
            value = _loads(line)
        except ValueError as exc:
            raise ValueError(f"line {line_number}: Invalid JSON: {exc}") from exc
        if not isinstance(value, dict):
            raise ValueError(
                f"line {line_number}: expected a JSON object, got {type(value).__name__}."
            )
        yield value
