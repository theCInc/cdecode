"""Incremental byte-by-byte streaming JSON parser tracking live JSONPaths and field spans."""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum
from typing import Any

from cdecode.core.types import ByteSpan, TokenSpan


class _ContainerKind(str, Enum):
    OBJECT = "object"
    ARRAY = "array"


class _ObjPhase(str, Enum):
    EXPECT_KEY_OR_END = "expect_key_or_end"
    IN_KEY = "in_key"
    EXPECT_COLON = "expect_colon"
    EXPECT_VALUE = "expect_value"
    AFTER_VALUE = "after_value"


class _ArrPhase(str, Enum):
    EXPECT_VALUE_OR_END = "expect_value_or_end"
    AFTER_VALUE = "after_value"


@dataclass(slots=True)
class _StackFrame:
    kind: _ContainerKind
    base_path: str
    phase: str
    current_key: str = ""
    array_index: int = 0
    start_byte: int = 0
    start_token_step: int = 0
    items_values: list[Any] | None = None
    obj_values: dict[str, Any] | None = None

    def clone(self) -> _StackFrame:
        return _StackFrame(
            kind=self.kind,
            base_path=self.base_path,
            phase=self.phase,
            current_key=self.current_key,
            array_index=self.array_index,
            start_byte=self.start_byte,
            start_token_step=self.start_token_step,
            items_values=list(self.items_values) if self.items_values is not None else None,
            obj_values=dict(self.obj_values) if self.obj_values is not None else None,
        )


@dataclass(frozen=True, slots=True)
class CompletedField:
    """Metadata and parsed value for a finished JSON scalar, array, or object node."""

    path: str
    value: Any
    byte_span: ByteSpan
    token_span: TokenSpan
    is_scalar: bool


@dataclass(frozen=True)
class ObserverSnapshot:
    """Immutable checkpoint of `StreamingJsonObserver` for O(1) AST backtracking."""

    byte_offset: int
    step_count: int
    stack: tuple[_StackFrame, ...]
    scalar_mode: str | None
    scalar_buf: bytes
    scalar_escape: bool
    scalar_path: str
    scalar_start_byte: int
    scalar_start_step: int
    completed_fields: dict[str, CompletedField]
    closed_containers: frozenset[str]
    pending_value_starts: dict[str, tuple[int, int]]
    root_finished: bool


class StreamingJsonObserver:
    """Incremental byte-stream observer over RFC-8259 JSON payloads.

    Tracks:
      - `current_path`: exact active JSONPath (`$`, `$.vendor`, `$.items[1].price`)
      - `completed_fields`: map `path -> CompletedField` as soon as each field closes
      - `closed_containers`: set of object/array JSONPaths whose closing `}` or `]` arrived
      - `pending_value_starts`: `(byte_offset, step_idx)` where an open value slot began
    """

    def __init__(self) -> None:
        self.byte_offset: int = 0
        self.step_count: int = 0
        self._stack: list[_StackFrame] = []
        self._scalar_mode: str | None = None  # 'string' | 'number' | 'literal' | 'key'
        self._scalar_buf = bytearray()
        self._scalar_escape: bool = False
        self._scalar_path: str = "$"
        self._scalar_start_byte: int = 0
        self._scalar_start_step: int = 0
        self.completed_fields: dict[str, CompletedField] = {}
        self.closed_containers: set[str] = set()
        self.pending_value_starts: dict[str, tuple[int, int]] = {"$": (0, 0)}
        self.root_finished: bool = False

    def snapshot(self) -> ObserverSnapshot:
        return ObserverSnapshot(
            byte_offset=self.byte_offset,
            step_count=self.step_count,
            stack=tuple(f.clone() for f in self._stack),
            scalar_mode=self._scalar_mode,
            scalar_buf=bytes(self._scalar_buf),
            scalar_escape=self._scalar_escape,
            scalar_path=self._scalar_path,
            scalar_start_byte=self._scalar_start_byte,
            scalar_start_step=self._scalar_start_step,
            completed_fields=dict(self.completed_fields),
            closed_containers=frozenset(self.closed_containers),
            pending_value_starts=dict(self.pending_value_starts),
            root_finished=self.root_finished,
        )

    def restore(self, snap: ObserverSnapshot) -> None:
        self.byte_offset = snap.byte_offset
        self.step_count = snap.step_count
        self._stack = [f.clone() for f in snap.stack]
        self._scalar_mode = snap.scalar_mode
        self._scalar_buf = bytearray(snap.scalar_buf)
        self._scalar_escape = snap.scalar_escape
        self._scalar_path = snap.scalar_path
        self._scalar_start_byte = snap.scalar_start_byte
        self._scalar_start_step = snap.scalar_start_step
        self.completed_fields = dict(snap.completed_fields)
        self.closed_containers = set(snap.closed_containers)
        self.pending_value_starts = dict(snap.pending_value_starts)
        self.root_finished = snap.root_finished

    @property
    def current_path(self) -> str:
        if self._scalar_mode is not None and self._scalar_mode != "key":
            return self._scalar_path
        if not self._stack:
            return "$"
        top = self._stack[-1]
        if top.kind == _ContainerKind.OBJECT:
            if top.phase in (_ObjPhase.EXPECT_COLON.value, _ObjPhase.EXPECT_VALUE.value) and top.current_key:
                return f"{top.base_path}.{top.current_key}"
            return top.base_path
        if top.phase == _ArrPhase.EXPECT_VALUE_OR_END.value:
            return f"{top.base_path}[{top.array_index}]"
        return top.base_path

    def is_awaiting_value_start(self) -> str | None:
        """If the parser is positioned right before the first byte of a value, return its JSONPath."""
        if self._scalar_mode is not None or self.root_finished:
            return None
        if not self._stack:
            return "$"
        top = self._stack[-1]
        if top.kind == _ContainerKind.OBJECT and top.phase == _ObjPhase.EXPECT_VALUE.value:
            return f"{top.base_path}.{top.current_key}"
        if top.kind == _ContainerKind.ARRAY and top.phase == _ArrPhase.EXPECT_VALUE_OR_END.value:
            return f"{top.base_path}[{top.array_index}]"
        return None

    def feed_token(self, step_idx: int, token_bytes: bytes) -> list[CompletedField]:
        """Consume a token's UTF-8 bytes and return any fields that completed during this token."""
        before_count = len(self.completed_fields)
        before_keys = set(self.completed_fields.keys())
        for b in token_bytes:
            self._consume_byte(b, step_idx)
            self.byte_offset += 1
        self.step_count = step_idx + 1
        if len(self.completed_fields) == before_count:
            return []
        return [self.completed_fields[k] for k in self.completed_fields.keys() if k not in before_keys]

    def flush_eof(self) -> list[CompletedField]:
        """Flush any trailing top-level number scalar when end-of-stream arrives."""
        before_keys = set(self.completed_fields.keys())
        if self._scalar_mode == "number":
            self._finish_number_or_literal(self.step_count)
        return [self.completed_fields[k] for k in self.completed_fields.keys() if k not in before_keys]

    def resolve_wildcard(self, pattern_path: str) -> tuple[list[Any], bool]:
        """Collect all currently completed values matching a JSONPath (supporting `[*]` wildcards).

        Returns `(matched_values, is_complete)` where `is_complete` is True iff every container
        along `pattern_path` has already closed (`closed_containers`).
        """
        if "[*]" not in pattern_path:
            cf = self.completed_fields.get(pattern_path)
            if cf is not None:
                return [cf.value], True
            # If parent object closed without emitting an optional field, it is definitively absent
            parent = pattern_path.rsplit(".", 1)[0] if "." in pattern_path else ""
            if parent and parent in self.closed_containers:
                return [], True
            return [], False

        # Split around first `[*]`
        prefix, rest = pattern_path.split("[*]", 1)
        arr_closed = prefix in self.closed_containers

        # Find highest or all indices `prefix[i]` currently seen
        values: list[Any] = []
        all_sub_complete = arr_closed
        idx = 0
        while True:
            elem_prefix = f"{prefix}[{idx}]"
            sub_query = f"{elem_prefix}{rest}"
            has_any_at_idx = (
                elem_prefix in self.completed_fields
                or elem_prefix in self.pending_value_starts
                or any(k.startswith(elem_prefix + ".") or k.startswith(elem_prefix + "[") for k in self.completed_fields)
            )
            if not has_any_at_idx:
                break
            sub_vals, sub_done = self.resolve_wildcard(sub_query)
            values.extend(sub_vals)
            if not sub_done:
                all_sub_complete = False
            idx += 1

        return values, all_sub_complete

    # --- Internal Byte State Machine ---

    @staticmethod
    def _is_ws(b: int) -> bool:
        return b in (0x20, 0x09, 0x0A, 0x0D)

    def _consume_byte(self, b: int, step_idx: int) -> None:
        if self._scalar_mode == "key":
            self._consume_key_byte(b, step_idx)
            return

        if self._scalar_mode == "string":
            self._consume_string_byte(b, step_idx)
            return

        if self._scalar_mode in ("number", "literal"):
            if self._is_delimiter_after_scalar(b):
                self._finish_number_or_literal(step_idx)
                # Re-process delimiter byte `b` in container context!
            else:
                self._scalar_buf.append(b)
                if self._scalar_mode == "literal" and bytes(self._scalar_buf) in (b"true", b"false", b"null"):
                    # Wait: complete literal immediately so `true` at root doesn't wait for delimiter!
                    self._finish_number_or_literal(step_idx, end_byte_override=self.byte_offset + 1)
                return

        if self._is_ws(b):
            return

        if not self._stack:
            if not self.root_finished:
                self._start_value("$", b, step_idx)
            return

        top = self._stack[-1]
        if top.kind == _ContainerKind.OBJECT:
            if top.phase == _ObjPhase.EXPECT_KEY_OR_END.value:
                if b == ord("}"):
                    self._close_container(step_idx)
                elif b == ord('"'):
                    self._scalar_mode = "key"
                    self._scalar_buf.clear()
                    self._scalar_escape = False
                    top.phase = _ObjPhase.IN_KEY.value
            elif top.phase == _ObjPhase.EXPECT_COLON.value:
                if b == ord(":"):
                    top.phase = _ObjPhase.EXPECT_VALUE.value
                    val_path = f"{top.base_path}.{top.current_key}"
                    self.pending_value_starts[val_path] = (self.byte_offset + 1, step_idx + 1)
            elif top.phase == _ObjPhase.EXPECT_VALUE.value:
                val_path = f"{top.base_path}.{top.current_key}"
                self._start_value(val_path, b, step_idx)
            elif top.phase == _ObjPhase.AFTER_VALUE.value:
                if b == ord(","):
                    top.phase = _ObjPhase.EXPECT_KEY_OR_END.value
                elif b == ord("}"):
                    self._close_container(step_idx)
            return

        # ARRAY container
        if top.phase == _ArrPhase.EXPECT_VALUE_OR_END.value:
            if b == ord("]"):
                self._close_container(step_idx)
            else:
                elem_path = f"{top.base_path}[{top.array_index}]"
                self._start_value(elem_path, b, step_idx)
        elif top.phase == _ArrPhase.AFTER_VALUE.value:
            if b == ord(","):
                top.array_index += 1
                top.phase = _ArrPhase.EXPECT_VALUE_OR_END.value
                elem_path = f"{top.base_path}[{top.array_index}]"
                self.pending_value_starts[elem_path] = (self.byte_offset + 1, step_idx + 1)
            elif b == ord("]"):
                self._close_container(step_idx)

    @staticmethod
    def _is_delimiter_after_scalar(b: int) -> bool:
        return b in (0x20, 0x09, 0x0A, 0x0D, ord(","), ord("}"), ord("]"))

    def _start_value(self, path: str, b: int, step_idx: int) -> None:
        self.pending_value_starts.setdefault(path, (self.byte_offset, step_idx))
        if b == ord("{"):
            self._stack.append(
                _StackFrame(
                    kind=_ContainerKind.OBJECT,
                    base_path=path,
                    phase=_ObjPhase.EXPECT_KEY_OR_END.value,
                    start_byte=self.byte_offset,
                    start_token_step=step_idx,
                    obj_values={},
                )
            )
            return
        if b == ord("["):
            elem0 = f"{path}[0]"
            self.pending_value_starts.setdefault(elem0, (self.byte_offset + 1, step_idx))
            self._stack.append(
                _StackFrame(
                    kind=_ContainerKind.ARRAY,
                    base_path=path,
                    phase=_ArrPhase.EXPECT_VALUE_OR_END.value,
                    array_index=0,
                    start_byte=self.byte_offset,
                    start_token_step=step_idx,
                    items_values=[],
                )
            )
            return
        if b == ord('"'):
            self._scalar_mode = "string"
            self._scalar_buf.clear()
            self._scalar_buf.append(b)
            self._scalar_escape = False
            self._scalar_path = path
            self._scalar_start_byte = self.byte_offset
            self._scalar_start_step = step_idx
            return
        if b in (ord("t"), ord("f"), ord("n")):
            self._scalar_mode = "literal"
            self._scalar_buf.clear()
            self._scalar_buf.append(b)
            self._scalar_path = path
            self._scalar_start_byte = self.byte_offset
            self._scalar_start_step = step_idx
            return
        # Number start ('-' or '0'..'9')
        self._scalar_mode = "number"
        self._scalar_buf.clear()
        self._scalar_buf.append(b)
        self._scalar_path = path
        self._scalar_start_byte = self.byte_offset
        self._scalar_start_step = step_idx

    def _consume_key_byte(self, b: int, _step_idx: int) -> None:
        if self._scalar_escape:
            self._scalar_buf.append(b)
            self._scalar_escape = False
            return
        if b == ord("\\"):
            self._scalar_buf.append(b)
            self._scalar_escape = True
            return
        if b == ord('"'):
            raw_quoted = b'"' + bytes(self._scalar_buf) + b'"'
            try:
                key_str = json.loads(raw_quoted.decode("utf-8"))
            except Exception:
                key_str = self._scalar_buf.decode("utf-8", errors="replace")
            self._scalar_mode = None
            self._scalar_buf.clear()
            if self._stack:
                self._stack[-1].current_key = str(key_str)
                self._stack[-1].phase = _ObjPhase.EXPECT_COLON.value
            return
        self._scalar_buf.append(b)

    def _consume_string_byte(self, b: int, step_idx: int) -> None:
        self._scalar_buf.append(b)
        if self._scalar_escape:
            self._scalar_escape = False
            return
        if b == ord("\\"):
            self._scalar_escape = True
            return
        if b == ord('"'):
            raw = bytes(self._scalar_buf)
            try:
                val = json.loads(raw.decode("utf-8"))
            except Exception:
                val = raw[1:-1].decode("utf-8", errors="replace")
            path = self._scalar_path
            start_b = self._scalar_start_byte
            start_s = self._scalar_start_step
            self._scalar_mode = None
            self._scalar_buf.clear()
            self._record_completed_value(
                path=path,
                value=val,
                start_byte=start_b,
                end_byte=self.byte_offset + 1,
                start_step=start_s,
                end_step=step_idx + 1,
                is_scalar=True,
            )

    def _finish_number_or_literal(self, step_idx: int, *, end_byte_override: int | None = None) -> None:
        raw_str = self._scalar_buf.decode("utf-8", errors="replace")
        try:
            val = json.loads(raw_str)
        except Exception:
            val = raw_str
        path = self._scalar_path
        start_b = self._scalar_start_byte
        start_s = self._scalar_start_step
        end_b = self.byte_offset if end_byte_override is None else end_byte_override
        end_s = max(start_s + 1, step_idx + (1 if end_byte_override is not None else 0))
        self._scalar_mode = None
        self._scalar_buf.clear()
        self._record_completed_value(
            path=path,
            value=val,
            start_byte=start_b,
            end_byte=end_b,
            start_step=start_s,
            end_step=end_s,
            is_scalar=True,
        )

    def _close_container(self, step_idx: int) -> None:
        frame = self._stack.pop()
        self.closed_containers.add(frame.base_path)
        val: Any = frame.obj_values if frame.kind == _ContainerKind.OBJECT else frame.items_values
        self._record_completed_value(
            path=frame.base_path,
            value=val,
            start_byte=frame.start_byte,
            end_byte=self.byte_offset + 1,
            start_step=frame.start_token_step,
            end_step=step_idx + 1,
            is_scalar=False,
        )

    def _record_completed_value(
        self,
        *,
        path: str,
        value: Any,
        start_byte: int,
        end_byte: int,
        start_step: int,
        end_step: int,
        is_scalar: bool,
    ) -> None:
        cf = CompletedField(
            path=path,
            value=value,
            byte_span=ByteSpan(start_byte, end_byte),
            token_span=TokenSpan(start_step, max(start_step + 1, end_step)),
            is_scalar=is_scalar,
        )
        self.completed_fields[path] = cf
        if not self._stack:
            self.root_finished = True
            return

        parent = self._stack[-1]
        if parent.kind == _ContainerKind.OBJECT:
            if parent.obj_values is not None:
                parent.obj_values[parent.current_key] = value
            parent.phase = _ObjPhase.AFTER_VALUE.value
        else:
            if parent.items_values is not None:
                parent.items_values.append(value)
            parent.phase = _ArrPhase.AFTER_VALUE.value
