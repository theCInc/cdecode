"""Typed exception hierarchy for cdecode."""

from __future__ import annotations

from typing import Any


class CDecodeError(Exception):
    """Base exception for all cdecode compilation, verification, and runtime failures."""

    def __init__(self, message: str, *, code: str = "CDECODE_ERROR", details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.details: dict[str, Any] = details or {}

    def to_dict(self) -> dict[str, Any]:
        return {
            "error": self.code,
            "message": self.message,
            "details": dict(self.details),
        }


class RegexSyntaxError(CDecodeError):
    """Raised when a byte or Unicode regular expression cannot be parsed or compiled."""

    def __init__(self, message: str, *, pattern: str = "", position: int | None = None) -> None:
        details: dict[str, Any] = {"pattern": pattern}
        if position is not None:
            details["position"] = position
        loc = f" at index {position}" if position is not None else ""
        super().__init__(f"Regex syntax error{loc}: {message}", code="REGEX_SYNTAX_ERROR", details=details)
        self.pattern = pattern
        self.position = position


class GrammarSyntaxError(CDecodeError):
    """Raised when an EBNF grammar contains syntax errors, undefined symbols, or empty start language."""

    def __init__(self, message: str, *, line: int | None = None, column: int | None = None, rule: str | None = None) -> None:
        details: dict[str, Any] = {}
        if line is not None:
            details["line"] = line
        if column is not None:
            details["column"] = column
        if rule is not None:
            details["rule"] = rule
        loc_parts = []
        if rule:
            loc_parts.append(f"rule '{rule}'")
        if line is not None:
            loc_parts.append(f"line {line}" + (f":{column}" if column is not None else ""))
        loc = f" ({', '.join(loc_parts)})" if loc_parts else ""
        super().__init__(f"Grammar error{loc}: {message}", code="GRAMMAR_SYNTAX_ERROR", details=details)
        self.line = line
        self.column = column
        self.rule = rule


class SchemaCompilationError(CDecodeError):
    """Raised when a JSON Schema definition is invalid, recursive without base case, or unsupported."""

    def __init__(self, message: str, *, schema_path: str = "$") -> None:
        super().__init__(
            f"Schema compilation failed at '{schema_path}': {message}",
            code="SCHEMA_COMPILATION_ERROR",
            details={"schema_path": schema_path},
        )
        self.schema_path = schema_path


class SchemaCompatibilityError(CDecodeError):
    """Raised when a candidate schema version breaks pinned backward/forward contract rules."""

    def __init__(self, message: str, *, breaking_changes: list[str] | None = None) -> None:
        changes = breaking_changes or []
        super().__init__(
            message,
            code="SCHEMA_COMPATIBILITY_ERROR",
            details={"breaking_changes": changes},
        )
        self.breaking_changes = changes


class SemanticInvariantError(CDecodeError):
    """Raised when a semantic invariant DSL expression fails to parse or cannot be satisfied."""

    def __init__(
        self,
        message: str,
        *,
        invariant_name: str | None = None,
        field_path: str | None = None,
        backtracks_attempted: int = 0,
    ) -> None:
        details: dict[str, Any] = {"backtracks_attempted": backtracks_attempted}
        if invariant_name is not None:
            details["invariant_name"] = invariant_name
        if field_path is not None:
            details["field_path"] = field_path
        super().__init__(message, code="SEMANTIC_INVARIANT_ERROR", details=details)
        self.invariant_name = invariant_name
        self.field_path = field_path
        self.backtracks_attempted = backtracks_attempted


class UnsatisfiableConstraintError(CDecodeError):
    """Raised when the grammar or semantic solver reaches a state with zero valid continuations."""

    def __init__(self, message: str, *, step: int = 0, prefix_preview: str = "") -> None:
        super().__init__(
            message,
            code="UNSATISFIABLE_CONSTRAINT",
            details={"step": step, "prefix_preview": prefix_preview},
        )
        self.step = step
        self.prefix_preview = prefix_preview


class VocabularyMismatchError(CDecodeError):
    """Raised when token IDs or mask dimensions do not match the compiled vocabulary."""

    def __init__(self, message: str, *, expected_size: int | None = None, actual_size: int | None = None) -> None:
        details: dict[str, Any] = {}
        if expected_size is not None:
            details["expected_size"] = expected_size
        if actual_size is not None:
            details["actual_size"] = actual_size
        super().__init__(message, code="VOCABULARY_MISMATCH", details=details)


class DecodeBudgetExceededError(CDecodeError):
    """Raised when decoding exceeds configured token, wall-clock, or backtrack limits."""

    def __init__(self, message: str, *, max_tokens: int | None = None, elapsed_ms: float | None = None) -> None:
        details: dict[str, Any] = {}
        if max_tokens is not None:
            details["max_tokens"] = max_tokens
        if elapsed_ms is not None:
            details["elapsed_ms"] = round(elapsed_ms, 3)
        super().__init__(message, code="DECODE_BUDGET_EXCEEDED", details=details)


class CalibrationError(CDecodeError):
    """Raised when conformal calibration has insufficient samples or invalid risk parameter alpha."""

    def __init__(self, message: str, *, sample_count: int | None = None, alpha: float | None = None) -> None:
        details: dict[str, Any] = {}
        if sample_count is not None:
            details["sample_count"] = sample_count
        if alpha is not None:
            details["alpha"] = alpha
        super().__init__(message, code="CALIBRATION_ERROR", details=details)
