"""Version-pinned immutable SchemaRegistry and formal schema evolution compatibility analyzer."""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from typing import Any, Mapping

from cdecode.automata.dfa import ByteDFA, compile_enum_literals_dfa, compile_regex
from cdecode.core.errors import CDecodeError, SchemaCompatibilityError
from cdecode.schema.compiler import FORMAT_PATTERNS, CompiledSchema, compile_json_schema


@dataclass(frozen=True, slots=True)
class CompatibilityReport:
    """Result of comparing an existing consumer schema `old` against candidate producer schema `new`.

    In API contract evolution (C-Platform schema pinning), a new output schema `new_schema`
    is **backward-compatible** for existing downstream consumers expecting `old_schema` iff
    every payload valid under `new_schema` is also valid under `old_schema` (`L(new) <= L(old)`),
    OR for input/lenient consumer evolution, no required fields were dropped, no types widened,
    no enum variants added outside `old`, and string DFAs satisfy `L(new_field) <= L(old_field)`.
    """

    is_backward_compatible: bool
    breaking_changes: tuple[str, ...]
    non_breaking_changes: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_backward_compatible": self.is_backward_compatible,
            "breaking_changes": list(self.breaking_changes),
            "non_breaking_changes": list(self.non_breaking_changes),
        }


@dataclass(frozen=True)
class SchemaRecord:
    """Immutable pinned schema entry stored in a SchemaRegistry."""

    name: str
    version: str
    compiled: CompiledSchema
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def digest(self) -> str:
        return self.compiled.digest


def _string_domain_dfa(schema: Mapping[str, Any]) -> ByteDFA:
    """Extract the unquoted UTF-8 string domain DFA of a scalar string schema for inclusion checks."""
    if "const" in schema and isinstance(schema["const"], str):
        return compile_enum_literals_dfa([schema["const"]])
    if "enum" in schema:
        strs = [x for x in schema["enum"] if isinstance(x, str)]
        return compile_enum_literals_dfa(strs)

    dfa = ByteDFA.universal_utf8_language()
    if "pattern" in schema:
        dfa = dfa.intersect(compile_regex(str(schema["pattern"]), dotall=True))
    if "format" in schema and str(schema["format"]) in FORMAT_PATTERNS:
        dfa = dfa.intersect(compile_regex(FORMAT_PATTERNS[str(schema["format"])]))
    if "minLength" in schema or "maxLength" in schema:
        from cdecode.automata.dfa import compile_ast_to_dfa
        from cdecode.automata.regex_ast import make_repeat, sequences_to_regex_ast
        from cdecode.automata.utf8 import MAX_UNICODE_CP, unicode_ranges_to_utf8_sequences

        lo = int(schema.get("minLength", 0))
        hi = int(schema["maxLength"]) if "maxLength" in schema else None
        if lo <= 512 and (hi is None or hi <= 512):
            cp_ast = sequences_to_regex_ast(unicode_ranges_to_utf8_sequences([(0, MAX_UNICODE_CP)]))
            dfa = dfa.intersect(compile_ast_to_dfa(make_repeat(cp_ast, lo, hi)))
    return dfa


def check_output_schema_compatibility(
    old_schema: Mapping[str, Any],
    new_schema: Mapping[str, Any],
    *,
    path: str = "$",
) -> CompatibilityReport:
    """Verify whether upgrading a structured-output endpoint from `old_schema` to `new_schema`
    is safe for downstream consumers compiled against `old_schema`.

    Checks structural types, required fields, additionalProperties openness, numeric intervals,
    enum subsets, and **exact formal language inclusion `L(new_str) <= L(old_str)` via ByteDFA
    difference emptiness**!
    """
    breaking: list[str] = []
    non_breaking: list[str] = []

    def _compare(old: Mapping[str, Any], new: Mapping[str, Any], cur_path: str) -> None:
        old_t = old.get("type")
        new_t = new.get("type")

        old_types = set(old_t) if isinstance(old_t, list) else ({old_t} if old_t else set())
        new_types = set(new_t) if isinstance(new_t, list) else ({new_t} if new_t else set())
        if old_types and new_types:
            # Note: integer is a subtype of number in JSON Schema
            effective_old = set(old_types)
            if "number" in effective_old:
                effective_old.add("integer")
            if not new_types.issubset(effective_old):
                added_types = sorted(str(x) for x in (new_types - effective_old))
                breaking.append(f"{cur_path}: producer type widened with {added_types} (was {sorted(str(x) for x in old_types)})")
                return
            if new_types != old_types:
                non_breaking.append(f"{cur_path}: producer type narrowed from {sorted(str(x) for x in old_types)} to {sorted(str(x) for x in new_types)}")

        if "enum" in old:
            old_vals = {json.dumps(v, sort_keys=True) for v in old["enum"]}
            if "enum" in new:
                new_vals = {json.dumps(v, sort_keys=True) for v in new["enum"]}
                extra = new_vals - old_vals
                if extra:
                    breaking.append(f"{cur_path}: new enum variant(s) {sorted(extra)} unknown to old consumer")
                elif new_vals < old_vals:
                    non_breaking.append(f"{cur_path}: enum narrowed ({len(old_vals)} -> {len(new_vals)} variants)")
            elif "const" in new:
                c_val = json.dumps(new["const"], sort_keys=True)
                if c_val not in old_vals:
                    breaking.append(f"{cur_path}: const {c_val} is outside old enum")
            else:
                breaking.append(f"{cur_path}: enum constraint removed in new schema")

        # String DFA language inclusion L(new) <= L(old)
        if old_t == "string" and (new_t in ("string", None)):
            if any(k in old for k in ("pattern", "format", "minLength", "maxLength", "enum", "const")):
                old_dfa = _string_domain_dfa(old)
                new_dfa = _string_domain_dfa(new)
                diff = new_dfa.difference(old_dfa)
                if not diff.is_empty():
                    witness_bytes = diff.shortest_witness() or b""
                    witness = witness_bytes.decode("utf-8", errors="replace")
                    breaking.append(
                        f"{cur_path}: string domain widened; counterexample '{witness}' allowed by new schema but rejected by old"
                    )
                elif not old_dfa.difference(new_dfa).is_empty():
                    non_breaking.append(f"{cur_path}: string domain strictly narrowed")

        # Numeric bound inclusion
        if old_t in ("integer", "number") and new_t in ("integer", "number"):
            old_min = old.get("minimum", -float("inf"))
            new_min = new.get("minimum", -float("inf"))
            if new_min < old_min:
                breaking.append(f"{cur_path}: minimum lowered from {old_min} to {new_min}")
            elif new_min > old_min:
                non_breaking.append(f"{cur_path}: minimum tightened from {old_min} to {new_min}")

            old_max = old.get("maximum", float("inf"))
            new_max = new.get("maximum", float("inf"))
            if new_max > old_max:
                breaking.append(f"{cur_path}: maximum raised from {old_max} to {new_max}")
            elif new_max < old_max:
                non_breaking.append(f"{cur_path}: maximum tightened from {old_max} to {new_max}")

        # Object property compatibility
        if old_t == "object" or "properties" in old:
            old_req = set(old.get("required", []))
            new_req = set(new.get("required", []))
            dropped_req = sorted(old_req - new_req)
            if dropped_req:
                breaking.append(f"{cur_path}: previously required field(s) {dropped_req} became optional or removed")
            added_req = sorted(new_req - old_req)
            if added_req:
                # Producer guaranteeing MORE fields is safe ONLY if old allowed those fields!
                old_props = old.get("properties", {})
                old_addl = old.get("additionalProperties", True)
                for field_name in added_req:
                    if field_name not in old_props and old_addl is False:
                        breaking.append(
                            f"{cur_path}: newly added field '{field_name}' violates old additionalProperties=false"
                        )
                    else:
                        non_breaking.append(f"{cur_path}: field '{field_name}' is now always populated")

            old_props = old.get("properties", {})
            new_props = new.get("properties", {})
            old_addl = old.get("additionalProperties", True)
            for k, new_sub in new_props.items():
                if k in old_props:
                    if isinstance(old_props[k], Mapping) and isinstance(new_sub, Mapping):
                        _compare(old_props[k], new_sub, f"{cur_path}.{k}")
                elif old_addl is False:
                    breaking.append(f"{cur_path}.{k}: new property not permitted by old additionalProperties=false")
                else:
                    non_breaking.append(f"{cur_path}.{k}: optional additive property introduced")

        # Array element compatibility
        if old_t == "array" and new_t == "array":
            old_items = old.get("items")
            new_items = new.get("items")
            if isinstance(old_items, Mapping) and isinstance(new_items, Mapping):
                _compare(old_items, new_items, f"{cur_path}[*]")

    _compare(old_schema, new_schema, path)
    return CompatibilityReport(
        is_backward_compatible=(len(breaking) == 0),
        breaking_changes=tuple(breaking),
        non_breaking_changes=tuple(non_breaking),
    )


class SchemaRegistry:
    """Thread-safe content-addressed registry for version-pinned compiled JSON Schemas."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._by_name_ver: dict[tuple[str, str], SchemaRecord] = {}
        self._by_digest: dict[str, CompiledSchema] = {}
        self._versions_by_name: dict[str, list[str]] = {}

    def register(
        self,
        name: str,
        version: str,
        schema: Mapping[str, Any],
        *,
        allow_whitespace: bool = False,
        enforce_backward_compat: bool = False,
        metadata: Mapping[str, Any] | None = None,
    ) -> SchemaRecord:
        with self._lock:
            existing = self._by_name_ver.get((name, version))
            compiled = compile_json_schema(schema, allow_whitespace=allow_whitespace)
            if existing is not None:
                if existing.digest != compiled.digest:
                    raise CDecodeError(
                        f"Immutable schema pin violation: '{name}@{version}' already registered with digest {existing.digest}",
                        code="IMMUTABLE_PIN_VIOLATION",
                    )
                return existing

            prev_versions = self._versions_by_name.get(name, [])
            if enforce_backward_compat and prev_versions:
                latest_prev = self._by_name_ver[(name, prev_versions[-1])]
                report = check_output_schema_compatibility(latest_prev.compiled.schema, schema)
                if not report.is_backward_compatible:
                    raise SchemaCompatibilityError(
                        f"Schema '{name}@{version}' breaks backward compatibility with '{name}@{latest_prev.version}'",
                        breaking_changes=list(report.breaking_changes),
                    )

            shared_compiled = self._by_digest.setdefault(compiled.digest, compiled)
            rec = SchemaRecord(
                name=name,
                version=version,
                compiled=shared_compiled,
                metadata=dict(metadata or {}),
            )
            self._by_name_ver[(name, version)] = rec
            self._versions_by_name.setdefault(name, []).append(version)
            return rec

    def get(self, name: str, version: str | None = None) -> SchemaRecord:
        with self._lock:
            if version is None:
                vers = self._versions_by_name.get(name)
                if not vers:
                    raise CDecodeError(f"Unknown schema '{name}'", code="SCHEMA_NOT_FOUND")
                version = vers[-1]
            rec = self._by_name_ver.get((name, version))
            if rec is None:
                raise CDecodeError(f"Unknown pinned schema '{name}@{version}'", code="SCHEMA_NOT_FOUND")
            return rec

    def list_schemas(self) -> list[dict[str, Any]]:
        with self._lock:
            out: list[dict[str, Any]] = []
            for (name, ver), rec in self._by_name_ver.items():
                out.append(
                    {
                        "name": name,
                        "version": ver,
                        "digest": rec.digest,
                        "rules": len(rec.compiled.grammar.productions),
                        "terminals": len(rec.compiled.grammar.terminals),
                        "metadata": dict(rec.metadata),
                    }
                )
            return out
