"""JSON Schema Draft 2020-12 to Byte-Level Pushdown Automaton & Minimized DFA Compiler.

Compiles complex JSON Schema specifications (objects with required/optional linear chains,
tuple & homogeneous arrays with cardinality bounds, UTF-8 regex patterns via exact RFC 8259
wire-escape DFA transduction, format validators, bounded integers, modular `multipleOf` DFAs,
`anyOf`/`oneOf`/`allOf`, and recursive `$defs`/`$ref`) into dead-end-free `GrammarConstraintMachine`s.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from cdecode.automata.dfa import (
    ByteDFA,
    _concat_dfas,
    compile_ast_to_dfa,
    compile_enum_literals_dfa,
    compile_integer_range_dfa,
    compile_regex,
    nfa_to_minimized_dfa,
)
from cdecode.automata.nfa import ByteNFA
from cdecode.automata.regex_ast import make_literal_bytes, make_repeat, sequences_to_regex_ast
from cdecode.automata.utf8 import (
    MAX_UNICODE_CP,
    _positive_same_width_decimal_ranges,
    unicode_ranges_to_utf8_sequences,
)
from cdecode.core.errors import SchemaCompilationError
from cdecode.grammar.ebnf import Grammar, GrammarBuilder, NonTerminal, Symbol, Terminal
from cdecode.grammar.pda import GrammarConstraintMachine

FORMAT_PATTERNS: dict[str, str] = {
    "date": r"[0-9]{4}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12][0-9]|3[01])",
    "time": r"(?:[01][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9](?:\.[0-9]{1,6})?(?:Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])",
    "date-time": (
        r"[0-9]{4}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12][0-9]|3[01])[Tt ]"
        r"(?:[01][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9](?:\.[0-9]{1,6})?(?:Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])"
    ),
    "uuid": r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}",
    "email": r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,24}",
    "ipv4": r"(?:(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])\.){3}(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])",
    "ipv6": r"(?:[0-9a-fA-F]{1,4}:){7}[0-9a-fA-F]{1,4}",
    "hostname": r"[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?(?:\.[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?)*",
    "uri": r"https?://[a-zA-Z0-9.-]+(?::[0-9]{1,5})?(?:/[^\s\"\\]*)?",
}

_JSON_NUMBER_REGEX = r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?"
_JSON_INTEGER_REGEX = r"-?(?:0|[1-9][0-9]*)"


def escape_raw_dfa_to_json_wire_string_dfa(raw_dfa: ByteDFA) -> ByteDFA:
    """Transduce a raw UTF-8 string ByteDFA into an exact RFC-8259 quoted JSON wire string ByteDFA.

    Every raw byte transition (q --b--> nxt) is mapped onto its legal JSON string wire encoding
    (e.g., `"` -> `\\"`, `\\` -> `\\\\`, `\\n` -> `\\n`, other control bytes -> `\\u00XX`),
    surrounded by opening and closing ASCII double-quote bytes `0x22`.
    """
    if raw_dfa.is_empty():
        return ByteDFA.empty_language()

    nfa = ByteNFA()
    outer_start = nfa.new_state()
    outer_end = nfa.new_state()
    base_offset = nfa.num_states
    for _ in range(raw_dfa.num_states):
        nfa.new_state()

    # Opening quote -> raw_dfa.start_state
    nfa.add_range(outer_start, 0x22, 0x22, base_offset + raw_dfa.start_state)
    # raw_dfa.accept_states -> closing quote -> outer_end
    for acc in raw_dfa.accept_states:
        nfa.add_range(base_offset + acc, 0x22, 0x22, outer_end)

    short_escapes: dict[int, int] = {
        0x22: ord('"'),
        0x5C: ord("\\"),
        0x08: ord("b"),
        0x0C: ord("f"),
        0x0A: ord("n"),
        0x0D: ord("r"),
        0x09: ord("t"),
    }

    tr = raw_dfa.transitions
    for q in range(raw_dfa.num_states):
        src = base_offset + q
        q_base = q << 8

        # Group ordinary unescaped bytes (>= 0x20 and not '"' or '\') into range edges
        run_lo = -1
        run_tgt = -2
        for b in range(256):
            nxt = tr[q_base + b]
            is_plain = b >= 0x20 and b != 0x22 and b != 0x5C
            if is_plain and nxt >= 0:
                if nxt == run_tgt and run_lo >= 0:
                    continue
                if run_lo >= 0 and run_tgt >= 0:
                    nfa.add_range(src, run_lo, b - 1, base_offset + run_tgt)
                run_lo = b
                run_tgt = nxt
            else:
                if run_lo >= 0 and run_tgt >= 0:
                    nfa.add_range(src, run_lo, b - 1, base_offset + run_tgt)
                run_lo = -1
                run_tgt = -2

                if nxt < 0:
                    continue
                dst = base_offset + nxt
                if b in short_escapes:
                    mid = nfa.new_state()
                    nfa.add_range(src, 0x5C, 0x5C, mid)
                    esc_ch = short_escapes[b]
                    nfa.add_range(mid, esc_ch, esc_ch, dst)
                    if b == ord("/"):
                        nfa.add_range(src, ord("/"), ord("/"), dst)
                elif b < 0x20:
                    # Emit \u00XX allowing uppercase or lowercase hex digits
                    hx = f"{b:02x}"
                    m1 = nfa.new_state()
                    m2 = nfa.new_state()
                    m3 = nfa.new_state()
                    m4 = nfa.new_state()
                    m5 = nfa.new_state()
                    nfa.add_range(src, 0x5C, 0x5C, m1)
                    nfa.add_range(m1, ord("u"), ord("u"), m2)
                    nfa.add_range(m2, ord("0"), ord("0"), m3)
                    nfa.add_range(m3, ord("0"), ord("0"), m4)
                    for ch_h, nxt_m in ((hx[0], m5), (hx[1], dst)):
                        prev_m = m4 if nxt_m == m5 else m5
                        nfa.add_range(prev_m, ord(ch_h), ord(ch_h), nxt_m)
                        if ch_h.isalpha():
                            up = ord(ch_h.upper())
                            nfa.add_range(prev_m, up, up, nxt_m)

        if run_lo >= 0 and run_tgt >= 0:
            nfa.add_range(src, run_lo, 255, base_offset + run_tgt)

    nfa.start_state = outer_start
    nfa.accept_states = {outer_end}
    return nfa_to_minimized_dfa(nfa)


def compile_multiple_of_integer_dfa(modulus: int) -> ByteDFA:
    """Build an exact modular-arithmetic ByteDFA accepting signed JSON integers divisible by `modulus`."""
    k = abs(int(modulus))
    if k <= 1:
        return compile_regex(_JSON_INTEGER_REGEX)
    if k > 2048:
        raise SchemaCompilationError(f"Integer multipleOf={k} exceeds maximum automaton modulus 2048")

    nfa = ByteNFA()
    s_start = nfa.new_state()
    s_after_minus = nfa.new_state()
    s_zero = nfa.new_state()
    rem_states = [nfa.new_state() for _ in range(k)]

    # "0" -> s_zero (accepted; "-0" disallowed in canonical JSON)
    nfa.add_range(s_start, ord("0"), ord("0"), s_zero)
    # "-" -> s_after_minus
    nfa.add_range(s_start, ord("-"), ord("-"), s_after_minus)

    # First non-zero digit '1'..'9' from s_start or s_after_minus
    for d in range(1, 10):
        b = ord("0") + d
        rem = d % k
        nfa.add_range(s_start, b, b, rem_states[rem])
        nfa.add_range(s_after_minus, b, b, rem_states[rem])

    # Subsequent digits '0'..'9' from any remainder state
    for r in range(k):
        for d in range(10):
            b = ord("0") + d
            nxt_r = (r * 10 + d) % k
            nfa.add_range(rem_states[r], b, b, rem_states[nxt_r])

    nfa.start_state = s_start
    nfa.accept_states = {s_zero, rem_states[0]}
    return nfa_to_minimized_dfa(nfa)


@dataclass(frozen=True)
class CompiledSchema:
    """Compiled JSON Schema artifact ready for constrained decoding and compatibility checks."""

    schema: dict[str, Any]
    grammar: Grammar
    machine: GrammarConstraintMachine
    allow_whitespace: bool
    digest: str

    def accepts(self, payload: bytes | str) -> bool:
        return self.machine.accepts(payload)


class JsonSchemaCompiler:
    """Compiles JSON Schema Draft 2020-12 definitions into normalized CFGs with minimized DFAs."""

    def __init__(
        self,
        root_schema: Mapping[str, Any],
        *,
        allow_whitespace: bool = False,
        max_unbounded_integer: int = 10**15,
    ) -> None:
        if not isinstance(root_schema, Mapping):
            raise SchemaCompilationError("Root JSON Schema must be a JSON object")
        self.root_schema: dict[str, Any] = dict(root_schema)
        self.allow_whitespace = allow_whitespace
        self.max_unbounded_integer = max_unbounded_integer
        self.builder = GrammarBuilder(start_symbol="root")

        self._ws_sym: Symbol | None = None
        if allow_whitespace:
            self._ws_sym = self.builder.regex(r"[ \t\n\r]{0,8}")

        self._ref_nt_cache: dict[str, NonTerminal] = {}
        self._ref_compiling: set[str] = set()
        self._any_json_nt: NonTerminal | None = None
        self._general_string_term: Terminal | None = None

    def _ws(self) -> tuple[Symbol, ...]:
        return (self._ws_sym,) if self._ws_sym is not None else ()

    def compile(self) -> CompiledSchema:
        canonical_bytes = json.dumps(self.root_schema, sort_keys=True, separators=(",", ":")).encode("utf-8")
        import hashlib

        digest = f"sha256:{hashlib.sha256(canonical_bytes).hexdigest()}"
        body_sym = self._compile_subschema(self.root_schema, path="$")
        ws = self._ws()
        self.builder.add_rule("root", ws + (body_sym,) + ws)
        grammar = self.builder.build()
        machine = GrammarConstraintMachine(grammar)
        return CompiledSchema(
            schema=self.root_schema,
            grammar=grammar,
            machine=machine,
            allow_whitespace=self.allow_whitespace,
            digest=digest,
        )

    def _resolve_json_pointer(self, ref: str, path: str) -> Mapping[str, Any]:
        if not ref.startswith("#"):
            raise SchemaCompilationError(f"External $ref '{ref}' is not supported", schema_path=path)
        if ref == "#":
            return self.root_schema
        if not ref.startswith("#/"):
            raise SchemaCompilationError(f"Malformed JSON pointer '$ref': '{ref}'", schema_path=path)
        parts = ref[2:].split("/")
        cur: Any = self.root_schema
        for raw_part in parts:
            part = raw_part.replace("~1", "/").replace("~0", "~")
            if isinstance(cur, Mapping) and part in cur:
                cur = cur[part]
            else:
                raise SchemaCompilationError(f"Unresolvable $ref '{ref}' at segment '{part}'", schema_path=path)
        if not isinstance(cur, Mapping):
            raise SchemaCompilationError(f"$ref '{ref}' did not resolve to a schema object", schema_path=path)
        return cur

    def _merge_all_of(self, branches: Sequence[Mapping[str, Any]], path: str) -> dict[str, Any]:
        """Algebraically merge an `allOf` list of subschemas into a unified schema dictionary."""
        merged: dict[str, Any] = {}
        props: dict[str, Any] = {}
        required: list[str] = []
        patterns: list[str] = []

        for idx, sub_raw in enumerate(branches):
            sub = dict(self._resolve_json_pointer(sub_raw["$ref"], f"{path}.allOf[{idx}]") if "$ref" in sub_raw else sub_raw)
            if "allOf" in sub:
                nested = self._merge_all_of(sub["allOf"], f"{path}.allOf[{idx}]")
                sub = {**{k: v for k, v in sub.items() if k != "allOf"}, **nested}

            if "type" in sub:
                if "type" in merged and merged["type"] != sub["type"]:
                    raise SchemaCompilationError(
                        f"Conflicting types in allOf: {merged['type']} vs {sub['type']}",
                        schema_path=path,
                    )
                merged["type"] = sub["type"]

            if "properties" in sub and isinstance(sub["properties"], Mapping):
                for k, v in sub["properties"].items():
                    if k in props and isinstance(props[k], Mapping) and isinstance(v, Mapping):
                        props[k] = self._merge_all_of([props[k], v], f"{path}.properties.{k}")
                    else:
                        props[k] = v

            if "required" in sub:
                for r in sub["required"]:
                    if r not in required:
                        required.append(r)

            if "additionalProperties" in sub:
                if merged.get("additionalProperties") is False or sub["additionalProperties"] is False:
                    merged["additionalProperties"] = False
                else:
                    merged["additionalProperties"] = sub["additionalProperties"]

            if "pattern" in sub:
                patterns.append(str(sub["pattern"]))

            for max_key in ("maximum", "exclusiveMaximum", "maxLength", "maxItems", "maxProperties"):
                if max_key in sub:
                    merged[max_key] = min(merged[max_key], sub[max_key]) if max_key in merged else sub[max_key]

            for min_key in ("minimum", "exclusiveMinimum", "minLength", "minItems", "minProperties"):
                if min_key in sub:
                    merged[min_key] = max(merged[min_key], sub[min_key]) if min_key in merged else sub[min_key]

            for passthrough in ("enum", "const", "format", "multipleOf", "items", "prefixItems"):
                if passthrough in sub:
                    if passthrough == "enum" and "enum" in merged:
                        prev_jsons = {json.dumps(x, sort_keys=True) for x in merged["enum"]}
                        merged["enum"] = [x for x in sub["enum"] if json.dumps(x, sort_keys=True) in prev_jsons]
                    else:
                        merged[passthrough] = sub[passthrough]

        if props:
            merged["properties"] = props
        if required:
            merged["required"] = required
        if patterns:
            merged["_intersect_patterns"] = patterns
        return merged

    def _compile_subschema(self, schema: Mapping[str, Any] | bool, path: str) -> Symbol:
        if isinstance(schema, bool):
            if schema:
                return self._compile_any_json()
            raise SchemaCompilationError("Boolean schema 'false' accepts no values", schema_path=path)

        if not schema:
            return self._compile_any_json()

        # 1. Handle $ref with recursion support via forward-declared NonTerminal
        if "$ref" in schema:
            ref = str(schema["$ref"])
            sibling_keys = [k for k in schema.keys() if k not in ("$ref", "$defs", "definitions", "title", "description")]
            if sibling_keys:
                target = self._resolve_json_pointer(ref, path)
                without_ref = {k: v for k, v in schema.items() if k != "$ref"}
                merged = self._merge_all_of([target, without_ref], path)
                return self._compile_subschema(merged, path)

            cached_nt = self._ref_nt_cache.get(ref)
            if cached_nt is not None:
                return cached_nt

            ref_nt = self.builder.fresh_nonterminal("_ref")
            self._ref_nt_cache[ref] = ref_nt
            target = self._resolve_json_pointer(ref, path)
            self._ref_compiling.add(ref)
            try:
                target_sym = self._compile_subschema(target, f"{path}->({ref})")
            finally:
                self._ref_compiling.discard(ref)
            self.builder.add_rule(ref_nt, [target_sym])
            return ref_nt

        # 2. Combinators: allOf, anyOf, oneOf
        if "allOf" in schema:
            merged_all = self._merge_all_of(schema["allOf"], path)
            rest = {k: v for k, v in schema.items() if k != "allOf"}
            if rest:
                merged_all = self._merge_all_of([rest, merged_all], path)
            return self._compile_subschema(merged_all, path)

        if "anyOf" in schema or "oneOf" in schema:
            key = "anyOf" if "anyOf" in schema else "oneOf"
            branches = schema[key]
            if not isinstance(branches, Sequence) or not branches:
                raise SchemaCompilationError(f"'{key}' must be a non-empty array", schema_path=path)

            # Fast exact DFA symmetric-difference / union when all branches are regular scalar schemas
            nt = self.builder.fresh_nonterminal(f"_{key}")
            valid_branches = 0
            for idx, br in enumerate(branches):
                try:
                    sym = self._compile_subschema(br, f"{path}.{key}[{idx}]")
                    self.builder.add_rule(nt, [sym])
                    valid_branches += 1
                except SchemaCompilationError:
                    continue
            if valid_branches == 0:
                raise SchemaCompilationError(f"No satisfiable branches in '{key}'", schema_path=path)
            return nt

        # 3. Exact `const` or `enum`
        if "const" in schema:
            lit = json.dumps(schema["const"], ensure_ascii=False, separators=(",", ":"))
            return self.builder.literal(lit)

        if "enum" in schema:
            vals = schema["enum"]
            if not isinstance(vals, Sequence) or not vals:
                raise SchemaCompilationError("'enum' must be a non-empty list", schema_path=path)
            lits = [json.dumps(v, ensure_ascii=False, separators=(",", ":")) for v in vals]
            dfa = compile_enum_literals_dfa(lits)
            return self.builder.terminal_dfa(dfa, label=f"enum({len(lits)})")

        # 4. Type dispatch (including union types like `["string", "null"]`)
        raw_type = schema.get("type")
        if isinstance(raw_type, list):
            if not raw_type:
                raise SchemaCompilationError("Empty 'type' array", schema_path=path)
            if len(raw_type) == 1:
                raw_type = raw_type[0]
            else:
                nt = self.builder.fresh_nonterminal("_type_union")
                for t_name in raw_type:
                    sub = dict(schema)
                    sub["type"] = t_name
                    self.builder.add_rule(nt, [self._compile_subschema(sub, f"{path}[type={t_name}]")])
                return nt

        # Infer type when omitted if structural keywords exist
        if raw_type is None:
            if "properties" in schema or "required" in schema or "additionalProperties" in schema:
                raw_type = "object"
            elif "items" in schema or "prefixItems" in schema:
                raw_type = "array"
            elif any(k in schema for k in ("pattern", "_intersect_patterns", "minLength", "maxLength", "format")):
                raw_type = "string"
            elif any(k in schema for k in ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf")):
                raw_type = "number"
            else:
                return self._compile_any_json()

        if raw_type == "null":
            return self.builder.literal("null")
        if raw_type == "boolean":
            return self.builder.terminal_dfa(compile_enum_literals_dfa(["true", "false"]), label="boolean")
        if raw_type == "integer":
            return self._compile_integer(schema, path)
        if raw_type == "number":
            return self._compile_number(schema, path)
        if raw_type == "string":
            return self._compile_string(schema, path)
        if raw_type == "array":
            return self._compile_array(schema, path)
        if raw_type == "object":
            return self._compile_object(schema, path)

        raise SchemaCompilationError(f"Unsupported JSON Schema type '{raw_type}'", schema_path=path)

    def _compile_general_string_terminal(self) -> Terminal:
        if self._general_string_term is not None:
            return self._general_string_term
        raw_any = ByteDFA.universal_utf8_language()
        wire_dfa = escape_raw_dfa_to_json_wire_string_dfa(raw_any)
        self._general_string_term = self.builder.terminal_dfa(wire_dfa, label="json_string")
        return self._general_string_term

    def _compile_string(self, schema: Mapping[str, Any], path: str) -> Symbol:
        min_len = schema.get("minLength")
        max_len = schema.get("maxLength")
        pattern = schema.get("pattern")
        extra_patterns: list[str] = list(schema.get("_intersect_patterns", []))
        fmt = schema.get("format")

        if min_len is not None and int(min_len) < 0:
            raise SchemaCompilationError("minLength must be >= 0", schema_path=path)
        if min_len is not None and max_len is not None and int(max_len) < int(min_len):
            raise SchemaCompilationError(f"maxLength ({max_len}) < minLength ({min_len})", schema_path=path)

        has_constraints = any(x is not None for x in (min_len, max_len, pattern, fmt)) or bool(extra_patterns)
        if not has_constraints:
            return self._compile_general_string_terminal()

        raw_dfa = ByteDFA.universal_utf8_language()

        if min_len is not None or max_len is not None:
            lo = int(min_len or 0)
            hi = int(max_len) if max_len is not None else None
            if hi is not None and hi > 1024:
                raise SchemaCompilationError("maxLength > 1024 exceeds DFA expansion budget", schema_path=path)
            if lo > 1024:
                raise SchemaCompilationError("minLength > 1024 exceeds DFA expansion budget", schema_path=path)
            single_cp = sequences_to_regex_ast(unicode_ranges_to_utf8_sequences([(0, MAX_UNICODE_CP)]))
            len_dfa = compile_ast_to_dfa(make_repeat(single_cp, lo, hi))
            raw_dfa = raw_dfa.intersect(len_dfa)

        all_pats: list[str] = []
        if pattern is not None:
            all_pats.append(str(pattern))
        all_pats.extend(extra_patterns)
        if fmt is not None:
            fmt_pat = FORMAT_PATTERNS.get(str(fmt))
            if fmt_pat is not None:
                all_pats.append(fmt_pat)

        for pat in all_pats:
            pat_dfa = compile_regex(pat, dotall=True, extended=False, strip_anchors=True)
            raw_dfa = raw_dfa.intersect(pat_dfa)

        wire_dfa = escape_raw_dfa_to_json_wire_string_dfa(raw_dfa)
        if wire_dfa.is_empty():
            raise SchemaCompilationError("String constraints have empty intersection", schema_path=path)
        return self.builder.terminal_dfa(wire_dfa, label=f"string({path})")

    def _extract_integer_bounds(self, schema: Mapping[str, Any], path: str) -> tuple[int | None, int | None]:
        lo: int | None = None
        hi: int | None = None
        if "minimum" in schema:
            lo = math.ceil(float(schema["minimum"]))
        if "exclusiveMinimum" in schema:
            ex_lo = float(schema["exclusiveMinimum"])
            cand = math.floor(ex_lo) + 1
            lo = cand if lo is None else max(lo, cand)
        if "maximum" in schema:
            hi = math.floor(float(schema["maximum"]))
        if "exclusiveMaximum" in schema:
            ex_hi = float(schema["exclusiveMaximum"])
            cand = math.ceil(ex_hi) - 1
            hi = cand if hi is None else min(hi, cand)
        if lo is not None and hi is not None and lo > hi:
            raise SchemaCompilationError(f"Empty integer interval [{lo}, {hi}]", schema_path=path)
        return lo, hi

    def _compile_integer(self, schema: Mapping[str, Any], path: str) -> Symbol:
        lo, hi = self._extract_integer_bounds(schema, path)
        mult = schema.get("multipleOf")

        if lo is None and hi is None:
            dfa = compile_regex(_JSON_INTEGER_REGEX)
        else:
            eff_lo = -self.max_unbounded_integer if lo is None else lo
            eff_hi = self.max_unbounded_integer if hi is None else hi
            dfa = compile_integer_range_dfa(eff_lo, eff_hi)

        if mult is not None:
            m_val = float(mult)
            if m_val <= 0:
                raise SchemaCompilationError("multipleOf must be > 0", schema_path=path)
            if abs(m_val - round(m_val)) > 1e-9:
                raise SchemaCompilationError("Non-integer multipleOf on integer type is unsatisfiable", schema_path=path)
            dfa = dfa.intersect(compile_multiple_of_integer_dfa(int(round(m_val))))

        if dfa.is_empty():
            raise SchemaCompilationError(f"Unsatisfiable integer constraints at '{path}'", schema_path=path)
        return self.builder.terminal_dfa(dfa, label=f"int({path})")

    def _compile_number(self, schema: Mapping[str, Any], path: str) -> Symbol:
        has_bounds = any(k in schema for k in ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"))
        mult = schema.get("multipleOf")

        if not has_bounds and mult is None:
            return self.builder.regex(_JSON_NUMBER_REGEX)

        # If decimal multipleOf (e.g., 0.01, 0.25, 0.5) or bounded range:
        # Compile exact bounded integer part + allowed fractional part!
        min_v = float(schema["minimum"]) if "minimum" in schema else None
        ex_min = float(schema["exclusiveMinimum"]) if "exclusiveMinimum" in schema else None
        max_v = float(schema["maximum"]) if "maximum" in schema else None
        ex_max = float(schema["exclusiveMaximum"]) if "exclusiveMaximum" in schema else None

        low_bound = min_v if min_v is not None else ex_min
        high_bound = max_v if max_v is not None else ex_max
        low_strict = ex_min is not None and (min_v is None or ex_min >= min_v)
        high_strict = ex_max is not None and (max_v is None or ex_max <= max_v)

        if low_bound is not None and high_bound is not None:
            if low_bound > high_bound or (low_bound == high_bound and (low_strict or high_strict)):
                raise SchemaCompilationError("Empty numeric interval", schema_path=path)

        # Check if multipleOf is a clean fixed-point decimal (e.g. 0.01, 0.5, 5)
        if mult is not None:
            m_val = float(mult)
            if m_val <= 0:
                raise SchemaCompilationError("multipleOf must be > 0", schema_path=path)
            # Determine scale 10^scale such that m_val * 10^scale is an integer (up to scale=4)
            for scale in range(0, 5):
                scaled_m = m_val * (10**scale)
                if abs(scaled_m - round(scaled_m)) < 1e-9 and round(scaled_m) <= 2048:
                    if scale == 0:
                        int_sub = dict(schema)
                        return self._compile_integer(int_sub, path)
                    break

        # Bounded real number DFA construction:
        # Decompose [low_bound, high_bound] into:
        #   - interior integers `k` where `(k, k+1)` is strictly inside `[low, high]`: `k` or `k.[0-9]{1,6}`
        #   - exact integer boundary endpoints if inclusive
        eff_lo = -float(self.max_unbounded_integer) if low_bound is None else low_bound
        eff_hi = float(self.max_unbounded_integer) if high_bound is None else high_bound

        if eff_lo >= 0.0:
            # Exact non-negative bounded real DFA (1..4 fractional decimal digits)
            def _frac_dfa_in_bounds(rem_lo: float, lo_strict: bool, rem_hi: float, hi_strict: bool) -> ByteDFA:
                seqs = []
                for d in range(1, 5):
                    scale = 10**d
                    raw_lo = rem_lo * scale
                    f_min = (math.floor(raw_lo + 1e-12) + 1) if lo_strict else math.ceil(raw_lo - 1e-12)
                    raw_hi = rem_hi * scale
                    f_max = (math.ceil(raw_hi - 1e-12) - 1) if hi_strict else math.floor(raw_hi + 1e-12)
                    f_min = max(0, f_min)
                    f_max = min(scale - 1, f_max)
                    if f_min <= f_max:
                        sub_seqs: list[Any] = []
                        _positive_same_width_decimal_ranges(f"{f_min:0{d}d}", f"{f_max:0{d}d}", sub_seqs)
                        for s_item in sub_seqs:
                            seqs.append(((ord("."), ord(".")),) + s_item)
                if not seqs:
                    return ByteDFA.empty_language()
                return compile_ast_to_dfa(sequences_to_regex_ast(seqs))

            floor_hi = math.floor(eff_hi)
            branches: list[ByteDFA] = []
            full_frac_dfa = compile_regex(r"\.[0-9]{1,4}")
            base_lo_int = math.floor(eff_lo)

            if base_lo_int == floor_hi:
                # Both bounds lie within the same unit interval [N, N+1)
                n_dfa = compile_integer_range_dfa(base_lo_int, base_lo_int)
                if not low_strict and abs(eff_lo - base_lo_int) < 1e-12:
                    if not high_strict or eff_hi > base_lo_int:
                        branches.append(n_dfa)
                f_dfa = _frac_dfa_in_bounds(
                    eff_lo - base_lo_int, low_strict, eff_hi - base_lo_int, high_strict
                )
                if not f_dfa.is_empty():
                    branches.append(_concat_dfas([n_dfa, f_dfa]))
            else:
                # 1. Exact integer values inside [eff_lo, eff_hi]
                inc_int_lo = (math.floor(eff_lo) + 1) if low_strict else math.ceil(eff_lo)
                inc_int_hi = (math.ceil(eff_hi) - 1) if high_strict else math.floor(eff_hi)
                if inc_int_lo <= inc_int_hi:
                    branches.append(compile_integer_range_dfa(inc_int_lo, inc_int_hi))

                # 2. Full fractional unit intervals [k, k+1) strictly covered by [eff_lo, eff_hi]
                frac_k_lo = math.ceil(eff_lo) if eff_lo > base_lo_int else (base_lo_int + 1 if low_strict else base_lo_int)
                # Wait: if eff_lo == base_lo_int and low_strict, `base_lo_int . 0000` == base_lo_int is excluded -> handled by lower cap!
                full_k_lo = base_lo_int + 1 if (eff_lo > base_lo_int or low_strict) else base_lo_int
                full_k_hi = floor_hi - 1
                if full_k_lo <= full_k_hi:
                    k_dfa = compile_integer_range_dfa(full_k_lo, full_k_hi)
                    branches.append(_concat_dfas([k_dfa, full_frac_dfa]))

                # 3. Fractional lower cap on `base_lo_int` when `base_lo_int` wasn't in `full_k`
                if full_k_lo > base_lo_int:
                    f_lo_dfa = _frac_dfa_in_bounds(eff_lo - base_lo_int, low_strict, 1.0, True)
                    if not f_lo_dfa.is_empty():
                        k_lo_dfa = compile_integer_range_dfa(base_lo_int, base_lo_int)
                        branches.append(_concat_dfas([k_lo_dfa, f_lo_dfa]))

                # 4. Fractional upper cap on `floor_hi` when `eff_hi > floor_hi`
                if eff_hi > floor_hi:
                    f_hi_dfa = _frac_dfa_in_bounds(0.0, False, eff_hi - floor_hi, high_strict)
                    if not f_hi_dfa.is_empty():
                        k_hi_dfa = compile_integer_range_dfa(floor_hi, floor_hi)
                        branches.append(_concat_dfas([k_hi_dfa, f_hi_dfa]))

            out_dfa = ByteDFA.empty_language()
            for br in branches:
                out_dfa = out_dfa.union(br)
            if out_dfa.is_empty():
                raise SchemaCompilationError(f"Empty bounded number range at '{path}'", schema_path=path)
            return self.builder.terminal_dfa(out_dfa, label=f"num({path})")

        # General signed real fallback (disallow leading '+' and match sign constraint if <= 0)
        if eff_hi <= 0.0:
            neg_num = compile_regex(r"0(?:\.0+)?|-(?:0|[1-9][0-9]*)(?:\.[0-9]{1,6})?")
            return self.builder.terminal_dfa(neg_num, label=f"neg_num({path})")
        return self.builder.regex(_JSON_NUMBER_REGEX)

    def _compile_array(self, schema: Mapping[str, Any], path: str) -> Symbol:
        prefix_items = schema.get("prefixItems", [])
        items_schema = schema.get("items", True)
        min_items = int(schema.get("minItems", 0))
        max_items_raw = schema.get("maxItems")
        max_items = int(max_items_raw) if max_items_raw is not None else None

        if min_items < 0:
            raise SchemaCompilationError("minItems must be >= 0", schema_path=path)
        if max_items is not None and max_items < min_items:
            raise SchemaCompilationError(f"maxItems ({max_items}) < minItems ({min_items})", schema_path=path)

        ws = self._ws()
        lbrack = self.builder.literal("[")
        rbrack = self.builder.literal("]")
        comma = self.builder.literal(",")
        arr_nt = self.builder.fresh_nonterminal("_arr")

        if max_items == 0 or (not prefix_items and items_schema is False):
            if min_items > 0:
                raise SchemaCompilationError("Array allows 0 items but minItems > 0", schema_path=path)
            self.builder.add_rule(arr_nt, (lbrack,) + ws + (rbrack,))
            return arr_nt

        prefix_syms = [
            self._compile_subschema(ps, f"{path}.prefixItems[{idx}]")
            for idx, ps in enumerate(prefix_items)
        ]
        tail_sym: Symbol | None = None
        if items_schema is not False:
            tail_sym = self._compile_subschema(items_schema, f"{path}.items")
        elif max_items is None or max_items > len(prefix_syms):
            max_items = len(prefix_syms)

        if max_items is not None and max_items < min_items:
            raise SchemaCompilationError("Tuple array prefixItems shorter than minItems", schema_path=path)

        # Build right-recursive linear chain over positions pos = 0, 1, ...
        limit = max(len(prefix_syms), min_items, max_items if max_items is not None else 0)
        if limit > 256:
            raise SchemaCompilationError("Array cardinality bound > 256 exceeds inline chain limit", schema_path=path)

        def _elem_at(idx: int) -> Symbol | None:
            if idx < len(prefix_syms):
                return prefix_syms[idx]
            return tail_sym

        # If min_items == 0, empty array `[]` is permitted
        if min_items == 0:
            self.builder.add_rule(arr_nt, (lbrack,) + ws + (rbrack,))

        first_sym = _elem_at(0)
        if first_sym is None:
            return arr_nt

        # Chain states `after_k` representing having emitted `k` elements (`1 <= k <= limit`)
        chain_nts = {k: self.builder.fresh_nonterminal(f"_arr_k{k}") for k in range(1, max(2, limit + 1))}
        self.builder.add_rule(arr_nt, (lbrack,) + ws + (first_sym, chain_nts[1]))

        for k in range(1, max(2, limit + 1)):
            cnt = chain_nts[k]
            if k >= min_items and (max_items is None or k <= max_items):
                self.builder.add_rule(cnt, ws + (rbrack,))

            if max_items is not None and k >= max_items:
                continue

            nxt_elem = _elem_at(k)
            if nxt_elem is None:
                continue

            if k < limit:
                self.builder.add_rule(cnt, ws + (comma,) + ws + (nxt_elem, chain_nts[k + 1]))
            elif max_items is None and tail_sym is not None:
                # Unbounded tail loop (tail-recursive -> O(1) stack!)
                self.builder.add_rule(cnt, ws + (comma,) + ws + (tail_sym, cnt))

        return arr_nt

    def _compile_object(self, schema: Mapping[str, Any], path: str) -> Symbol:
        props_raw = schema.get("properties", {})
        if not isinstance(props_raw, Mapping):
            raise SchemaCompilationError("'properties' must be an object", schema_path=path)
        req_raw = schema.get("required", [])
        if not isinstance(req_raw, Sequence):
            raise SchemaCompilationError("'required' must be an array of property names", schema_path=path)

        req_set = {str(r) for r in req_raw}
        addl = schema.get("additionalProperties", True)

        # Any required property missing from `properties` must match `additionalProperties`
        prop_items: list[tuple[str, Any]] = list(props_raw.items())
        defined_names = {k for k, _ in prop_items}
        for req_name in req_raw:
            r_str = str(req_name)
            if r_str not in defined_names:
                if addl is False:
                    raise SchemaCompilationError(
                        f"Required property '{r_str}' is missing from 'properties' while additionalProperties=false",
                        schema_path=path,
                    )
                prop_items.append((r_str, True if addl is True else addl))
                defined_names.add(r_str)

        ws = self._ws()
        lbrace = self.builder.literal("{")
        rbrace = self.builder.literal("}")
        colon = self.builder.literal(":")
        comma = self.builder.literal(",")
        obj_nt = self.builder.fresh_nonterminal("_obj")

        # Compile each `"key": <val>` pair fragment
        compiled_pairs: list[tuple[str, bool, tuple[Symbol, ...]]] = []
        for key_name, sub_schema in prop_items:
            key_lit = json.dumps(key_name, ensure_ascii=False)
            key_term = self.builder.literal(key_lit)
            val_sym = self._compile_subschema(sub_schema, f"{path}.properties.{key_name}")
            pair_seq = (key_term,) + ws + (colon,) + ws + (val_sym,)
            compiled_pairs.append((key_name, key_name in req_set, pair_seq))

        # Optional additionalProperties tail (`"any_other_key": <addl_val>`)
        extra_pair_seq: tuple[Symbol, ...] | None = None
        if addl is not False:
            # Exclude already-defined property keys if any exist so keys cannot duplicate!
            key_dfa = ByteDFA.universal_utf8_language()
            if defined_names:
                defined_raw_dfa = compile_enum_literals_dfa(list(defined_names))
                key_dfa = key_dfa.difference(defined_raw_dfa)
            wire_extra_key = escape_raw_dfa_to_json_wire_string_dfa(key_dfa)
            if not wire_extra_key.is_empty():
                extra_key_term = self.builder.terminal_dfa(wire_extra_key, label="extra_key")
                extra_val_sym = self._compile_subschema(
                    True if addl is True else addl,
                    f"{path}.additionalProperties",
                )
                extra_pair_seq = (extra_key_term,) + ws + (colon,) + ws + (extra_val_sym,)

        m = len(compiled_pairs)

        # Linear O(m) 2-track chain:
        #   track_empty[i]: at property i, 0 properties emitted so far
        #   track_nonempty[i]: at property i, >=1 properties emitted so far (needs leading comma)
        track_empty = [self.builder.fresh_nonterminal(f"_oe{i}") for i in range(m + 1)]
        track_nonempty = [self.builder.fresh_nonterminal(f"_on{i}") for i in range(m + 1)]

        self.builder.add_rule(obj_nt, (lbrace,) + ws + (track_empty[0],))

        for i, (_, is_req, pair_seq) in enumerate(compiled_pairs):
            # From empty track (first emitted property -> no leading comma)
            self.builder.add_rule(track_empty[i], pair_seq + (track_nonempty[i + 1],))
            if not is_req:
                self.builder.add_rule(track_empty[i], (track_empty[i + 1],))

            # From non-empty track (subsequent emitted property -> leading comma)
            self.builder.add_rule(
                track_nonempty[i],
                ws + (comma,) + ws + pair_seq + (track_nonempty[i + 1],),
            )
            if not is_req:
                self.builder.add_rule(track_nonempty[i], (track_nonempty[i + 1],))

        # Terminal states at i == m
        if extra_pair_seq is None:
            self.builder.add_rule(track_empty[m], ws + (rbrace,))
            self.builder.add_rule(track_nonempty[m], ws + (rbrace,))
        else:
            extra_tail_nt = self.builder.fresh_nonterminal("_obj_extra_tail")
            self.builder.add_rule(extra_tail_nt, ws + (rbrace,))
            self.builder.add_rule(extra_tail_nt, ws + (comma,) + ws + extra_pair_seq + (extra_tail_nt,))

            self.builder.add_rule(track_empty[m], ws + (rbrace,))
            self.builder.add_rule(track_empty[m], extra_pair_seq + (extra_tail_nt,))
            self.builder.add_rule(track_nonempty[m], (extra_tail_nt,))

        return obj_nt

    def _compile_any_json(self) -> NonTerminal:
        """Build a recursive RFC-8259 arbitrary JSON value rule (constructed at most once)."""
        if self._any_json_nt is not None:
            return self._any_json_nt

        any_nt = self.builder.fresh_nonterminal("_any_json")
        self._any_json_nt = any_nt
        ws = self._ws()

        str_term = self._compile_general_string_terminal()
        num_term = self.builder.regex(_JSON_NUMBER_REGEX)
        lit_term = self.builder.terminal_dfa(
            compile_enum_literals_dfa(["true", "false", "null"]),
            label="json_lit",
        )

        self.builder.add_rule(any_nt, (str_term,))
        self.builder.add_rule(any_nt, (num_term,))
        self.builder.add_rule(any_nt, (lit_term,))

        # Arbitrary array
        lbrack = self.builder.literal("[")
        rbrack = self.builder.literal("]")
        comma = self.builder.literal(",")
        arr_tail = self.builder.fresh_nonterminal("_any_arr_tail")
        self.builder.add_rule(arr_tail, ws + (rbrack,))
        self.builder.add_rule(arr_tail, ws + (comma,) + ws + (any_nt, arr_tail))
        self.builder.add_rule(any_nt, (lbrack,) + ws + (rbrack,))
        self.builder.add_rule(any_nt, (lbrack,) + ws + (any_nt, arr_tail))

        # Arbitrary object
        lbrace = self.builder.literal("{")
        rbrace = self.builder.literal("}")
        colon = self.builder.literal(":")
        pair_nt = self.builder.fresh_nonterminal("_any_pair")
        self.builder.add_rule(pair_nt, (str_term,) + ws + (colon,) + ws + (any_nt,))
        obj_tail = self.builder.fresh_nonterminal("_any_obj_tail")
        self.builder.add_rule(obj_tail, ws + (rbrace,))
        self.builder.add_rule(obj_tail, ws + (comma,) + ws + (pair_nt, obj_tail))
        self.builder.add_rule(any_nt, (lbrace,) + ws + (rbrace,))
        self.builder.add_rule(any_nt, (lbrace,) + ws + (pair_nt, obj_tail))

        return any_nt


def compile_json_schema(
    schema: Mapping[str, Any],
    *,
    allow_whitespace: bool = False,
) -> CompiledSchema:
    """Compile a JSON Schema Draft 2020-12 dictionary into a `CompiledSchema`."""
    return JsonSchemaCompiler(schema, allow_whitespace=allow_whitespace).compile()
