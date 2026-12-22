"""Three-Valued Kleene Logic & Relational Interval Arithmetic Propagator for Partial JSON.

Evaluates cross-field semantic invariants continuously while JSON tokens stream in:
  - Eagerly refutes violated invariants mid-generation (e.g., `due_date < issue_date`,
    duplicate `unique($.items[*].sku)` keys as soon as the second duplicate closes, or
    partial sum of non-negative items already exceeding `max_total`).
  - Dynamically solves linear equality invariants (`$.subtotal + $.tax - $.discount == $.total`)
    for the single remaining unemitted numeric variable, synthesizing an exact literal or
    tight interval domain right before the decoder enters that field!
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from cdecode.core.types import NumericInterval, TruthValue
from cdecode.semantics.dsl import (
    BinaryExpr,
    CallExpr,
    Expr,
    ListExpr,
    LiteralExpr,
    PathExpr,
    UnaryExpr,
    extract_referenced_paths,
    parse_invariant,
)
from cdecode.semantics.streaming_json import StreamingJsonObserver


@dataclass(frozen=True, slots=True)
class InvariantSpec:
    """Compiled named semantic invariant rule."""

    name: str
    expression: str
    ast: Expr
    dependencies: tuple[str, ...]

    @classmethod
    def from_dsl(cls, name: str, expression: str) -> InvariantSpec:
        ast = parse_invariant(expression)
        deps = extract_referenced_paths(ast)
        return cls(name=name, expression=expression, ast=ast, dependencies=deps)


@dataclass(frozen=True, slots=True)
class InvariantViolation:
    """Diagnostic emitted as soon as an invariant evaluates to Kleene VIOLATED."""

    invariant_name: str
    expression: str
    reason: str
    involved_paths: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class DerivedFieldDomain:
    """Domain narrowing derived for an upcoming JSONPath before its tokens are sampled."""

    path: str
    interval: NumericInterval
    exact_wire_literals: tuple[bytes, ...] | None = None


@dataclass(frozen=True, slots=True)
class _PartialVal:
    """Internal abstract value: either concrete, a numeric interval [lo, hi], or unknown."""

    is_known: bool
    concrete: Any = None
    interval: NumericInterval | None = None

    @classmethod
    def from_concrete(cls, val: Any) -> _PartialVal:
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            fv = float(val)
            return cls(is_known=True, concrete=val, interval=NumericInterval(fv, fv, integer_only=isinstance(val, int)))
        return cls(is_known=True, concrete=val, interval=None)

    @classmethod
    def from_interval(cls, lo: float, hi: float) -> _PartialVal:
        iv = NumericInterval(lo, hi)
        if iv.is_singleton(1e-12):
            mid = 0.5 * (lo + hi)
            return cls(is_known=True, concrete=mid, interval=iv)
        return cls(is_known=False, concrete=None, interval=iv)

    @classmethod
    def unknown(cls) -> _PartialVal:
        return cls(is_known=False, concrete=None, interval=None)


class SemanticInvariantSolver:
    """Evaluates semantic invariants over partial streaming JSON and propagates field domains."""

    def __init__(
        self,
        invariants: Sequence[InvariantSpec] = (),
        *,
        schema_field_bounds: Mapping[str, NumericInterval] | None = None,
    ) -> None:
        self.invariants: tuple[InvariantSpec, ...] = tuple(invariants)
        self.schema_field_bounds: dict[str, NumericInterval] = dict(schema_field_bounds or {})

    @classmethod
    def from_expressions(
        cls,
        expressions: Sequence[str | tuple[str, str]],
        *,
        schema: Mapping[str, Any] | None = None,
    ) -> SemanticInvariantSolver:
        specs: list[InvariantSpec] = []
        for idx, item in enumerate(expressions):
            if isinstance(item, tuple):
                name, expr_str = item
            else:
                name, expr_str = f"inv_{idx + 1}", item
            specs.append(InvariantSpec.from_dsl(name, expr_str))
        bounds = extract_schema_numeric_bounds(schema) if schema is not None else {}
        return cls(specs, schema_field_bounds=bounds)

    def _lookup_bound(self, path: str) -> NumericInterval | None:
        if path in self.schema_field_bounds:
            return self.schema_field_bounds[path]
        # Normalize concrete array indices `$.items[2].amount` -> `$.items[*].amount`
        import re

        wildcarded = re.sub(r"\[\d+\]", "[*]", path)
        return self.schema_field_bounds.get(wildcarded)

    def check_partial(self, observer: StreamingJsonObserver) -> tuple[TruthValue, list[InvariantViolation]]:
        """Evaluate all invariants against `observer`'s current partial JSON state."""
        if not self.invariants:
            return TruthValue.SAT, []

        violations: list[InvariantViolation] = []
        all_sat = True

        for spec in self.invariants:
            tv = self._eval_truth(spec.ast, observer)
            if tv == TruthValue.VIOLATED:
                violations.append(
                    InvariantViolation(
                        invariant_name=spec.name,
                        expression=spec.expression,
                        reason=f"Invariant '{spec.name}' ({spec.expression}) refuted",
                        involved_paths=spec.dependencies,
                    )
                )
                all_sat = False
            elif tv == TruthValue.UNKNOWN:
                all_sat = False

        if violations:
            return TruthValue.VIOLATED, violations
        return (TruthValue.SAT if all_sat else TruthValue.UNKNOWN), []

    def derive_domain_for_path(
        self,
        observer: StreamingJsonObserver,
        target_path: str,
        *,
        is_integer_field: bool = False,
    ) -> DerivedFieldDomain | None:
        """Attempt algebraic solving of active invariants where `target_path` is the sole unknown!

        Evaluates `f(target_path)` at two probe points `x = 0` and `x = 1` to solve any affine
        equality `a * x + b == 0` (or inequality `a * x + b <= 0`) when all sibling dependencies
        have already been decoded!
        """
        tightened = self._lookup_bound(target_path) or NumericInterval(-math.inf, math.inf, integer_only=is_integer_field)
        changed = False

        for spec in self.invariants:
            if target_path not in spec.dependencies:
                continue
            # Check if every OTHER dependency of `spec` is already resolved!
            other_ready = True
            for dep in spec.dependencies:
                if dep == target_path:
                    continue
                _, done = observer.resolve_wildcard(dep)
                if not done:
                    other_ready = False
                    break
            if not other_ready:
                continue

            res = self._solve_affine_for_target(spec.ast, observer, target_path)
            if res is not None:
                tightened = tightened.intersect(
                    NumericInterval(res.low, res.high, integer_only=is_integer_field or res.integer_only)
                )
                changed = True

        if not changed:
            return None

        exact_lits: tuple[bytes, ...] | None = None
        if tightened.is_singleton(tol=1e-6):
            val = 0.5 * (tightened.low + tightened.high)
            if is_integer_field or tightened.integer_only:
                r = round(val)
                if abs(val - r) <= 1e-5:
                    exact_lits = (str(int(r)).encode("utf-8"),)
            else:
                # Emit canonical representations (e.g. `129.5` and `129.50` if 2-decimal currency!)
                rounded = round(val, 6)
                cands: list[bytes] = []
                if abs(rounded - round(rounded)) <= 1e-9:
                    iv = int(round(rounded))
                    cands.extend([f"{iv}".encode(), f"{iv}.0".encode(), f"{iv}.00".encode()])
                else:
                    s_clean = f"{rounded:.6f}".rstrip("0").rstrip(".")
                    cands.append(s_clean.encode("utf-8"))
                    s_2dec = f"{rounded:.2f}"
                    if abs(float(s_2dec) - rounded) <= 1e-6 and s_2dec.encode("utf-8") not in cands:
                        cands.append(s_2dec.encode("utf-8"))
                exact_lits = tuple(cands)

        return DerivedFieldDomain(path=target_path, interval=tightened, exact_wire_literals=exact_lits)

    def _solve_affine_for_target(
        self,
        node: Expr,
        observer: StreamingJsonObserver,
        target_path: str,
    ) -> NumericInterval | None:
        """Solve `L(x) <op> R(x)` (or `approx(L(x), R(x), tol)`) when `L - R` is affine in `x`."""
        op: str | None = None
        lhs: Expr | None = None
        rhs: Expr | None = None
        tol = 0.0

        if isinstance(node, BinaryExpr) and node.op in ("==", "<=", "<", ">=", ">"):
            op, lhs, rhs = node.op, node.left, node.right
        elif isinstance(node, CallExpr) and node.func == "approx" and len(node.args) in (2, 3):
            op = "=="
            lhs, rhs = node.args[0], node.args[1]
            if len(node.args) == 3:
                t_val = self._eval_val(node.args[2], observer, override={})
                tol = float(t_val.concrete) if t_val.is_known else 1e-6
            else:
                tol = 1e-6
        elif isinstance(node, BinaryExpr) and node.op == "=>":
            cond_tv = self._eval_truth(node.left, observer)
            if cond_tv == TruthValue.SAT:
                return self._solve_affine_for_target(node.right, observer, target_path)
            return None

        if op is None or lhs is None or rhs is None:
            return None

        # Evaluate diff(x) = lhs(x) - rhs(x) at x = 0, 1, 2 to verify linearity!
        pts: list[float] = []
        for probe in (0.0, 1.0, 2.0):
            lv = self._eval_val(lhs, observer, override={target_path: probe})
            rv = self._eval_val(rhs, observer, override={target_path: probe})
            if not (lv.is_known and rv.is_known):
                return None
            if not (isinstance(lv.concrete, (int, float)) and isinstance(rv.concrete, (int, float))):
                return None
            pts.append(float(lv.concrete) - float(rv.concrete))

        b = pts[0]
        a = pts[1] - pts[0]
        # Verify affine linearity: pts[2] == b + 2*a
        if abs(pts[2] - (b + 2.0 * a)) > 1e-7 or abs(a) < 1e-12:
            return None

        # Solve a * x + b <op> 0  =>  a * x <op> -b
        root = -b / a
        if op == "==":
            delta = abs(tol / a)
            return NumericInterval(root - delta, root + delta)
        if op in ("<=", "<"):
            # a * x <= -b
            return NumericInterval(-math.inf, root) if a > 0 else NumericInterval(root, math.inf)
        if op in (">=", ">"):
            return NumericInterval(root, math.inf) if a > 0 else NumericInterval(-math.inf, root)
        return None

    # --- Kleene 3-Valued Truth & Interval Evaluation ---

    def _eval_truth(self, node: Expr, observer: StreamingJsonObserver) -> TruthValue:
        if isinstance(node, BinaryExpr):
            if node.op == "and":
                lt = self._eval_truth(node.left, observer)
                if lt == TruthValue.VIOLATED:
                    return TruthValue.VIOLATED
                rt = self._eval_truth(node.right, observer)
                if rt == TruthValue.VIOLATED:
                    return TruthValue.VIOLATED
                if lt == TruthValue.SAT and rt == TruthValue.SAT:
                    return TruthValue.SAT
                return TruthValue.UNKNOWN

            if node.op == "or":
                lt = self._eval_truth(node.left, observer)
                if lt == TruthValue.SAT:
                    return TruthValue.SAT
                rt = self._eval_truth(node.right, observer)
                if rt == TruthValue.SAT:
                    return TruthValue.SAT
                if lt == TruthValue.VIOLATED and rt == TruthValue.VIOLATED:
                    return TruthValue.VIOLATED
                return TruthValue.UNKNOWN

            if node.op == "=>":
                # Kleene implication: (~A) or B
                lt = self._eval_truth(node.left, observer)
                if lt == TruthValue.VIOLATED:
                    return TruthValue.SAT
                rt = self._eval_truth(node.right, observer)
                if rt == TruthValue.SAT:
                    return TruthValue.SAT
                if lt == TruthValue.SAT and rt == TruthValue.VIOLATED:
                    return TruthValue.VIOLATED
                return TruthValue.UNKNOWN

            if node.op in ("==", "!=", "<", "<=", ">", ">=", "in"):
                return self._eval_comparison(node.op, node.left, node.right, observer)

        if isinstance(node, UnaryExpr) and node.op == "not":
            sub = self._eval_truth(node.operand, observer)
            if sub == TruthValue.SAT:
                return TruthValue.VIOLATED
            if sub == TruthValue.VIOLATED:
                return TruthValue.SAT
            return TruthValue.UNKNOWN

        if isinstance(node, CallExpr):
            if node.func == "unique" and len(node.args) == 1 and isinstance(node.args[0], PathExpr):
                vals, done = observer.resolve_wildcard(node.args[0].path)
                # Eagerly detect duplicate elements even BEFORE the array closes!
                seen_keys: set[str] = set()
                for v in vals:
                    k = repr(v)
                    if k in seen_keys:
                        return TruthValue.VIOLATED
                    seen_keys.add(k)
                return TruthValue.SAT if done else TruthValue.UNKNOWN

            if node.func == "approx" and len(node.args) in (2, 3):
                lv = self._eval_val(node.args[0], observer, override={})
                rv = self._eval_val(node.args[1], observer, override={})
                tol = 1e-6
                if len(node.args) == 3:
                    tv = self._eval_val(node.args[2], observer, override={})
                    if not tv.is_known:
                        return TruthValue.UNKNOWN
                    tol = float(tv.concrete)
                if lv.is_known and rv.is_known:
                    return (
                        TruthValue.SAT
                        if abs(float(lv.concrete) - float(rv.concrete)) <= tol + 1e-12
                        else TruthValue.VIOLATED
                    )
                if lv.interval is not None and rv.interval is not None:
                    # Check interval overlap within tolerance `tol`
                    if lv.interval.high + tol + 1e-12 < rv.interval.low or rv.interval.high + tol + 1e-12 < lv.interval.low:
                        return TruthValue.VIOLATED
                return TruthValue.UNKNOWN

        val = self._eval_val(node, observer, override={})
        if val.is_known:
            return TruthValue.SAT if bool(val.concrete) else TruthValue.VIOLATED
        return TruthValue.UNKNOWN

    def _eval_comparison(
        self,
        op: str,
        left_expr: Expr,
        right_expr: Expr,
        observer: StreamingJsonObserver,
    ) -> TruthValue:
        lv = self._eval_val(left_expr, observer, override={})
        rv = self._eval_val(right_expr, observer, override={})

        if lv.is_known and rv.is_known:
            a, b = lv.concrete, rv.concrete
            try:
                if op == "==":
                    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
                        res = abs(float(a) - float(b)) <= 1e-9
                    else:
                        res = a == b
                elif op == "!=":
                    res = a != b
                elif op == "<":
                    res = a < b
                elif op == "<=":
                    res = a <= b
                elif op == ">":
                    res = a > b
                elif op == ">=":
                    res = a >= b
                elif op == "in":
                    res = a in b
                else:
                    return TruthValue.UNKNOWN
                return TruthValue.SAT if res else TruthValue.VIOLATED
            except TypeError:
                return TruthValue.VIOLATED

        # Interval relational reasoning when one or both sides have partial numeric bounds!
        li = lv.interval
        ri = rv.interval
        if li is not None and ri is not None:
            if op == "==":
                if li.high < ri.low - 1e-9 or ri.high < li.low - 1e-9:
                    return TruthValue.VIOLATED
            elif op == "<=":
                if li.high <= ri.low + 1e-12:
                    return TruthValue.SAT
                if li.low > ri.high + 1e-9:
                    return TruthValue.VIOLATED
            elif op == "<":
                if li.high < ri.low - 1e-12:
                    return TruthValue.SAT
                if li.low >= ri.high - 1e-12:
                    return TruthValue.VIOLATED
            elif op == ">=":
                if li.low >= ri.high - 1e-12:
                    return TruthValue.SAT
                if li.high < ri.low - 1e-9:
                    return TruthValue.VIOLATED
            elif op == ">":
                if li.low > ri.high + 1e-12:
                    return TruthValue.SAT
                if li.high <= ri.low + 1e-12:
                    return TruthValue.VIOLATED

        return TruthValue.UNKNOWN

    def _eval_val(
        self,
        node: Expr,
        observer: StreamingJsonObserver,
        *,
        override: Mapping[str, Any],
    ) -> _PartialVal:
        if isinstance(node, LiteralExpr):
            return _PartialVal.from_concrete(node.value)

        if isinstance(node, ListExpr):
            elems = [self._eval_val(e, observer, override=override) for e in node.elements]
            if all(e.is_known for e in elems):
                return _PartialVal.from_concrete([e.concrete for e in elems])
            return _PartialVal.unknown()

        if isinstance(node, PathExpr):
            if node.path in override:
                return _PartialVal.from_concrete(override[node.path])
            if node.has_wildcard:
                vals, done = observer.resolve_wildcard(node.path)
                if done:
                    return _PartialVal.from_concrete(vals)
                return _PartialVal.unknown()
            cf = observer.completed_fields.get(node.path)
            if cf is not None:
                return _PartialVal.from_concrete(cf.value)
            bnd = self._lookup_bound(node.path)
            if bnd is not None:
                return _PartialVal.from_interval(bnd.low, bnd.high)
            return _PartialVal.unknown()

        if isinstance(node, UnaryExpr):
            sub = self._eval_val(node.operand, observer, override=override)
            if node.op == "-":
                if sub.is_known and isinstance(sub.concrete, (int, float)):
                    return _PartialVal.from_concrete(-sub.concrete)
                if sub.interval is not None:
                    return _PartialVal.from_interval(-sub.interval.high, -sub.interval.low)
            elif node.op == "not" and sub.is_known:
                return _PartialVal.from_concrete(not bool(sub.concrete))
            return _PartialVal.unknown()

        if isinstance(node, BinaryExpr) and node.op in ("+", "-", "*", "/", "%"):
            lv = self._eval_val(node.left, observer, override=override)
            rv = self._eval_val(node.right, observer, override=override)
            if lv.is_known and rv.is_known and isinstance(lv.concrete, (int, float)) and isinstance(rv.concrete, (int, float)):
                a, b = lv.concrete, rv.concrete
                if node.op == "+":
                    return _PartialVal.from_concrete(a + b)
                if node.op == "-":
                    return _PartialVal.from_concrete(a - b)
                if node.op == "*":
                    return _PartialVal.from_concrete(a * b)
                if node.op == "/":
                    return _PartialVal.unknown() if abs(b) < 1e-15 else _PartialVal.from_concrete(a / b)
                if node.op == "%":
                    return _PartialVal.unknown() if abs(b) < 1e-15 else _PartialVal.from_concrete(a % b)

            # Interval arithmetic propagation for '+' and '-'
            if lv.interval is not None and rv.interval is not None:
                if node.op == "+":
                    return _PartialVal.from_interval(lv.interval.low + rv.interval.low, lv.interval.high + rv.interval.high)
                if node.op == "-":
                    return _PartialVal.from_interval(lv.interval.low - rv.interval.high, lv.interval.high - rv.interval.low)
            return _PartialVal.unknown()

        if isinstance(node, CallExpr):
            return self._eval_call(node, observer, override=override)

        return _PartialVal.unknown()

    def _eval_call(
        self,
        node: CallExpr,
        observer: StreamingJsonObserver,
        *,
        override: Mapping[str, Any],
    ) -> _PartialVal:
        fn = node.func
        if fn in ("sum", "count", "min", "max") and len(node.args) == 1 and isinstance(node.args[0], PathExpr):
            p_expr = node.args[0]
            vals, done = observer.resolve_wildcard(p_expr.path)
            nums = [float(v) for v in vals if isinstance(v, (int, float)) and not isinstance(v, bool)]
            if done:
                if fn == "sum":
                    return _PartialVal.from_concrete(sum(nums))
                if fn == "count":
                    return _PartialVal.from_concrete(len(vals))
                if fn == "min":
                    return _PartialVal.from_concrete(min(nums)) if nums else _PartialVal.unknown()
                if fn == "max":
                    return _PartialVal.from_concrete(max(nums)) if nums else _PartialVal.unknown()

            # Partial open-array bounds!
            elem_bound = self._lookup_bound(p_expr.path)
            if fn == "count":
                return _PartialVal.from_interval(float(len(vals)), math.inf)
            if fn == "sum":
                partial_s = sum(nums)
                if elem_bound is not None and elem_bound.low >= 0.0:
                    return _PartialVal.from_interval(partial_s, math.inf)
                if elem_bound is not None and elem_bound.high <= 0.0:
                    return _PartialVal.from_interval(-math.inf, partial_s)
            if fn == "max" and nums:
                hi = elem_bound.high if elem_bound is not None else math.inf
                return _PartialVal.from_interval(max(nums), max(max(nums), hi))
            if fn == "min" and nums:
                lo = elem_bound.low if elem_bound is not None else -math.inf
                return _PartialVal.from_interval(min(min(nums), lo), min(nums))
            return _PartialVal.unknown()

        eval_args = [self._eval_val(a, observer, override=override) for a in node.args]
        if not all(a.is_known for a in eval_args):
            return _PartialVal.unknown()
        raw_args = [a.concrete for a in eval_args]

        if fn == "abs" and len(raw_args) == 1:
            return _PartialVal.from_concrete(abs(float(raw_args[0])))
        if fn == "round" and len(raw_args) in (1, 2):
            nd = int(raw_args[1]) if len(raw_args) == 2 else 0
            return _PartialVal.from_concrete(round(float(raw_args[0]), nd))
        if fn == "len" and len(raw_args) == 1 and hasattr(raw_args[0], "__len__"):
            return _PartialVal.from_concrete(len(raw_args[0]))
        if fn == "sum" and len(raw_args) == 1 and isinstance(raw_args[0], list):
            return _PartialVal.from_concrete(sum(float(x) for x in raw_args[0]))
        if fn == "count" and len(raw_args) == 1 and isinstance(raw_args[0], list):
            return _PartialVal.from_concrete(len(raw_args[0]))
        if fn == "startswith" and len(raw_args) == 2:
            return _PartialVal.from_concrete(str(raw_args[0]).startswith(str(raw_args[1])))
        if fn == "endswith" and len(raw_args) == 2:
            return _PartialVal.from_concrete(str(raw_args[0]).endswith(str(raw_args[1])))
        return _PartialVal.unknown()


def extract_schema_numeric_bounds(schema: Mapping[str, Any] | None) -> dict[str, NumericInterval]:
    """Recursively extract known `[minimum, maximum]` intervals per JSONPath from a JSON Schema."""
    if not isinstance(schema, Mapping):
        return {}
    bounds: dict[str, NumericInterval] = {}
    root = schema

    def _walk(sub: Mapping[str, Any], path: str, depth: int) -> None:
        if depth > 12 or not isinstance(sub, Mapping):
            return
        if "$ref" in sub and str(sub["$ref"]).startswith("#/"):
            parts = str(sub["$ref"])[2:].split("/")
            cur: Any = root
            for p in parts:
                cur = cur.get(p) if isinstance(cur, Mapping) else None
            if isinstance(cur, Mapping):
                _walk(cur, path, depth + 1)
            return

        t = sub.get("type")
        if t in ("integer", "number") or any(k in sub for k in ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum")):
            is_int = t == "integer"
            lo = -math.inf
            hi = math.inf
            if "minimum" in sub:
                lo = max(lo, float(sub["minimum"]))
            if "exclusiveMinimum" in sub:
                ex = float(sub["exclusiveMinimum"])
                lo = max(lo, float(math.floor(ex) + 1) if is_int else ex)
            if "maximum" in sub:
                hi = min(hi, float(sub["maximum"]))
            if "exclusiveMaximum" in sub:
                ex = float(sub["exclusiveMaximum"])
                hi = min(hi, float(math.ceil(ex) - 1) if is_int else ex)
            if not (math.isinf(lo) and math.isinf(hi)):
                bounds[path] = NumericInterval(lo, hi, integer_only=is_int)

        props = sub.get("properties")
        if isinstance(props, Mapping):
            for k, v in props.items():
                if isinstance(v, Mapping):
                    _walk(v, f"{path}.{k}", depth + 1)

        items = sub.get("items")
        if isinstance(items, Mapping):
            _walk(items, f"{path}[*]", depth + 1)

    _walk(schema, "$", 0)
    return bounds
