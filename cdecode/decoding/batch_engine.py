"""Continuous Batched & Concurrent Constrained Inference Engine (`ConstrainedBatchEngine`).

Provides C-Platform production serving primitives:
  - Shared compiled `MaskCompiler` pool keyed by schema digest so concurrent workers reuse
    finite-state transition and vocabulary bitset caches with zero recompilation overhead.
  - Idempotency-key request deduplication (`idempotency_key` -> cached `DecodeResult`).
  - Heterogeneous per-request schemas, semantic invariants, decoding modes (`standard`,
    `speculative`, `smc`), and conformal risk certificates.
  - Thread-safe latency percentile (`p50`, `p95`, `p99`) and cache efficiency telemetry.
"""

from __future__ import annotations

import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from cdecode.calibration.conformal import SplitConformalCalibrator
from cdecode.core.errors import CDecodeError
from cdecode.core.types import DecodeConfig, DecodeMode, DecodeResult, TokenizerProtocol
from cdecode.decoding.smc import GrammarCreditTable, TwistedSMCDecoder
from cdecode.decoding.speculative import SpeculativeConstrainedDecoder
from cdecode.decoding.standard import StandardConstrainedDecoder
from cdecode.grammar.pda import compile_ebnf
from cdecode.lm.transformer import LanguageModel
from cdecode.schema.compiler import CompiledSchema, compile_json_schema
from cdecode.schema.registry import SchemaRegistry
from cdecode.semantics.interval_solver import SemanticInvariantSolver
from cdecode.vocab.mask_compiler import MaskCompiler
from cdecode.vocab.trie import VocabularyTrie


@dataclass(frozen=True)
class BatchDecodeRequest:
    """Single structured generation job submitted to `ConstrainedBatchEngine`."""

    request_id: str
    prompt: str = ""
    schema: Mapping[str, Any] | None = None
    schema_ref: tuple[str, str | None] | None = None  # (name, version) in SchemaRegistry
    ebnf_grammar: str | None = None
    invariants: tuple[str, ...] = ()
    config: DecodeConfig = field(default_factory=DecodeConfig)
    idempotency_key: str | None = None


@dataclass(frozen=True)
class EngineMetricsSnapshot:
    """Aggregated operational metrics for a `ConstrainedBatchEngine`."""

    total_requests: int
    idempotent_hits: int
    compiled_mask_caches: int
    total_tokens_emitted: int
    total_lm_forward_calls: int
    total_jump_forward_tokens: int
    p50_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    mean_mask_cache_hit_rate: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_requests": self.total_requests,
            "idempotent_hits": self.idempotent_hits,
            "compiled_mask_caches": self.compiled_mask_caches,
            "total_tokens_emitted": self.total_tokens_emitted,
            "total_lm_forward_calls": self.total_lm_forward_calls,
            "total_jump_forward_tokens": self.total_jump_forward_tokens,
            "p50_latency_ms": round(self.p50_latency_ms, 3),
            "p95_latency_ms": round(self.p95_latency_ms, 3),
            "p99_latency_ms": round(self.p99_latency_ms, 3),
            "mean_mask_cache_hit_rate": round(self.mean_mask_cache_hit_rate, 4),
        }


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, math.ceil(q * len(sorted_vals)) - 1))
    return sorted_vals[idx]


class ConstrainedBatchEngine:
    """Shared-cache concurrent constrained decoding runtime."""

    def __init__(
        self,
        lm: LanguageModel,
        tokenizer: TokenizerProtocol,
        *,
        draft_lm: LanguageModel | None = None,
        registry: SchemaRegistry | None = None,
        calibrator: SplitConformalCalibrator | None = None,
        max_workers: int = 4,
    ) -> None:
        self.lm = lm
        self.draft_lm = draft_lm
        self.tokenizer = tokenizer
        self.registry = registry or SchemaRegistry()
        self.calibrator = calibrator
        self.max_workers = max(1, max_workers)

        self._lock = threading.RLock()
        self._shared_trie = VocabularyTrie.from_tokenizer(tokenizer)
        self._mask_compilers: dict[str, MaskCompiler] = {}
        self._credit_tables: dict[str, GrammarCreditTable] = {}
        self._idempotency_store: dict[str, DecodeResult] = {}
        self._idempotency_inflight: dict[str, threading.Event] = {}
        self._idempotency_errors: dict[str, BaseException] = {}

        self._latencies_ms: list[float] = []
        self._total_requests = 0
        self._idempotent_hits = 0
        self._total_tokens = 0
        self._total_lm_calls = 0
        self._total_jf_tokens = 0

    def _resolve_constraint_and_compiler(
        self, req: BatchDecodeRequest
    ) -> tuple[Any, MaskCompiler, Mapping[str, Any] | None, str]:
        with self._lock:
            compiled_schema: CompiledSchema | None = None
            raw_schema: Mapping[str, Any] | None = None
            if req.schema_ref is not None:
                name, ver = req.schema_ref
                rec = self.registry.get(name, ver)
                compiled_schema = rec.compiled
                raw_schema = compiled_schema.schema
                cache_key = rec.digest
                constraint = compiled_schema.machine
            elif req.schema is not None:
                compiled_schema = compile_json_schema(req.schema)
                raw_schema = compiled_schema.schema
                cache_key = compiled_schema.digest
                constraint = compiled_schema.machine
            elif req.ebnf_grammar is not None:
                import hashlib

                digest = hashlib.sha256(req.ebnf_grammar.encode("utf-8")).hexdigest()
                cache_key = f"ebnf:{digest}"
                existing_mc = self._mask_compilers.get(cache_key)
                if existing_mc is not None:
                    return existing_mc.constraint, existing_mc, None, cache_key
                constraint = compile_ebnf(req.ebnf_grammar)
            else:
                raise CDecodeError(
                    "BatchDecodeRequest must provide one of `schema`, `schema_ref`, or `ebnf_grammar`",
                    code="INVALID_REQUEST",
                )

            mc = self._mask_compilers.get(cache_key)
            if mc is None:
                mc = MaskCompiler(constraint, self._shared_trie)
                self._mask_compilers[cache_key] = mc
            return constraint, mc, raw_schema, cache_key

    def run_one(self, req: BatchDecodeRequest) -> DecodeResult:
        t0 = time.perf_counter()
        idem_owner_event: threading.Event | None = None
        if req.idempotency_key is not None:
            wait_ev: threading.Event | None = None
            with self._lock:
                cached_res = self._idempotency_store.get(req.idempotency_key)
                if cached_res is not None:
                    self._total_requests += 1
                    self._idempotent_hits += 1
                    return cached_res
                existing_ev = self._idempotency_inflight.get(req.idempotency_key)
                if existing_ev is not None:
                    wait_ev = existing_ev
                else:
                    idem_owner_event = threading.Event()
                    self._idempotency_inflight[req.idempotency_key] = idem_owner_event

            if wait_ev is not None:
                wait_ev.wait()
                with self._lock:
                    if req.idempotency_key in self._idempotency_store:
                        self._total_requests += 1
                        self._idempotent_hits += 1
                        return self._idempotency_store[req.idempotency_key]
                    err = self._idempotency_errors.get(req.idempotency_key)
                    if err is not None:
                        raise err

        try:
            constraint, mc, raw_schema, digest = self._resolve_constraint_and_compiler(req)
            solver = (
                SemanticInvariantSolver.from_expressions(req.invariants, schema=raw_schema)
                if req.invariants
                else None
            )

            mode = req.config.mode
            if mode == DecodeMode.SPECULATIVE and not req.invariants:
                decoder_spec = SpeculativeConstrainedDecoder(
                    self.lm,
                    self.tokenizer,
                    constraint,
                    draft_lm=self.draft_lm,
                    mask_compiler=mc,
                    calibrator=self.calibrator,
                    schema_digest=digest,
                )
                res = decoder_spec.decode(req.prompt, config=req.config)
            elif mode == DecodeMode.TWISTED_SMC and not req.invariants:
                with self._lock:
                    ct = self._credit_tables.setdefault(digest, GrammarCreditTable())
                decoder_smc = TwistedSMCDecoder(
                    self.lm,
                    self.tokenizer,
                    constraint,
                    mask_compiler=mc,
                    credit_table=ct,
                    calibrator=self.calibrator,
                    schema_digest=digest,
                )
                res = decoder_smc.decode(req.prompt, config=req.config)
            else:
                decoder_std = StandardConstrainedDecoder(
                    self.lm,
                    self.tokenizer,
                    constraint,
                    mask_compiler=mc,
                    semantic_solver=solver,
                    calibrator=self.calibrator,
                    schema_digest=digest,
                )
                res = decoder_std.decode(req.prompt, config=req.config)

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            with self._lock:
                self._total_requests += 1
                self._total_tokens += res.total_steps
                self._total_lm_calls += res.lm_forward_calls
                self._total_jf_tokens += res.jump_forward_tokens
                self._latencies_ms.append(elapsed_ms)
                if req.idempotency_key is not None:
                    self._idempotency_store[req.idempotency_key] = res
                    self._idempotency_inflight.pop(req.idempotency_key, None)
            if idem_owner_event is not None:
                idem_owner_event.set()
            return res
        except BaseException as exc:
            if idem_owner_event is not None and req.idempotency_key is not None:
                with self._lock:
                    self._idempotency_errors[req.idempotency_key] = exc
                    self._idempotency_inflight.pop(req.idempotency_key, None)
                idem_owner_event.set()
            raise

    def run_batch(self, requests: Sequence[BatchDecodeRequest], *, parallel: bool = False) -> list[DecodeResult]:
        """Execute a batch of constrained requests sharing compiled vocabulary mask caches."""
        if not requests:
            return []
        if not parallel or self.max_workers == 1 or len(requests) == 1:
            return [self.run_one(r) for r in requests]
        with ThreadPoolExecutor(max_workers=min(self.max_workers, len(requests))) as pool:
            return list(pool.map(self.run_one, requests))

    def metrics_snapshot(self) -> EngineMetricsSnapshot:
        with self._lock:
            lats = sorted(self._latencies_ms)
            hit_rates = [mc.metrics.hit_rate for mc in self._mask_compilers.values()]
            mean_hr = (sum(hit_rates) / len(hit_rates)) if hit_rates else 0.0
            return EngineMetricsSnapshot(
                total_requests=self._total_requests,
                idempotent_hits=self._idempotent_hits,
                compiled_mask_caches=len(self._mask_compilers),
                total_tokens_emitted=self._total_tokens,
                total_lm_forward_calls=self._total_lm_calls,
                total_jump_forward_tokens=self._total_jf_tokens,
                p50_latency_ms=_percentile(lats, 0.50),
                p95_latency_ms=_percentile(lats, 0.95),
                p99_latency_ms=_percentile(lats, 0.99),
                mean_mask_cache_hit_rate=mean_hr,
            )
