"""Core immutable data models, protocols, and trace types for cdecode."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol, Sequence, runtime_checkable


class DecodeMode(str, Enum):
    """Constrained decoding execution algorithm."""

    STANDARD = "standard"
    SPECULATIVE = "speculative"
    TWISTED_SMC = "smc"


class RoutingAction(str, Enum):
    """Conformal risk-controlled action for an extracted structured record or field."""

    AUTO_COMMIT = "auto_commit"
    ESCALATE_REVIEW = "escalate_review"
    ABSTAIN_RETRY = "abstain_retry"


class TruthValue(str, Enum):
    """Three-valued Kleene logic outcome for partial streaming invariant evaluation."""

    SAT = "sat"
    VIOLATED = "violated"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class ByteSpan:
    """Half-open byte interval [start, end) within a generated UTF-8 payload."""

    start: int
    end: int

    @property
    def length(self) -> int:
        return max(0, self.end - self.start)


@dataclass(frozen=True, slots=True)
class TokenSpan:
    """Half-open generated-token index interval [start, end)."""

    start: int
    end: int

    @property
    def length(self) -> int:
        return max(0, self.end - self.start)


@dataclass(frozen=True, slots=True)
class NumericInterval:
    """Closed real or integer interval [low, high] used by the semantic domain propagator."""

    low: float
    high: float
    integer_only: bool = False

    def is_empty(self) -> bool:
        if self.low > self.high + 1e-12:
            return True
        if self.integer_only:
            import math
            return math.ceil(self.low - 1e-12) > math.floor(self.high + 1e-12)
        return False

    def is_singleton(self, tol: float = 1e-9) -> bool:
        return not self.is_empty() and abs(self.high - self.low) <= tol

    def contains(self, value: float, tol: float = 1e-9) -> bool:
        if self.integer_only and abs(value - round(value)) > tol:
            return False
        return (self.low - tol) <= value <= (self.high + tol)

    def intersect(self, other: NumericInterval) -> NumericInterval:
        return NumericInterval(
            low=max(self.low, other.low),
            high=min(self.high, other.high),
            integer_only=self.integer_only or other.integer_only,
        )


@dataclass(frozen=True, slots=True)
class SamplingParams:
    """Token sampling hyperparameters applied after grammar masking."""

    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 1.0
    min_p: float = 0.0
    seed: int | None = 42
    greedy: bool = False

    def __post_init__(self) -> None:
        if self.temperature < 0.0:
            raise ValueError(f"temperature must be >= 0.0, got {self.temperature}")
        if not (0.0 < self.top_p <= 1.0):
            raise ValueError(f"top_p must be in (0, 1], got {self.top_p}")
        if not (0.0 <= self.min_p <= 1.0):
            raise ValueError(f"min_p must be in [0, 1], got {self.min_p}")
        if self.top_k < 0:
            raise ValueError(f"top_k must be >= 0, got {self.top_k}")


@dataclass(frozen=True, slots=True)
class DecodeConfig:
    """Full configuration for a constrained decoding session."""

    max_new_tokens: int = 512
    max_time_ms: float = 30_000.0
    mode: DecodeMode = DecodeMode.STANDARD
    sampling: SamplingParams = field(default_factory=SamplingParams)
    enable_jump_forward: bool = True
    enable_token_healing: bool = True
    max_semantic_backtracks: int = 8
    # Speculative decoding parameters
    speculative_draft_k: int = 5
    # Twisted SMC parameters
    smc_num_particles: int = 8
    smc_ess_threshold: float = 0.5
    smc_use_twist_potential: bool = True
    # Trace verbosity
    record_step_traces: bool = True


@dataclass(frozen=True, slots=True)
class DecodeStepTrace:
    """Fine-grained telemetry for a single emitted token during constrained generation."""

    step: int
    token_id: int
    token_bytes: bytes
    is_forced_structural: bool
    is_jump_forward: bool
    valid_vocab_count: int
    pre_mask_acceptance_mass: float
    raw_token_logprob: float
    masked_token_logprob: float
    masked_entropy: float
    top1_top2_margin: float
    json_path: str
    mask_compile_us: float


@dataclass(frozen=True, slots=True)
class BacktrackEvent:
    """Record of an AST-checkpoint semantic backtrack and KV-cache rollback."""

    attempt: int
    invariant_name: str
    reason: str
    culprit_path: str
    rolled_back_from_step: int
    rolled_back_to_step: int
    banned_token_id: int


@dataclass(frozen=True, slots=True)
class SpeculativeStats:
    """Efficiency metrics for grammar-guided speculative verification."""

    draft_rounds: int
    draft_tokens_proposed: int
    draft_tokens_accepted: int
    bonus_tokens_emitted: int
    target_forward_calls: int
    jump_forward_tokens: int

    @property
    def acceptance_rate(self) -> float:
        if self.draft_tokens_proposed == 0:
            return 0.0
        return self.draft_tokens_accepted / self.draft_tokens_proposed

    @property
    def tokens_per_target_call(self) -> float:
        total = self.draft_tokens_accepted + self.bonus_tokens_emitted + self.jump_forward_tokens
        if self.target_forward_calls == 0:
            return float(total)
        return total / self.target_forward_calls


@dataclass(frozen=True, slots=True)
class SMCStats:
    """Diagnostics for Grammar-Aligned Twisted Sequential Monte Carlo decoding."""

    num_particles: int
    resampling_events: int
    min_ess: float
    final_ess: float
    log_marginal_likelihood: float
    particle_weights: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class FieldProvenance:
    """Per-JSON-field semantic uncertainty, token alignment, and conformal risk certificate."""

    path: str
    value: Any
    byte_span: ByteSpan
    token_span: TokenSpan
    semantic_token_count: int
    forced_token_count: int
    mean_semantic_logprob: float
    min_semantic_logprob: float
    mean_acceptance_mass: float
    min_acceptance_mass: float
    mean_semantic_entropy: float
    nonconformity_score: float
    calibrated_confidence: float
    conformal_threshold: float | None
    routing_action: RoutingAction


@dataclass(frozen=True, slots=True)
class ConformalCertificate:
    """Record-level distribution-free conformal risk evaluation."""

    target_alpha: float
    calibration_set_size: int
    threshold_q_hat: float
    record_nonconformity: float
    record_confidence: float
    action: RoutingAction
    escalated_fields: tuple[str, ...]
    drift_p_value: float | None = None
    drift_alert: bool = False


@dataclass(frozen=True)
class DecodeResult:
    """Complete result returned by any cdecode constrained generation engine."""

    text: str
    raw_bytes: bytes
    token_ids: tuple[int, ...]
    parsed_json: Any | None
    is_valid_grammar: bool
    is_valid_semantics: bool
    mode: DecodeMode
    total_steps: int
    lm_forward_calls: int
    jump_forward_tokens: int
    healed_prefix_tokens: int
    elapsed_ms: float
    mean_acceptance_mass: float
    log_grammar_mass_sum: float
    step_traces: tuple[DecodeStepTrace, ...] = ()
    backtracks: tuple[BacktrackEvent, ...] = ()
    field_provenance: tuple[FieldProvenance, ...] = ()
    conformal_certificate: ConformalCertificate | None = None
    speculative_stats: SpeculativeStats | None = None
    smc_stats: SMCStats | None = None
    schema_version_digest: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "token_ids": list(self.token_ids),
            "parsed_json": self.parsed_json,
            "is_valid_grammar": self.is_valid_grammar,
            "is_valid_semantics": self.is_valid_semantics,
            "mode": self.mode.value,
            "total_steps": self.total_steps,
            "lm_forward_calls": self.lm_forward_calls,
            "jump_forward_tokens": self.jump_forward_tokens,
            "healed_prefix_tokens": self.healed_prefix_tokens,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "mean_acceptance_mass": round(self.mean_acceptance_mass, 6),
            "log_grammar_mass_sum": round(self.log_grammar_mass_sum, 6),
            "backtrack_count": len(self.backtracks),
            "schema_version_digest": self.schema_version_digest,
            "fields": [
                {
                    "path": fp.path,
                    "value": fp.value,
                    "byte_span": [fp.byte_span.start, fp.byte_span.end],
                    "token_span": [fp.token_span.start, fp.token_span.end],
                    "semantic_token_count": fp.semantic_token_count,
                    "forced_token_count": fp.forced_token_count,
                    "min_acceptance_mass": round(fp.min_acceptance_mass, 6),
                    "nonconformity_score": round(fp.nonconformity_score, 6),
                    "calibrated_confidence": round(fp.calibrated_confidence, 6),
                    "routing_action": fp.routing_action.value,
                }
                for fp in self.field_provenance
            ],
            "conformal_certificate": (
                {
                    "target_alpha": self.conformal_certificate.target_alpha,
                    "calibration_set_size": self.conformal_certificate.calibration_set_size,
                    "threshold_q_hat": round(self.conformal_certificate.threshold_q_hat, 6),
                    "record_nonconformity": round(self.conformal_certificate.record_nonconformity, 6),
                    "record_confidence": round(self.conformal_certificate.record_confidence, 6),
                    "action": self.conformal_certificate.action.value,
                    "escalated_fields": list(self.conformal_certificate.escalated_fields),
                    "drift_alert": self.conformal_certificate.drift_alert,
                }
                if self.conformal_certificate is not None
                else None
            ),
        }


@runtime_checkable
class TokenizerProtocol(Protocol):
    """Minimal byte-accurate tokenizer contract required for constrained decoding."""

    @property
    def vocab_size(self) -> int: ...

    @property
    def eos_token_id(self) -> int: ...

    def encode(self, text: str) -> list[int]: ...

    def encode_bytes(self, data: bytes) -> list[int]: ...

    def decode(self, token_ids: Sequence[int]) -> str: ...

    def decode_bytes(self, token_ids: Sequence[int]) -> bytes: ...

    def token_bytes(self, token_id: int) -> bytes: ...

    def vocab_bytes_map(self) -> dict[int, bytes]: ...


@runtime_checkable
class GrammarConstraint(Protocol):
    """Abstract byte-level automaton / pushdown state machine contract."""

    def initial_state(self) -> Any: ...

    def is_accepting(self, state: Any) -> bool: ...

    def is_dead(self, state: Any) -> bool: ...

    def advance_byte(self, state: Any, byte_val: int) -> Any: ...

    def advance_bytes(self, state: Any, data: bytes) -> Any: ...

    def valid_next_bytes(self, state: Any) -> frozenset[int]: ...

    def forced_bytes(self, state: Any, max_len: int = 64) -> bytes: ...
