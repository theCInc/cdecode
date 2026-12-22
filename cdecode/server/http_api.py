"""Zero-dependency HTTP/JSON API Server for C-Platform Constrained Decoding & Schema Registry."""

from __future__ import annotations

import hmac
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from cdecode.automata.dfa import compile_regex
from cdecode.calibration.conformal import CalibrationSample, SplitConformalCalibrator
from cdecode.core.errors import CDecodeError
from cdecode.core.types import DecodeConfig, DecodeMode, SamplingParams
from cdecode.decoding.batch_engine import BatchDecodeRequest, ConstrainedBatchEngine
from cdecode.lm.adapters import ContextualNGramLM
from cdecode.lm.tokenizer import ByteBPETokenizer, default_structured_tokenizer
from cdecode.lm.transformer import LanguageModel, MicroTransformerLM, TransformerConfig
from cdecode.schema.registry import SchemaRegistry, check_output_schema_compatibility
from cdecode.core.bitset import HAS_NUMPY

MAX_BODY_BYTES = 1_048_576  # 1 MiB payload ceiling


class CDecodeServerState:
    """Shared thread-safe runtime state backing the HTTP sidecar service."""

    def __init__(
        self,
        *,
        lm: LanguageModel | None = None,
        draft_lm: LanguageModel | None = None,
        tokenizer: ByteBPETokenizer | None = None,
        auth_token: str | None = None,
    ) -> None:
        self.tokenizer = tokenizer or default_structured_tokenizer(340)
        if lm is not None:
            self.lm = lm
        elif HAS_NUMPY:
            t_lm = MicroTransformerLM(
                TransformerConfig(
                    vocab_size=self.tokenizer.vocab_size,
                    d_model=24,
                    n_heads=4,
                    n_kv_heads=2,
                    n_layers=2,
                    d_ff=48,
                    seed=42,
                )
            )
            self.lm = t_lm
        else:  # pragma: no cover
            self.lm = ContextualNGramLM(self.tokenizer.vocab_size, order=3)

        if draft_lm is not None:
            self.draft_lm = draft_lm
        else:
            ng = ContextualNGramLM(self.tokenizer.vocab_size, order=3)
            self.draft_lm = ng

        self.registry = SchemaRegistry()
        self.calibrator = SplitConformalCalibrator(target_alpha=0.10, mode="crc")
        self.engine = ConstrainedBatchEngine(
            self.lm,
            self.tokenizer,
            draft_lm=self.draft_lm,
            registry=self.registry,
            calibrator=self.calibrator,
        )
        self.auth_token = auth_token


def create_http_server(
    host: str = "127.0.0.1",
    port: int = 8790,
    *,
    state: CDecodeServerState | None = None,
    auth_token: str | None = None,
) -> ThreadingHTTPServer:
    """Construct a `ThreadingHTTPServer` bound to `(host, port)` (use `port=0` for ephemeral port)."""
    srv_state = state or CDecodeServerState(auth_token=auth_token)
    if auth_token is not None:
        srv_state.auth_token = auth_token

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
            return

        def _authorized(self) -> bool:
            expected = srv_state.auth_token
            if not expected:
                return True
            header = self.headers.get("Authorization", "")
            if not header.startswith("Bearer "):
                return False
            provided = header[len("Bearer ") :]
            return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))

        def _send_json(self, status: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            cl_header = self.headers.get("Content-Length", "0")
            length = int(cl_header)
            if length < 0 or length > MAX_BODY_BYTES:
                raise CDecodeError(f"Request body exceeds {MAX_BODY_BYTES} byte limit", code="PAYLOAD_TOO_LARGE")
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                parsed = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                raise CDecodeError(f"Malformed JSON request body: {exc}", code="INVALID_JSON") from exc
            if not isinstance(parsed, dict):
                raise CDecodeError("JSON request root must be an object", code="INVALID_JSON")
            return parsed

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/healthz":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "service": "cdecode",
                        "version": "0.1.0",
                        "vocab_size": srv_state.tokenizer.vocab_size,
                        "calibrator_fitted": srv_state.calibrator.is_fitted,
                    },
                )
                return

            if not self._authorized():
                self._send_json(401, {"error": "UNAUTHORIZED", "message": "Missing or invalid Bearer token"})
                return

            if path == "/v1/schemas":
                self._send_json(200, {"schemas": srv_state.registry.list_schemas()})
                return

            if path == "/v1/metrics":
                self._send_json(200, srv_state.engine.metrics_snapshot().to_dict())
                return

            self._send_json(404, {"error": "NOT_FOUND", "message": f"Unknown endpoint '{path}'"})

        def do_POST(self) -> None:
            if not self._authorized():
                self._send_json(401, {"error": "UNAUTHORIZED", "message": "Missing or invalid Bearer token"})
                return

            path = self.path.split("?", 1)[0]
            try:
                payload = self._read_json()

                if path == "/v1/schemas/register":
                    name = str(payload["name"])
                    version = str(payload["version"])
                    schema = payload["schema"]
                    enforce = bool(payload.get("enforce_backward_compat", False))
                    allow_ws = bool(payload.get("allow_whitespace", False))
                    rec = srv_state.registry.register(
                        name,
                        version,
                        schema,
                        allow_whitespace=allow_ws,
                        enforce_backward_compat=enforce,
                        metadata=payload.get("metadata"),
                    )
                    self._send_json(
                        200,
                        {
                            "name": rec.name,
                            "version": rec.version,
                            "digest": rec.digest,
                            "rules": len(rec.compiled.grammar.productions),
                            "terminals": len(rec.compiled.grammar.terminals),
                        },
                    )
                    return

                if path == "/v1/schemas/compatibility":
                    rep = check_output_schema_compatibility(payload["old_schema"], payload["new_schema"])
                    self._send_json(200, rep.to_dict())
                    return

                if path == "/v1/regex/inspect":
                    pattern = str(payload["pattern"])
                    extended = bool(payload.get("extended", True))
                    dfa = compile_regex(pattern, extended=extended)
                    witness = dfa.shortest_witness()
                    forced = dfa.forced_bytes(dfa.initial_state())
                    self._send_json(
                        200,
                        {
                            "pattern": pattern,
                            "num_states": dfa.num_states,
                            "num_accept_states": len(dfa.accept_states),
                            "is_empty": dfa.is_empty(),
                            "forced_prefix": forced.decode("utf-8", errors="replace"),
                            "shortest_witness": witness.decode("utf-8", errors="replace") if witness is not None else None,
                        },
                    )
                    return

                if path == "/v1/calibrate":
                    alpha = float(payload.get("target_alpha", 0.10))
                    mode = str(payload.get("mode", "crc"))
                    raw_samples = payload.get("samples", [])
                    samples = [
                        CalibrationSample(
                            nonconformity_score=float(s["nonconformity_score"]),
                            is_correct=bool(s["is_correct"]),
                            field_path=str(s.get("field_path", "$")),
                            mean_acceptance_mass=float(s.get("mean_acceptance_mass", 1.0)),
                        )
                        for s in raw_samples
                    ]
                    srv_state.calibrator.target_alpha = alpha
                    srv_state.calibrator.mode = mode
                    srv_state.calibrator.fit(samples)
                    self._send_json(200, srv_state.calibrator.to_dict())
                    return

                if path == "/v1/decode":
                    mode_str = str(payload.get("mode", "standard"))
                    decode_mode = DecodeMode(mode_str)
                    samp_raw = payload.get("sampling", {})
                    sampling = SamplingParams(
                        temperature=float(samp_raw.get("temperature", 1.0)),
                        top_k=int(samp_raw.get("top_k", 0)),
                        top_p=float(samp_raw.get("top_p", 1.0)),
                        min_p=float(samp_raw.get("min_p", 0.0)),
                        seed=int(samp_raw["seed"]) if "seed" in samp_raw and samp_raw["seed"] is not None else 42,
                        greedy=bool(samp_raw.get("greedy", False)),
                    )
                    cfg = DecodeConfig(
                        max_new_tokens=int(payload.get("max_new_tokens", 128)),
                        mode=decode_mode,
                        sampling=sampling,
                        enable_jump_forward=bool(payload.get("enable_jump_forward", True)),
                        enable_token_healing=bool(payload.get("enable_token_healing", True)),
                        speculative_draft_k=int(payload.get("speculative_draft_k", 4)),
                        smc_num_particles=int(payload.get("smc_num_particles", 8)),
                    )

                    schema_ref_raw = payload.get("schema_ref")
                    schema_ref = (
                        (str(schema_ref_raw["name"]), schema_ref_raw.get("version"))
                        if isinstance(schema_ref_raw, dict) and "name" in schema_ref_raw
                        else None
                    )

                    req = BatchDecodeRequest(
                        request_id=str(payload.get("request_id", "req_http")),
                        prompt=str(payload.get("prompt", "")),
                        schema=payload.get("schema"),
                        schema_ref=schema_ref,
                        ebnf_grammar=payload.get("ebnf_grammar"),
                        invariants=tuple(str(x) for x in payload.get("invariants", [])),
                        config=cfg,
                        idempotency_key=payload.get("idempotency_key"),
                    )
                    res = srv_state.engine.run_one(req)
                    self._send_json(200, res.to_dict())
                    return

                self._send_json(404, {"error": "NOT_FOUND", "message": f"Unknown endpoint '{path}'"})
            except KeyError as exc:
                self._send_json(400, {"error": "MISSING_FIELD", "message": f"Missing required field {exc}"})
            except ValueError as exc:
                self._send_json(400, {"error": "VALIDATION_ERROR", "message": str(exc)})
            except CDecodeError as exc:
                status = 409 if exc.code in ("SCHEMA_COMPATIBILITY_ERROR", "IMMUTABLE_PIN_VIOLATION") else 422
                self._send_json(status, exc.to_dict())

    server = ThreadingHTTPServer((host, port), Handler)
    server.cdecode_state = srv_state  # type: ignore[attr-defined]
    return server
