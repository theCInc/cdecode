"""End-to-end tests for ConstrainedBatchEngine, live HTTP API server, and subprocess CLI."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from cdecode.benchmarks import run_benchmark_suite
from cdecode.core import DecodeConfig, DecodeMode, SamplingParams
from cdecode.decoding import BatchDecodeRequest, ConstrainedBatchEngine
from cdecode.lm import ContextualNGramLM, default_structured_tokenizer
from cdecode.schema import SchemaRegistry
from cdecode.server import CDecodeServerState, create_http_server

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestBatchEngineServerAndCliE2E(unittest.TestCase):
    def test_batch_engine_parallel_sharing_and_idempotency(self) -> None:
        tok = default_structured_tokenizer(330)
        ng = ContextualNGramLM(tok.vocab_size, order=3)
        ng.fit([tok.encode('{"id":"INV-101","ok":true}')] * 5)

        reg = SchemaRegistry()
        reg.register(
            "inv",
            "1.0.0",
            {
                "type": "object",
                "properties": {
                    "id": {"type": "string", "pattern": "^INV-[0-9]{3}$"},
                    "ok": {"type": "boolean"},
                },
                "required": ["id", "ok"],
                "additionalProperties": False,
            },
        )
        engine = ConstrainedBatchEngine(ng, tok, draft_lm=ng, registry=reg, max_workers=3)

        reqs = [
            BatchDecodeRequest(
                request_id=f"r_{i}",
                schema_ref=("inv", "1.0.0"),
                config=DecodeConfig(sampling=SamplingParams(seed=i + 1)),
                idempotency_key="idem_shared" if i in (0, 3) else None,
            )
            for i in range(6)
        ]
        results = engine.run_batch(reqs, parallel=True)
        self.assertEqual(len(results), 6)
        self.assertTrue(all(r.is_valid_grammar for r in results))
        # Requests 0 and 3 shared `idempotency_key="idem_shared"` -> identical result!
        self.assertEqual(results[0].text, results[3].text)

        snap = engine.metrics_snapshot()
        self.assertEqual(snap.total_requests, 6)
        self.assertEqual(snap.idempotent_hits, 1)
        self.assertEqual(snap.compiled_mask_caches, 1)

    def test_live_http_server_auth_registry_calibration_and_decode_modes(self) -> None:
        tok = default_structured_tokenizer(330)
        ng = ContextualNGramLM(tok.vocab_size, order=3)
        ng.fit([tok.encode('{"code":"ORD-42","qty":5,"total":50}')] * 5)
        state = CDecodeServerState(lm=ng, draft_lm=ng, tokenizer=tok, auth_token="cinc_test_token")
        server = create_http_server("127.0.0.1", 0, state=state)
        port = server.server_address[1]
        base = f"http://127.0.0.1:{port}"

        th = threading.Thread(target=server.serve_forever, daemon=True)
        th.start()
        try:
            def _req(method: str, path: str, body: dict[str, Any] | None = None, token: str | None = "cinc_test_token") -> tuple[int, dict[str, Any]]:
                headers: dict[str, str] = {"Content-Type": "application/json"}
                if token is not None:
                    headers["Authorization"] = f"Bearer {token}"
                data = json.dumps(body).encode("utf-8") if body is not None else None
                r = urllib.request.Request(f"{base}{path}", data=data, headers=headers, method=method)
                try:
                    with urllib.request.urlopen(r, timeout=10) as resp:
                        return resp.status, json.loads(resp.read().decode("utf-8"))
                except urllib.error.HTTPError as err:
                    return err.code, json.loads(err.read().decode("utf-8"))

            # 1. Unauthenticated /healthz -> 200, unauthenticated /v1/schemas -> 401
            st_h, body_h = _req("GET", "/healthz", token=None)
            self.assertEqual(st_h, 200)
            self.assertEqual(body_h["status"], "ok")

            st_unauth, _ = _req("GET", "/v1/schemas", token="wrong_token")
            self.assertEqual(st_unauth, 401)

            # 2. Register pinned schema v1 and reject incompatible v2 (409)
            order_v1 = {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "pattern": "^ORD-[0-9]{2}$"},
                    "qty": {"type": "integer", "minimum": 1, "maximum": 10},
                    "total": {"type": "integer", "minimum": 10, "maximum": 1000},
                },
                "required": ["code", "qty", "total"],
                "additionalProperties": False,
            }
            st_reg, body_reg = _req(
                "POST",
                "/v1/schemas/register",
                {"name": "order", "version": "1.0.0", "schema": order_v1},
            )
            self.assertEqual(st_reg, 200)
            self.assertTrue(body_reg["digest"].startswith("sha256:"))

            st_conflict, _ = _req(
                "POST",
                "/v1/schemas/register",
                {
                    "name": "order",
                    "version": "2.0.0",
                    "schema": {"type": "object", "properties": {"code": {"type": "string"}}},
                    "enforce_backward_compat": True,
                },
            )
            self.assertEqual(st_conflict, 409)

            # 3. Regex inspect & calibrate endpoints
            st_rx, body_rx = _req("POST", "/v1/regex/inspect", {"pattern": "[a-z]{3}&~cat", "extended": True})
            self.assertEqual(st_rx, 200)
            self.assertGreater(body_rx["num_states"], 0)

            st_cal, body_cal = _req(
                "POST",
                "/v1/calibrate",
                {
                    "target_alpha": 0.15,
                    "samples": [
                        {"nonconformity_score": 0.1 * i, "is_correct": i < 14}
                        for i in range(1, 18)
                    ],
                },
            )
            self.assertEqual(st_cal, 200)
            self.assertTrue(body_cal["is_fitted"])

            # 4. Decode across standard + invariant, speculative, and smc modes!
            st_d1, body_d1 = _req(
                "POST",
                "/v1/decode",
                {
                    "schema_ref": {"name": "order", "version": "1.0.0"},
                    "invariants": ["$.qty * 10 == $.total"],
                    "mode": "standard",
                    "sampling": {"seed": 7},
                },
            )
            self.assertEqual(st_d1, 200)
            self.assertTrue(body_d1["is_valid_grammar"])
            self.assertTrue(body_d1["is_valid_semantics"])
            self.assertEqual(body_d1["parsed_json"]["qty"] * 10, body_d1["parsed_json"]["total"])
            self.assertIsNotNone(body_d1["conformal_certificate"])

            for mode in (DecodeMode.SPECULATIVE.value, DecodeMode.TWISTED_SMC.value):
                st_m, body_m = _req(
                    "POST",
                    "/v1/decode",
                    {
                        "schema_ref": {"name": "order", "version": "1.0.0"},
                        "mode": mode,
                        "smc_num_particles": 4,
                        "sampling": {"seed": 11},
                    },
                )
                self.assertEqual(st_m, 200)
                self.assertTrue(body_m["is_valid_grammar"])

            st_met, body_met = _req("GET", "/v1/metrics")
            self.assertEqual(st_met, 200)
            self.assertGreaterEqual(body_met["total_requests"], 3)
        finally:
            server.shutdown()
            server.server_close()

    def test_cli_subcommands_and_benchmark_suite(self) -> None:
        def _run_cli(*cli_args: str) -> subprocess.CompletedProcess[str]:
            return subprocess.run(
                [sys.executable, "-m", "cdecode", *cli_args],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )

        r_rx = _run_cli("regex-inspect", "^INV-2026-[0-9]{4}$", "--json")
        self.assertEqual(r_rx.returncode, 0, r_rx.stderr)
        self.assertEqual(json.loads(r_rx.stdout)["forced_prefix"], "INV-2026-")

        inline_schema = '{"type":"object","properties":{"a":{"type":"integer","minimum":5,"maximum":15},"b":{"type":"integer","minimum":5,"maximum":30}},"required":["a","b"],"additionalProperties":false}'
        r_dec = _run_cli(
            "decode",
            "--schema",
            inline_schema,
            "--invariant",
            "$.a * 2 == $.b",
            "--seed",
            "12",
            "--json",
        )
        self.assertEqual(r_dec.returncode, 0, r_dec.stderr)
        dec_out = json.loads(r_dec.stdout)
        self.assertEqual(dec_out["parsed_json"]["a"] * 2, dec_out["parsed_json"]["b"])

        r_demo = _run_cli("demo")
        self.assertEqual(r_demo.returncode, 0, r_demo.stderr)

        bench_rep = run_benchmark_suite()
        self.assertTrue(bench_rep["all_invariants_passed"], json.dumps(bench_rep, indent=2))


if __name__ == "__main__":
    unittest.main()
