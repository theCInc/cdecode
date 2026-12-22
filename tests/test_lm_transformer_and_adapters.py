"""Unit tests for MicroTransformerLM (KV-cache parity, finite-difference gradients), N-gram LM, and adapters."""

from __future__ import annotations

import unittest
from typing import Any

from cdecode.core import HAS_NUMPY
from cdecode.lm import (
    ContextualNGramLM,
    HuggingFaceLogitsProcessorBridge,
    MicroTransformerLM,
    OpenAICompatibleHTTPAdapter,
    PromptLookupDrafter,
    TransformerConfig,
    default_structured_tokenizer,
)
from cdecode.schema import compile_json_schema
from cdecode.vocab import MaskCompiler


class TestTransformerGradientsKVCacheAndAdapters(unittest.TestCase):
    @unittest.skipUnless(HAS_NUMPY, "NumPy required for MicroTransformerLM tensor tests")
    def test_kv_cache_incremental_and_block_verify_equivalence(self) -> None:
        import numpy as np

        cfg = TransformerConfig(
            vocab_size=40,
            d_model=16,
            n_heads=4,
            n_kv_heads=2,
            n_layers=2,
            d_ff=32,
            max_seq_len=64,
            seed=23,
        )
        lm = MicroTransformerLM(cfg)
        self.assertGreater(lm.num_parameters(), 1000)

        seq = [4, 15, 9, 22, 31, 7, 18, 2, 11]
        full_logits = lm.forward_sequence(seq)

        cache = lm.new_cache()
        p_out = lm.prefill(seq[:4], cache)
        self.assertEqual(cache.seq_len, 4)
        self.assertLess(float(np.max(np.abs(p_out - full_logits[3]))), 1e-11)

        forked = cache.fork()
        s_out = lm.step(seq[4], cache)
        self.assertEqual(cache.seq_len, 5)
        self.assertEqual(forked.seq_len, 4)
        self.assertLess(float(np.max(np.abs(s_out - full_logits[4]))), 1e-11)

        b_outs = lm.verify_block(seq[5:], cache)
        self.assertEqual(len(b_outs), 4)
        for i, row in enumerate(b_outs):
            self.assertLess(float(np.max(np.abs(row - full_logits[5 + i]))), 1e-11)

        # Truncate back to 4 and re-verify
        cache.truncate(4)
        self.assertEqual(cache.seq_len, 4)
        self.assertGreater(cache.memory_bytes(), 0)
        s_out_again = lm.step(seq[4], cache)
        self.assertLess(float(np.max(np.abs(s_out_again - full_logits[4]))), 1e-11)

    @unittest.skipUnless(HAS_NUMPY, "NumPy required for MicroTransformerLM gradient check")
    def test_analytical_gradients_match_central_finite_differences(self) -> None:
        with self.assertRaises(ValueError):
            TransformerConfig(vocab_size=24, d_model=12, n_heads=4, n_kv_heads=2)

        cfg = TransformerConfig(
            vocab_size=24,
            d_model=16,
            n_heads=4,
            n_kv_heads=2,
            n_layers=2,
            d_ff=24,
            max_seq_len=32,
            seed=101,
        )
        lm = MicroTransformerLM(cfg)
        seq = [2, 9, 14, 5, 19, 3, 8]
        _, grads = lm.loss_and_grads(seq)

        eps = 1e-6
        for name, param in lm.params.items():
            flat_p = param.reshape(-1)
            flat_g = grads[name].reshape(-1)
            indices = [0, len(flat_p) // 3, (2 * len(flat_p)) // 3, len(flat_p) - 1]
            for idx in indices:
                orig = float(flat_p[idx])
                flat_p[idx] = orig + eps
                loss_pos, _ = lm.loss_and_grads(seq)
                flat_p[idx] = orig - eps
                loss_neg, _ = lm.loss_and_grads(seq)
                flat_p[idx] = orig
                num_grad = (loss_pos - loss_neg) / (2.0 * eps)
                self.assertAlmostEqual(
                    float(flat_g[idx]),
                    num_grad,
                    places=5,
                    msg=f"Gradient mismatch on {name}[{idx}]",
                )

        losses = lm.fit_corpus([seq] * 3, epochs=5, lr=1e-2)
        self.assertLess(losses[-1], losses[0])

    def test_contextual_ngram_pld_hf_bridge_and_http_adapter(self) -> None:
        tok = default_structured_tokenizer(320)
        ng = ContextualNGramLM(tok.vocab_size, order=4)
        sample_ids = tok.encode('{"key":"val"}')
        ng.fit([sample_ids] * 4)
        c = ng.new_cache()
        l0 = ng.prefill(sample_ids[:2], c)
        self.assertEqual(len(l0), tok.vocab_size)
        c_fork = c.fork()
        _ = ng.step(sample_ids[2], c)
        self.assertEqual(c_fork.seq_len, 2)

        pld = PromptLookupDrafter([10, 20, 30, 40, 50])
        bias = pld.propose_logit_bias([99, 10, 20, 30], vocab_size=64)
        self.assertGreater(bias[40], 5.0)

        cs = compile_json_schema({"type": "boolean"})
        mc = MaskCompiler.from_tokenizer(cs.machine, tok)
        bridge = HuggingFaceLogitsProcessorBridge(mc)
        masked_list = bridge([1, 2], [0.5] * tok.vocab_size)
        # Only tokens starting `"true"` or `"false"` can remain finite!
        self.assertEqual(masked_list[ord("t")], 0.5)
        self.assertEqual(masked_list[ord("f")], 0.5)
        self.assertEqual(masked_list[ord("z")], float("-inf"))

        if HAS_NUMPY:
            import numpy as np

            bridge.reset()
            arr_2d = np.zeros((1, tok.vocab_size), dtype=np.float64)
            out_2d = bridge(np.array([[1, 2]]), arr_2d)
            self.assertTrue(np.isfinite(out_2d[0, ord("t")]))
            self.assertFalse(np.isfinite(out_2d[0, ord("z")]))

        captured: dict[str, Any] = {}

        def _fake_transport(url: str, body: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
            captured["url"] = url
            captured["body"] = body
            captured["headers"] = headers
            return {"choices": [{"text": "true"}]}

        http_client = OpenAICompatibleHTTPAdapter(
            "http://127.0.0.1:9999",
            "c-core-v2",
            api_key="secret_k",
            transport=_fake_transport,
        )
        resp = http_client.next_token_with_mask("ans:", [ord("t"), ord("f")])
        self.assertEqual(resp["choices"][0]["text"], "true")
        self.assertEqual(captured["headers"]["Authorization"], "Bearer secret_k")
        self.assertIn(str(ord("t")), captured["body"]["logit_bias"])


if __name__ == "__main__":
    unittest.main()
