"""Unit and property tests for cdecode.core (VocabBitset, math_ops, PRNG, dual backends)."""

from __future__ import annotations

import math
import unittest

from cdecode.core import (
    HAS_NUMPY,
    DeterministicRNG,
    NumericInterval,
    SamplingParams,
    UnsatisfiableConstraintError,
    VocabBitset,
    VocabularyMismatchError,
    compute_masked_distribution,
    filter_and_renormalize_probs,
    jensen_shannon_divergence,
    kl_divergence,
    log_softmax_list,
    logsumexp,
    sample_categorical,
    shannon_entropy,
    softmax_list,
    total_variation_distance,
)


class TestVocabBitsetAndIntervals(unittest.TestCase):
    def test_bitset_operations_and_ranges(self) -> None:
        bs = VocabBitset.empty(300)
        self.assertTrue(bs.is_empty())
        self.assertEqual(len(bs), 0)
        self.assertIsNone(bs.first_set_id())

        bs.set_bit(7)
        self.assertTrue(bs.is_singleton())
        self.assertIn(7, bs)
        self.assertEqual(bs.first_set_id(), 7)

        bs.set_range(100, 150)
        self.assertFalse(bs.is_singleton())
        self.assertEqual(bs.count(), 51)
        self.assertEqual(bs.to_list(), [7] + list(range(100, 150)))

        bs.clear_bit(125)
        self.assertNotIn(125, bs)
        self.assertEqual(bs.count(), 50)

        other = VocabBitset.from_token_ids(300, [7, 110, 299])
        self.assertEqual((bs & other).to_list(), [7, 110])
        self.assertIn(299, bs | other)
        self.assertNotIn(7, bs - other)
        self.assertEqual((~VocabBitset.full(64)).count(), 0)

        if HAS_NUMPY:
            np_mask = bs.to_numpy_mask()
            self.assertEqual(int(np_mask.sum()), 50)
            self.assertTrue(bool(np_mask[7]))
            self.assertFalse(bool(np_mask[125]))

    def test_bitset_permutation_remap_and_bounds_errors(self) -> None:
        perm = [3, 0, 4, 1, 2]
        euler = VocabBitset.from_token_ids(5, [0, 2])
        remapped = euler.remap(perm)
        self.assertEqual(remapped.to_list(), [3, 4])

        with self.assertRaises(VocabularyMismatchError):
            VocabBitset(0)
        with self.assertRaises(VocabularyMismatchError):
            euler.set_bit(9)
        with self.assertRaises(VocabularyMismatchError):
            _ = euler & VocabBitset.full(6)

    def test_numeric_interval_algebra(self) -> None:
        a = NumericInterval(10.0, 25.0)
        b = NumericInterval(20.0, 30.0)
        inter = a.intersect(b)
        self.assertFalse(inter.is_empty())
        self.assertTrue(inter.contains(22.5))
        self.assertTrue(NumericInterval(5.0, 5.0).is_singleton())

        int_empty = NumericInterval(2.2, 2.8, integer_only=True)
        self.assertTrue(int_empty.is_empty())
        int_ok = NumericInterval(2.2, 3.1, integer_only=True)
        self.assertFalse(int_ok.is_empty())
        self.assertTrue(int_ok.contains(3.0))
        self.assertFalse(int_ok.contains(2.5))


class TestMathOpsAndDualBackendParity(unittest.TestCase):
    def test_numpy_and_pure_python_masked_distribution_parity(self) -> None:
        vocab_size = 192
        logits = [math.sin(i * 0.37) * 3.2 + math.cos(i * 0.11) for i in range(vocab_size)]
        mask = VocabBitset.empty(vocab_size)
        mask.set_range(12, 48)
        mask.set_bit(105)
        mask.set_bit(191)

        for temp in (1.0, 0.65, 1.8, 0.0):
            py_stats = compute_masked_distribution(logits, mask, temperature=temp, use_numpy=False)
            if HAS_NUMPY:
                np_stats = compute_masked_distribution(logits, mask, temperature=temp, use_numpy=True)
                self.assertAlmostEqual(py_stats.acceptance_mass, np_stats.acceptance_mass, places=12)
                self.assertAlmostEqual(py_stats.log_acceptance_mass, np_stats.log_acceptance_mass, places=12)
                self.assertAlmostEqual(py_stats.masked_entropy, np_stats.masked_entropy, places=12)
                self.assertAlmostEqual(py_stats.top1_top2_margin, np_stats.top1_top2_margin, places=12)
                for i in range(vocab_size):
                    self.assertAlmostEqual(py_stats.masked_probs[i], np_stats.masked_probs[i], places=12)

            self.assertAlmostEqual(sum(py_stats.masked_probs), 1.0, places=12)
            for idx in range(vocab_size):
                if idx not in mask:
                    self.assertEqual(py_stats.masked_probs[idx], 0.0)

    def test_empty_mask_raises_unsatisfiable(self) -> None:
        with self.assertRaises(UnsatisfiableConstraintError):
            compute_masked_distribution([0.0, 1.0, 2.0], VocabBitset.empty(3))

    def test_sampling_filters_and_divergences(self) -> None:
        probs = [0.05, 0.50, 0.25, 0.12, 0.08]
        p_topk = filter_and_renormalize_probs(probs, SamplingParams(top_k=2))
        self.assertAlmostEqual(p_topk[1] + p_topk[2], 1.0, places=12)
        self.assertEqual(p_topk[0], 0.0)

        p_topp = filter_and_renormalize_probs(probs, SamplingParams(top_p=0.70))
        self.assertGreater(p_topp[1], 0.0)
        self.assertGreater(p_topp[2], 0.0)
        self.assertEqual(p_topp[3], 0.0)

        p_minp = filter_and_renormalize_probs(probs, SamplingParams(min_p=0.40))
        self.assertGreater(p_minp[1], 0.0)
        self.assertGreater(p_minp[2], 0.0)
        self.assertEqual(p_minp[3], 0.0)

        self.assertAlmostEqual(total_variation_distance(probs, probs), 0.0, places=12)
        self.assertAlmostEqual(kl_divergence(probs, probs), 0.0, places=12)
        self.assertAlmostEqual(jensen_shannon_divergence(probs, p_topk), jensen_shannon_divergence(p_topk, probs), places=12)

        lse = logsumexp([-2.0, 0.0, 2.0])
        sm = softmax_list([-2.0, 0.0, 2.0])
        lsm = log_softmax_list([-2.0, 0.0, 2.0])
        self.assertAlmostEqual(sum(sm), 1.0, places=12)
        self.assertAlmostEqual(math.exp(lsm[2]), sm[2], places=12)
        self.assertGreater(lse, 2.0)
        self.assertGreater(shannon_entropy(sm), 0.0)

    def test_deterministic_rng_reproducibility_and_fork(self) -> None:
        r1 = DeterministicRNG(12345)
        r2 = DeterministicRNG(12345)
        draws1 = [r1.uniform() for _ in range(25)]
        draws2 = [r2.uniform() for _ in range(25)]
        self.assertEqual(draws1, draws2)
        self.assertTrue(all(0.0 < u < 1.0 for u in draws1))

        f1 = r1.fork(0)
        f2 = r1.fork(1)
        self.assertNotEqual(f1.next_u64(), f2.next_u64())

        counts = [0, 0, 0]
        dist = [0.2, 0.3, 0.5]
        for _ in range(600):
            counts[sample_categorical(dist, r1)] += 1
        self.assertGreater(counts[2], counts[0])


if __name__ == "__main__":
    unittest.main()
