# Contributing to `cdecode`

Contributions that improve formal automata performance, JSON Schema Draft 2020-12 coverage, decoding algorithms, calibration rigor, or adapter integrations are welcome.

## Development Setup

`cdecode` requires **Python 3.11+** and runs out of the box using only the Python standard library, automatically enabling vectorized tensor and mask kernels when `numpy` is installed:

```bash
git clone https://github.com/theCInc/cdecode.git
cd cdecode
python3 -m unittest discover -s tests -v
python3 -m cdecode bench
```

## Engineering Standards

1. **Mathematical Oracles over Smoke Mocks**:
   - Vocabulary mask optimizations must be verified bit-for-bit against `MaskCompiler.brute_force_reference_mask`.
   - Differentiable model layers must pass central finite-difference gradient verification (`< 1e-5`).
   - Sampling transformations (Speculative Decoding, Twisted SMC) must be verified for distributional fidelity (`TVD` / `KL`) against exact analytical or reference baselines.
   - Conformal calibrators must preserve finite-sample risk bounds on held-out exchangeable splits.
2. **Zero `eval()` / `exec()`**: All DSLs and compilers must use explicit ASTs with bounded recursion and resource limits.
3. **Dual Backend Parity**: Core masking, sampling, automata, schema compilation, and calibration modules must pass tests both with `numpy` installed and under pure-Python fallback (`HAS_NUMPY = False`).
4. **Licensing**: By submitting a contribution, you agree that your contribution is licensed under [`MITNC-1.0`](LICENSE) (`MIT + NO CLAUDE`).
