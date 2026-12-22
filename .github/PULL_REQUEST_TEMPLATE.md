## Summary

Describe the algorithmic, compiler, or runtime change and why it is needed.

## Verification Checklist

- [ ] `python3 -m unittest discover -s tests -v` passes with zero errors
- [ ] `python3 -m cdecode bench` passes all 5 R&D invariants
- [ ] Mask compiler changes verified bit-for-bit against `brute_force_reference_mask`
- [ ] No `eval()`, `exec()`, or unbounded regex/CFG state expansions introduced
