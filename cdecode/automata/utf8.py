"""Exact UTF-8 multi-byte interval compiler and bounded integer digit-automaton generator.

Implements Russ Cox's UTF-8 range decomposition algorithm so arbitrary Unicode scalar
intervals [cp_lo, cp_hi] compile into minimal disjoint byte-range sequences over [0x00, 0xFF],
plus exact decimal interval decomposition for bounded JSON Schema integers [min_val, max_val].
"""

from __future__ import annotations

ByteRangePair = tuple[int, int]
ByteSequenceRange = tuple[ByteRangePair, ...]

MAX_UNICODE_CP = 0x10FFFF
SURROGATE_LO = 0xD800
SURROGATE_HI = 0xDFFF


def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Sort and coalesce overlapping or adjacent closed integer intervals [lo, hi]."""
    if not intervals:
        return []
    valid = [(lo, hi) for lo, hi in intervals if lo <= hi]
    if not valid:
        return []
    valid.sort()
    merged: list[tuple[int, int]] = [valid[0]]
    for lo, hi in valid[1:]:
        prev_lo, prev_hi = merged[-1]
        if lo <= prev_hi + 1:
            merged[-1] = (prev_lo, max(prev_hi, hi))
        else:
            merged.append((lo, hi))
    return merged


def complement_codepoint_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Return closed Unicode scalar intervals in [0, 0x10FFFF] \\ surrogates not in `intervals`."""
    merged = merge_intervals(intervals)
    # Include surrogate block as excluded so UTF-8 output never matches invalid UTF-16 surrogates
    excluded = merge_intervals(merged + [(SURROGATE_LO, SURROGATE_HI)])
    out: list[tuple[int, int]] = []
    cursor = 0
    for lo, hi in excluded:
        if cursor < lo:
            out.append((cursor, lo - 1))
        cursor = max(cursor, hi + 1)
    if cursor <= MAX_UNICODE_CP:
        out.append((cursor, MAX_UNICODE_CP))
    return out


def _encode_cp_utf8_bytes(cp: int) -> list[int]:
    if cp <= 0x7F:
        return [cp]
    if cp <= 0x7FF:
        return [
            0xC0 | (cp >> 6),
            0x80 | (cp & 0x3F),
        ]
    if cp <= 0xFFFF:
        return [
            0xE0 | (cp >> 12),
            0x80 | ((cp >> 6) & 0x3F),
            0x80 | (cp & 0x3F),
        ]
    return [
        0xF0 | (cp >> 18),
        0x80 | ((cp >> 12) & 0x3F),
        0x80 | ((cp >> 6) & 0x3F),
        0x80 | (cp & 0x3F),
    ]


def _utf8_length_boundaries(lo: int, hi: int) -> list[tuple[int, int]]:
    """Split [lo, hi] across UTF-8 byte-length boundaries and exclude UTF-16 surrogates."""
    cuts = [
        (0x0000, 0x007F),
        (0x0080, 0x07FF),
        (0x0800, 0xD7FF),
        (0xE000, 0xFFFF),
        (0x10000, 0x10FFFF),
    ]
    parts: list[tuple[int, int]] = []
    for c_lo, c_hi in cuts:
        a = max(lo, c_lo)
        b = min(hi, c_hi)
        if a <= b:
            parts.append((a, b))
    return parts


def _decompose_same_length_cp_range(lo: int, hi: int, out: list[ByteSequenceRange]) -> None:
    """Recursively split a same-byte-length scalar range [lo, hi] into exact UTF-8 byte products."""
    if lo > hi:
        return
    b_lo = _encode_cp_utf8_bytes(lo)
    b_hi = _encode_cp_utf8_bytes(hi)
    n = len(b_lo)
    if n == 1:
        out.append(((b_lo[0], b_hi[0]),))
        return

    # Check if [lo, hi] aligns cleanly on all trailing 6-bit continuation blocks
    # Specifically, find first byte position `diff` where b_lo[diff] != b_hi[diff].
    diff = 0
    while diff < n and b_lo[diff] == b_hi[diff]:
        diff += 1
    if diff == n:
        out.append(tuple((b, b) for b in b_lo))
        return

    # If all continuation bytes after `diff` span full [0x80, 0xBF], emit single cartesian product!
    full_tail = all(b_lo[k] == 0x80 and b_hi[k] == 0xBF for k in range(diff + 1, n))
    if full_tail:
        seq: list[ByteRangePair] = [(b_lo[k], b_lo[k]) for k in range(diff)]
        seq.append((b_lo[diff], b_hi[diff]))
        for _ in range(diff + 1, n):
            seq.append((0x80, 0xBF))
        out.append(tuple(seq))
        return

    # Otherwise split around aligned 6-bit block boundaries
    trailing_bits = 6 * (n - 1 - diff)
    block_mask = (1 << trailing_bits) - 1

    if (lo & block_mask) != 0:
        mid = (lo | block_mask)
        _decompose_same_length_cp_range(lo, min(mid, hi), out)
        if mid + 1 <= hi:
            _decompose_same_length_cp_range(mid + 1, hi, out)
        return

    if (hi & block_mask) != block_mask:
        mid = (hi & ~block_mask) - 1
        if lo <= mid:
            _decompose_same_length_cp_range(lo, mid, out)
        _decompose_same_length_cp_range(max(lo, mid + 1), hi, out)
        return

    # Both lo and hi are block-aligned, so full_tail was actually true; fallback guard:
    seq = [(b_lo[k], b_lo[k]) for k in range(diff)]
    seq.append((b_lo[diff], b_hi[diff]))
    for _ in range(diff + 1, n):
        seq.append((0x80, 0xBF))
    out.append(tuple(seq))


def unicode_ranges_to_utf8_sequences(intervals: list[tuple[int, int]]) -> list[ByteSequenceRange]:
    """Convert closed Unicode codepoint intervals into minimal exact UTF-8 byte-range sequences."""
    merged = merge_intervals(
        [(max(0, lo), min(MAX_UNICODE_CP, hi)) for lo, hi in intervals if lo <= hi]
    )
    sequences: list[ByteSequenceRange] = []
    for lo, hi in merged:
        for s_lo, s_hi in _utf8_length_boundaries(lo, hi):
            _decompose_same_length_cp_range(s_lo, s_hi, sequences)
    return sequences


def _positive_same_width_decimal_ranges(lo_str: str, hi_str: str, out: list[ByteSequenceRange]) -> None:
    """Decompose same-digit-length non-negative integer range [lo_str, hi_str] into ASCII byte ranges."""
    assert len(lo_str) == len(hi_str)
    n = len(lo_str)
    if n == 1:
        out.append(((ord(lo_str[0]), ord(hi_str[0])),))
        return

    diff = 0
    while diff < n and lo_str[diff] == hi_str[diff]:
        diff += 1
    if diff == n:
        out.append(tuple((ord(ch), ord(ch)) for ch in lo_str))
        return

    full_tail = all(lo_str[k] == "0" and hi_str[k] == "9" for k in range(diff + 1, n))
    if full_tail:
        seq: list[ByteRangePair] = [(ord(lo_str[k]), ord(lo_str[k])) for k in range(diff)]
        seq.append((ord(lo_str[diff]), ord(hi_str[diff])))
        for _ in range(diff + 1, n):
            seq.append((ord("0"), ord("9")))
        out.append(tuple(seq))
        return

    prefix_equal = lo_str[:diff]
    d_lo = int(lo_str[diff])
    d_hi = int(hi_str[diff])

    # Lower partial block: prefix + d_lo + [lo_tail .. 99..9]
    lo_upper = f"{prefix_equal}{d_lo}{'9' * (n - 1 - diff)}"
    _positive_same_width_decimal_ranges(lo_str, lo_upper, out)

    # Middle full blocks: prefix + [d_lo+1 .. d_hi-1] + [0..9]*
    if d_lo + 1 <= d_hi - 1:
        seq = [(ord(ch), ord(ch)) for ch in prefix_equal]
        seq.append((ord(str(d_lo + 1)), ord(str(d_hi - 1))))
        for _ in range(diff + 1, n):
            seq.append((ord("0"), ord("9")))
        out.append(tuple(seq))

    # Upper partial block: prefix + d_hi + [00..0 .. hi_tail]
    hi_lower = f"{prefix_equal}{d_hi}{'0' * (n - 1 - diff)}"
    _positive_same_width_decimal_ranges(hi_lower, hi_str, out)


def _nonneg_integer_range_sequences(lo: int, hi: int) -> list[ByteSequenceRange]:
    """Compile non-negative integer range [lo, hi] (0 <= lo <= hi) without leading zeros."""
    if lo > hi or hi < 0:
        return []
    lo = max(0, lo)
    out: list[ByteSequenceRange] = []
    if lo == 0:
        out.append(((ord("0"), ord("0")),))
        if hi == 0:
            return out
        lo = 1

    min_len = len(str(lo))
    max_len = len(str(hi))
    for width in range(min_len, max_len + 1):
        w_lo = lo if width == min_len else 10 ** (width - 1)
        w_hi = hi if width == max_len else (10**width) - 1
        _positive_same_width_decimal_ranges(str(w_lo), str(w_hi), out)
    return out


def compile_integer_range_sequences(min_val: int, max_val: int) -> list[ByteSequenceRange]:
    """Compile arbitrary signed integer range [min_val, max_val] to canonical JSON integer byte sequences.

    Follows RFC 8259 JSON integer syntax: no leading zeros, no `-0`, optional leading `-` for < 0.
    """
    if min_val > max_val:
        return []

    out: list[ByteSequenceRange] = []
    if min_val < 0:
        neg_hi_mag = -min_val
        neg_lo_mag = -min(max_val, -1)
        for pos_seq in _nonneg_integer_range_sequences(neg_lo_mag, neg_hi_mag):
            out.append(((ord("-"), ord("-")),) + pos_seq)

    if max_val >= 0:
        pos_lo = max(0, min_val)
        out.extend(_nonneg_integer_range_sequences(pos_lo, max_val))
    return out
