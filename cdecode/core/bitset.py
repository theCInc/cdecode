"""Arbitrary-width vocabulary bitsets with O(1) range setting and optional NumPy mask views."""

from __future__ import annotations

from typing import Any, Iterable, Iterator

from cdecode.core.errors import VocabularyMismatchError

try:
    import numpy as _np

    HAS_NUMPY = True
except Exception:  # pragma: no cover
    _np = None  # type: ignore[assignment]
    HAS_NUMPY = False


class VocabBitset:
    """Compact bit-packed set over vocabulary IDs [0, vocab_size).

    Uses Python's arbitrary-precision C-backed integers for O(1) contiguous bit-slice
    operations (`set_range(lo, hi)`) and fast hardware popcount (`int.bit_count()`),
    with cached conversion to NumPy boolean masks when NumPy acceleration is active.
    """

    __slots__ = ("vocab_size", "_bits", "_np_cache")

    def __init__(self, vocab_size: int, bits: int = 0) -> None:
        if vocab_size <= 0:
            raise VocabularyMismatchError(f"vocab_size must be positive, got {vocab_size}")
        self.vocab_size: int = vocab_size
        full_mask = (1 << vocab_size) - 1
        self._bits: int = bits & full_mask
        self._np_cache: Any = None

    @classmethod
    def empty(cls, vocab_size: int) -> VocabBitset:
        return cls(vocab_size, 0)

    @classmethod
    def full(cls, vocab_size: int) -> VocabBitset:
        return cls(vocab_size, (1 << vocab_size) - 1)

    @classmethod
    def from_token_ids(cls, vocab_size: int, token_ids: Iterable[int]) -> VocabBitset:
        bits = 0
        for tid in token_ids:
            if 0 <= tid < vocab_size:
                bits |= 1 << tid
            else:
                raise VocabularyMismatchError(
                    f"Token ID {tid} out of bounds for vocab_size={vocab_size}",
                    expected_size=vocab_size,
                    actual_size=tid,
                )
        return cls(vocab_size, bits)

    @property
    def raw_bits(self) -> int:
        return self._bits

    def copy(self) -> VocabBitset:
        return VocabBitset(self.vocab_size, self._bits)

    def count(self) -> int:
        return self._bits.bit_count()

    def is_empty(self) -> bool:
        return self._bits == 0

    def is_singleton(self) -> bool:
        b = self._bits
        return b != 0 and (b & (b - 1)) == 0

    def first_set_id(self) -> int | None:
        if self._bits == 0:
            return None
        lsb = self._bits & -self._bits
        return lsb.bit_length() - 1

    def contains(self, token_id: int) -> bool:
        if not (0 <= token_id < self.vocab_size):
            return False
        return bool((self._bits >> token_id) & 1)

    def __contains__(self, token_id: int) -> bool:
        return self.contains(token_id)

    def __len__(self) -> int:
        return self._bits.bit_count()

    def set_bit(self, token_id: int) -> None:
        if not (0 <= token_id < self.vocab_size):
            raise VocabularyMismatchError(
                f"Token ID {token_id} out of bounds for vocab_size={self.vocab_size}",
                expected_size=self.vocab_size,
                actual_size=token_id,
            )
        self._bits |= 1 << token_id
        self._np_cache = None

    def clear_bit(self, token_id: int) -> None:
        if 0 <= token_id < self.vocab_size:
            self._bits &= ~(1 << token_id)
            self._np_cache = None

    def set_range(self, start_inclusive: int, end_exclusive: int) -> None:
        """Set every bit in [start_inclusive, end_exclusive) in O(1) big-int shift time.

        Used by Euler-tour ordered vocabulary tries to enable an entire subtree of
        valid continuation tokens without iterating over individual leaf tokens.
        """
        lo = max(0, start_inclusive)
        hi = min(self.vocab_size, end_exclusive)
        span = hi - lo
        if span <= 0:
            return
        self._bits |= ((1 << span) - 1) << lo
        self._np_cache = None

    def remap(self, order_to_vocab_id: list[int] | tuple[int, ...]) -> VocabBitset:
        """Map an Euler-ordered bitset back to native token ID space."""
        if len(order_to_vocab_id) != self.vocab_size:
            raise VocabularyMismatchError(
                "Permutation length does not match vocab_size",
                expected_size=self.vocab_size,
                actual_size=len(order_to_vocab_id),
            )
        out_bits = 0
        rem = self._bits
        while rem:
            lsb = rem & -rem
            idx = lsb.bit_length() - 1
            out_bits |= 1 << order_to_vocab_id[idx]
            rem ^= lsb
        return VocabBitset(self.vocab_size, out_bits)

    def iter_set_ids(self) -> Iterator[int]:
        rem = self._bits
        while rem:
            lsb = rem & -rem
            yield lsb.bit_length() - 1
            rem ^= lsb

    def to_list(self) -> list[int]:
        return list(self.iter_set_ids())

    def to_bool_list(self) -> list[bool]:
        b = self._bits
        return [bool((b >> i) & 1) for i in range(self.vocab_size)]

    def to_numpy_mask(self) -> Any:
        """Return a cached 1D numpy.ndarray(dtype=bool) of shape (vocab_size,)."""
        if not HAS_NUMPY:
            raise RuntimeError("NumPy is not installed in this Python environment")
        if self._np_cache is not None:
            return self._np_cache
        n_bytes = (self.vocab_size + 7) // 8
        packed = self._bits.to_bytes(n_bytes, byteorder="little", signed=False)
        byte_arr = _np.frombuffer(packed, dtype=_np.uint8)
        unpacked = _np.unpackbits(byte_arr, bitorder="little")[: self.vocab_size].astype(_np.bool_, copy=True)
        unpacked.setflags(write=False)
        self._np_cache = unpacked
        return unpacked

    def _check_compat(self, other: VocabBitset) -> None:
        if self.vocab_size != other.vocab_size:
            raise VocabularyMismatchError(
                "Cannot combine VocabBitsets of different vocab_size",
                expected_size=self.vocab_size,
                actual_size=other.vocab_size,
            )

    def __and__(self, other: VocabBitset) -> VocabBitset:
        self._check_compat(other)
        return VocabBitset(self.vocab_size, self._bits & other._bits)

    def __or__(self, other: VocabBitset) -> VocabBitset:
        self._check_compat(other)
        return VocabBitset(self.vocab_size, self._bits | other._bits)

    def __xor__(self, other: VocabBitset) -> VocabBitset:
        self._check_compat(other)
        return VocabBitset(self.vocab_size, self._bits ^ other._bits)

    def __sub__(self, other: VocabBitset) -> VocabBitset:
        self._check_compat(other)
        return VocabBitset(self.vocab_size, self._bits & ~other._bits)

    def __invert__(self) -> VocabBitset:
        full_mask = (1 << self.vocab_size) - 1
        return VocabBitset(self.vocab_size, (~self._bits) & full_mask)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, VocabBitset):
            return False
        return self.vocab_size == other.vocab_size and self._bits == other._bits

    def __hash__(self) -> int:
        return hash((self.vocab_size, self._bits))

    def __repr__(self) -> str:
        return f"VocabBitset(vocab_size={self.vocab_size}, active={self.count()})"
