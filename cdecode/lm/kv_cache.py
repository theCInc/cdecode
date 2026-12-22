"""Forkable and slice-truncatable Key-Value Attention Cache for speculative and SMC decoding."""

from __future__ import annotations

from typing import Any

from cdecode.core.bitset import HAS_NUMPY

if HAS_NUMPY:
    import numpy as _np
else:  # pragma: no cover
    _np = None  # type: ignore[assignment]


class KVCache:
    """Multi-layer key/value tensor cache supporting O(1) prefix rollback and particle forking.

    Shape per layer when NumPy is active: `(seq_len, n_kv_heads, head_dim)` float64 arrays.
    When pure-Python fallback is active: list of length `seq_len` of `[n_kv_heads][head_dim]`.
    """

    __slots__ = ("n_layers", "n_kv_heads", "head_dim", "_keys", "_values", "_seq_len")

    def __init__(self, n_layers: int, n_kv_heads: int, head_dim: int) -> None:
        self.n_layers = n_layers
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self._seq_len = 0
        if HAS_NUMPY:
            self._keys: list[Any] = [
                _np.zeros((0, n_kv_heads, head_dim), dtype=_np.float64) for _ in range(n_layers)
            ]
            self._values: list[Any] = [
                _np.zeros((0, n_kv_heads, head_dim), dtype=_np.float64) for _ in range(n_layers)
            ]
        else:  # pragma: no cover
            self._keys = [[] for _ in range(n_layers)]
            self._values = [[] for _ in range(n_layers)]

    @property
    def seq_len(self) -> int:
        return self._seq_len

    def layer_kv(self, layer_idx: int) -> tuple[Any, Any]:
        return self._keys[layer_idx], self._values[layer_idx]

    def append_layer(self, layer_idx: int, k_new: Any, v_new: Any) -> tuple[Any, Any]:
        """Append `k_new, v_new` of shape `(T_add, n_kv_heads, head_dim)` to `layer_idx`."""
        if HAS_NUMPY:
            if self._keys[layer_idx].shape[0] == 0:
                self._keys[layer_idx] = k_new.copy()
                self._values[layer_idx] = v_new.copy()
            else:
                self._keys[layer_idx] = _np.concatenate([self._keys[layer_idx], k_new], axis=0)
                self._values[layer_idx] = _np.concatenate([self._values[layer_idx], v_new], axis=0)
        else:  # pragma: no cover
            self._keys[layer_idx].extend(k_new)
            self._values[layer_idx].extend(v_new)

        if layer_idx == self.n_layers - 1:
            self._seq_len = len(self._keys[layer_idx])
        return self._keys[layer_idx], self._values[layer_idx]

    def truncate(self, new_seq_len: int) -> None:
        """Roll back cached KV entries to `new_seq_len` (used on speculative reject & AST backtrack)."""
        target = max(0, min(self._seq_len, int(new_seq_len)))
        for idx in range(self.n_layers):
            self._keys[idx] = self._keys[idx][:target]
            self._values[idx] = self._values[idx][:target]
        self._seq_len = target

    def fork(self) -> KVCache:
        """Create an isolated deep clone for Twisted SMC particle branching."""
        cloned = KVCache(self.n_layers, self.n_kv_heads, self.head_dim)
        cloned._seq_len = self._seq_len
        if HAS_NUMPY:
            cloned._keys = [k.copy() for k in self._keys]
            cloned._values = [v.copy() for v in self._values]
        else:  # pragma: no cover
            import copy

            cloned._keys = copy.deepcopy(self._keys)
            cloned._values = copy.deepcopy(self._values)
        return cloned

    def memory_bytes(self) -> int:
        if HAS_NUMPY:
            return int(sum(k.nbytes + v.nbytes for k, v in zip(self._keys, self._values)))
        return self._seq_len * self.n_layers * self.n_kv_heads * self.head_dim * 16
