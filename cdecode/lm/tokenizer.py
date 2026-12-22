"""Byte-Level BPE Tokenizer with 100% UTF-8/byte coverage and structured-JSON vocabulary."""

from __future__ import annotations

import json
import re
from typing import Iterable, Sequence

_PRETOKENIZE_RE = re.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z_][A-Za-z0-9_]*| ?[0-9]+| ?[^\sA-Za-z0-9_]+|\s+(?!\S)|\s+"""
)


class ByteBPETokenizer:
    """Deterministic byte-level Byte-Pair Encoding tokenizer implementing `TokenizerProtocol`.

    Token layout:
      - `0..255`: raw single bytes `b'\\x00'..b'\\xff'` (guarantees zero `<unk>` tokens)
      - `256`: `<|eos|>` (mapped to `b""`)
      - `257`: `<|bos|>` (mapped to `b""`)
      - `258..vocab_size-1`: learned binary merges `(left_id, right_id)`
    """

    EOS_ID = 256
    BOS_ID = 257
    BASE_VOCAB = 258

    def __init__(self, merges: Sequence[tuple[int, int]] = ()) -> None:
        self._id_to_bytes: dict[int, bytes] = {b: bytes([b]) for b in range(256)}
        self._id_to_bytes[self.EOS_ID] = b""
        self._id_to_bytes[self.BOS_ID] = b""

        self._merges: list[tuple[int, int]] = []
        self._merge_ranks: dict[tuple[int, int], tuple[int, int]] = {}  # pair -> (rank, new_id)

        for rank, (left, right) in enumerate(merges):
            new_id = self.BASE_VOCAB + rank
            if left not in self._id_to_bytes or right not in self._id_to_bytes:
                raise ValueError(f"Merge pair ({left}, {right}) references undefined token ID")
            self._id_to_bytes[new_id] = self._id_to_bytes[left] + self._id_to_bytes[right]
            self._merges.append((left, right))
            self._merge_ranks[(left, right)] = (rank, new_id)

        self._bytes_to_id: dict[bytes, int] = {}
        for tid, raw in self._id_to_bytes.items():
            if raw:
                self._bytes_to_id.setdefault(raw, tid)

    @property
    def vocab_size(self) -> int:
        return self.BASE_VOCAB + len(self._merges)

    @property
    def eos_token_id(self) -> int:
        return self.EOS_ID

    @property
    def bos_token_id(self) -> int:
        return self.BOS_ID

    @property
    def merges(self) -> tuple[tuple[int, int], ...]:
        return tuple(self._merges)

    def token_bytes(self, token_id: int) -> bytes:
        if token_id not in self._id_to_bytes:
            raise KeyError(f"Unknown token_id={token_id} (vocab_size={self.vocab_size})")
        return self._id_to_bytes[token_id]

    def vocab_bytes_map(self) -> dict[int, bytes]:
        return dict(self._id_to_bytes)

    def _bpe_chunk(self, chunk_bytes: bytes) -> list[int]:
        if not chunk_bytes:
            return []
        ids = list(chunk_bytes)
        if len(ids) == 1 or not self._merge_ranks:
            return ids

        ranks = self._merge_ranks
        while len(ids) >= 2:
            best_rank = 1 << 30
            best_pair: tuple[int, int] | None = None
            best_new_id = -1
            for i in range(len(ids) - 1):
                pair = (ids[i], ids[i + 1])
                info = ranks.get(pair)
                if info is not None and info[0] < best_rank:
                    best_rank, best_new_id = info
                    best_pair = pair
            if best_pair is None:
                break

            merged: list[int] = []
            i = 0
            n = len(ids)
            while i < n:
                if i + 1 < n and ids[i] == best_pair[0] and ids[i + 1] == best_pair[1]:
                    merged.append(best_new_id)
                    i += 2
                else:
                    merged.append(ids[i])
                    i += 1
            ids = merged
        return ids

    def encode_bytes(self, data: bytes) -> list[int]:
        if not data:
            return []
        try:
            txt = data.decode("utf-8")
            return self.encode(txt)
        except UnicodeDecodeError:
            return self._bpe_chunk(data)

    def encode(self, text: str) -> list[int]:
        if not text:
            return []
        out: list[int] = []
        for match in _PRETOKENIZE_RE.finditer(text):
            piece = match.group(0).encode("utf-8")
            out.extend(self._bpe_chunk(piece))
        return out

    def decode_bytes(self, token_ids: Sequence[int]) -> bytes:
        return b"".join(self._id_to_bytes.get(tid, b"") for tid in token_ids)

    def decode(self, token_ids: Sequence[int]) -> str:
        return self.decode_bytes(token_ids).decode("utf-8", errors="replace")

    @classmethod
    def train_from_texts(
        cls,
        texts: Iterable[str],
        *,
        target_vocab_size: int = 384,
        min_pair_freq: int = 2,
    ) -> ByteBPETokenizer:
        """Train a deterministic ByteBPETokenizer over `texts` up to `target_vocab_size`."""
        if target_vocab_size < cls.BASE_VOCAB:
            raise ValueError(f"target_vocab_size must be >= {cls.BASE_VOCAB}")

        word_counts: dict[tuple[int, ...], int] = {}
        for txt in texts:
            for m in _PRETOKENIZE_RE.finditer(txt):
                seq = tuple(m.group(0).encode("utf-8"))
                if len(seq) >= 2:
                    word_counts[seq] = word_counts.get(seq, 0) + 1

        merges: list[tuple[int, int]] = []
        num_to_learn = target_vocab_size - cls.BASE_VOCAB

        for step in range(num_to_learn):
            pair_freq: dict[tuple[int, int], int] = {}
            for seq, freq in word_counts.items():
                for i in range(len(seq) - 1):
                    pair = (seq[i], seq[i + 1])
                    pair_freq[pair] = pair_freq.get(pair, 0) + freq
            if not pair_freq:
                break

            # Deterministic tie-break: highest count, then lexicographically smallest pair
            best_pair, best_cnt = max(pair_freq.items(), key=lambda kv: (kv[1], -kv[0][0], -kv[0][1]))
            if best_cnt < min_pair_freq:
                break

            new_id = cls.BASE_VOCAB + step
            merges.append(best_pair)

            updated_words: dict[tuple[int, ...], int] = {}
            p0, p1 = best_pair
            for seq, freq in word_counts.items():
                n = len(seq)
                i = 0
                new_seq: list[int] = []
                while i < n:
                    if i + 1 < n and seq[i] == p0 and seq[i + 1] == p1:
                        new_seq.append(new_id)
                        i += 2
                    else:
                        new_seq.append(seq[i])
                        i += 1
                if len(new_seq) >= 2:
                    t_seq = tuple(new_seq)
                    updated_words[t_seq] = updated_words.get(t_seq, 0) + freq
            word_counts = updated_words

        return cls(merges)

    def to_json(self) -> str:
        return json.dumps({"version": 1, "merges": self._merges})

    @classmethod
    def from_json(cls, payload: str) -> ByteBPETokenizer:
        data = json.loads(payload)
        merges = [(int(a), int(b)) for a, b in data["merges"]]
        return cls(merges)


_DEFAULT_TOKENIZER_CACHE: dict[int, ByteBPETokenizer] = {}


def default_structured_tokenizer(vocab_size: int = 360) -> ByteBPETokenizer:
    """Return a cached, deterministically trained ByteBPETokenizer covering JSON, SQL, and enterprise extraction."""
    cached = _DEFAULT_TOKENIZER_CACHE.get(vocab_size)
    if cached is not None:
        return cached

    seed_corpus = [
        '{"invoice_id":"INV-2026-0412","vendor":"Northbridge","currency":"USD","subtotal":1200,"tax":96,"total":1296,"approved":true}',
        '{"invoice_id":"INV-2026-0881","vendor":"Apex Logistics","currency":"EUR","subtotal":450,"tax":45,"total":495,"approved":false}',
        '{"items":[{"sku":"SKU-101","qty":4,"amount":200},{"sku":"SKU-205","qty":2,"amount":300}],"issue_date":"2026-03-01","due_date":"2026-03-31"}',
        '{"status":"completed","action":"auto_commit","confidence":0.95,"notes":null,"tags":["finance","verified","erp"]}',
        "SELECT account_id, SUM(amount) FROM ledger WHERE status = 'posted' GROUP BY account_id ORDER BY account_id;",
    ] * 4
    tok = ByteBPETokenizer.train_from_texts(seed_corpus, target_vocab_size=vocab_size, min_pair_freq=2)
    _DEFAULT_TOKENIZER_CACHE[vocab_size] = tok
    return tok
