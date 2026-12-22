"""Real Causal Transformer Language Model (RoPE, RMSNorm, GQA, SwiGLU) with Analytical Backprop.

Provides a zero-external-framework autoregressive neural language model supporting:
  - Full-sequence forward pass, incremental single-token KV-cached `step()`, and batched
    multi-token `[K, vocab_size]` `verify_block()` for speculative decoding & jump-forward.
  - Exact analytical reverse-mode differentiation and AdamW optimization so checkpoints can be
    trained in seconds on structured extraction tasks and gradient-checked against finite differences.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Protocol, Sequence, runtime_checkable

from cdecode.core.bitset import HAS_NUMPY
from cdecode.lm.kv_cache import KVCache

if HAS_NUMPY:
    import numpy as np
else:  # pragma: no cover
    np = None  # type: ignore[assignment]


@runtime_checkable
class LanguageModel(Protocol):
    """Unified autoregressive model contract supporting KV-cache rollback and block verification."""

    @property
    def vocab_size(self) -> int: ...

    def new_cache(self) -> Any: ...

    def prefill(self, token_ids: Sequence[int], cache: Any) -> Any: ...

    def step(self, token_id: int, cache: Any) -> Any: ...

    def verify_block(self, token_ids: Sequence[int], cache: Any) -> list[Any]: ...


@dataclass(frozen=True, slots=True)
class TransformerConfig:
    """Architecture hyperparameters for `MicroTransformerLM`."""

    vocab_size: int
    d_model: int = 32
    n_heads: int = 4
    n_kv_heads: int = 2
    n_layers: int = 2
    d_ff: int = 64
    max_seq_len: int = 512
    rope_theta: float = 10_000.0
    rms_eps: float = 1e-5
    seed: int = 17

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError("n_heads must be divisible by n_kv_heads")
        if (self.d_model // self.n_heads) % 2 != 0:
            raise ValueError("head_dim must be even for Rotary Positional Embeddings (RoPE)")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def kv_group_size(self) -> int:
        return self.n_heads // self.n_kv_heads


class MicroTransformerLM:
    """Causal RoPE + RMSNorm + Grouped-Query Attention + SwiGLU Transformer LM.

    Uses `float64` NumPy tensors when NumPy is available (default), with exact analytical
    gradients for every parameter tensor (`tok_emb`, per-layer `rms1`, `wq`, `wk`, `wv`, `wo`,
    `rms2`, `w_gate`, `w_up`, `w_down`, `rms_f`, `lm_head`).
    """

    def __init__(self, config: TransformerConfig) -> None:
        if not HAS_NUMPY:
            raise RuntimeError("MicroTransformerLM requires numpy; use ContextualNGramLM/TabularLM in no-numpy environments")
        self.config = config
        self._vocab_size = config.vocab_size

        rng = np.random.default_rng(config.seed)
        d = config.d_model
        hd = config.head_dim
        kv_d = config.n_kv_heads * hd
        ff = config.d_ff
        scale = 1.0 / math.sqrt(d)

        self.params: dict[str, np.ndarray] = {
            "tok_emb": rng.normal(0.0, scale, size=(config.vocab_size, d)),
            "rms_f": np.ones((d,), dtype=np.float64),
            "lm_head": rng.normal(0.0, scale, size=(d, config.vocab_size)),
        }
        for l_idx in range(config.n_layers):
            p = f"layers.{l_idx}"
            self.params[f"{p}.rms1"] = np.ones((d,), dtype=np.float64)
            self.params[f"{p}.wq"] = rng.normal(0.0, scale, size=(d, d))
            self.params[f"{p}.wk"] = rng.normal(0.0, scale, size=(d, kv_d))
            self.params[f"{p}.wv"] = rng.normal(0.0, scale, size=(d, kv_d))
            self.params[f"{p}.wo"] = rng.normal(0.0, scale / math.sqrt(2 * config.n_layers), size=(d, d))
            self.params[f"{p}.rms2"] = np.ones((d,), dtype=np.float64)
            self.params[f"{p}.w_gate"] = rng.normal(0.0, scale, size=(d, ff))
            self.params[f"{p}.w_up"] = rng.normal(0.0, scale, size=(d, ff))
            self.params[f"{p}.w_down"] = rng.normal(0.0, 1.0 / math.sqrt(ff * 2 * config.n_layers), size=(ff, d))

        # Precompute RoPE cos/sin tables: shape (max_seq_len, head_dim // 2)
        half = hd // 2
        inv_freq = 1.0 / (config.rope_theta ** (np.arange(0, hd, 2, dtype=np.float64) / hd))
        positions = np.arange(config.max_seq_len, dtype=np.float64)
        angles = np.outer(positions, inv_freq)  # (max_seq_len, half)
        self._rope_cos = np.cos(angles)
        self._rope_sin = np.sin(angles)
        assert self._rope_cos.shape == (config.max_seq_len, half)

        # AdamW optimizer states
        self._adam_m: dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._adam_v: dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._adam_step: int = 0

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    def num_parameters(self) -> int:
        return int(sum(arr.size for arr in self.params.values()))

    def new_cache(self) -> KVCache:
        return KVCache(self.config.n_layers, self.config.n_kv_heads, self.config.head_dim)

    # --- Forward Building Blocks ---

    def _rmsnorm_fwd(self, x: np.ndarray, gamma: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ms = np.mean(x * x, axis=-1, keepdims=True)
        inv_rms = 1.0 / np.sqrt(ms + self.config.rms_eps)
        return (x * inv_rms) * gamma, inv_rms

    def _rmsnorm_bwd(
        self,
        dy: np.ndarray,
        x: np.ndarray,
        gamma: np.ndarray,
        inv_rms: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        x_hat = x * inv_rms
        dgamma = np.sum(dy * x_hat, axis=tuple(range(dy.ndim - 1)))
        dx_hat = dy * gamma
        d = x.shape[-1]
        dot = np.sum(dx_hat * x_hat, axis=-1, keepdims=True)
        dx = inv_rms * (dx_hat - x_hat * (dot / d))
        return dx, dgamma

    def _apply_rope_fwd(self, x: np.ndarray, start_pos: int) -> np.ndarray:
        """Apply RoPE to `x` of shape `(T, n_h, head_dim)` starting at `start_pos`."""
        t_len = x.shape[0]
        cos = self._rope_cos[start_pos : start_pos + t_len][:, None, :]  # (T, 1, half)
        sin = self._rope_sin[start_pos : start_pos + t_len][:, None, :]
        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]
        out = np.empty_like(x)
        out[..., 0::2] = x_even * cos - x_odd * sin
        out[..., 1::2] = x_even * sin + x_odd * cos
        return out

    def _apply_rope_bwd(self, dout: np.ndarray, start_pos: int) -> np.ndarray:
        """Transpose (inverse rotation) of RoPE on `dout` of shape `(T, n_h, head_dim)`."""
        t_len = dout.shape[0]
        cos = self._rope_cos[start_pos : start_pos + t_len][:, None, :]
        sin = self._rope_sin[start_pos : start_pos + t_len][:, None, :]
        de = dout[..., 0::2]
        do = dout[..., 1::2]
        dx = np.empty_like(dout)
        dx[..., 0::2] = de * cos + do * sin
        dx[..., 1::2] = -de * sin + do * cos
        return dx

    @staticmethod
    def _silu_fwd(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sig = 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))
        return z * sig, sig

    @staticmethod
    def _silu_bwd(dout: np.ndarray, z: np.ndarray, sig: np.ndarray) -> np.ndarray:
        return dout * sig * (1.0 + z * (1.0 - sig))

    # --- Incremental Inference with KVCache ---

    def _forward_block_with_cache(self, token_ids: Sequence[int], cache: KVCache) -> np.ndarray:
        """Run `T_new = len(token_ids)` tokens starting at `cache.seq_len`, updating `cache`
        and returning logits of shape `(T_new, vocab_size)`."""
        t_new = len(token_ids)
        if t_new == 0:
            raise ValueError("token_ids must be non-empty")
        start_pos = cache.seq_len
        if start_pos + t_new > self.config.max_seq_len:
            raise ValueError(f"Sequence length {start_pos + t_new} exceeds max_seq_len={self.config.max_seq_len}")

        cfg = self.config
        nh = cfg.n_heads
        nkv = cfg.n_kv_heads
        hd = cfg.head_dim
        grp = cfg.kv_group_size
        attn_scale = 1.0 / math.sqrt(hd)

        x = self.params["tok_emb"][np.asarray(token_ids, dtype=np.int64)]  # (T_new, d)

        for l_idx in range(cfg.n_layers):
            p = f"layers.{l_idx}"
            h, _ = self._rmsnorm_fwd(x, self.params[f"{p}.rms1"])
            q = (h @ self.params[f"{p}.wq"]).reshape(t_new, nh, hd)
            k_new = (h @ self.params[f"{p}.wk"]).reshape(t_new, nkv, hd)
            v_new = (h @ self.params[f"{p}.wv"]).reshape(t_new, nkv, hd)

            q = self._apply_rope_fwd(q, start_pos)
            k_new = self._apply_rope_fwd(k_new, start_pos)

            k_all, v_all = cache.append_layer(l_idx, k_new, v_new)  # (T_tot, nkv, hd)
            t_tot = k_all.shape[0]

            # Expand KV heads for GQA: (T_tot, nh, hd)
            if grp > 1:
                k_exp = np.repeat(k_all, grp, axis=1)
                v_exp = np.repeat(v_all, grp, axis=1)
            else:
                k_exp = k_all
                v_exp = v_all

            # Compute causal attention scores: (nh, T_new, T_tot)
            q_t = np.transpose(q, (1, 0, 2))  # (nh, T_new, hd)
            k_t = np.transpose(k_exp, (1, 2, 0))  # (nh, hd, T_tot)
            scores = (q_t @ k_t) * attn_scale

            if t_new > 1:
                q_pos = np.arange(start_pos, start_pos + t_new)[:, None]
                k_pos = np.arange(t_tot)[None, :]
                causal_mask = k_pos <= q_pos  # (T_new, T_tot)
                scores = np.where(causal_mask[None, :, :], scores, -1.0e30)

            s_max = np.max(scores, axis=-1, keepdims=True)
            exp_s = np.exp(scores - s_max)
            probs = exp_s / np.sum(exp_s, axis=-1, keepdims=True)  # (nh, T_new, T_tot)

            v_t = np.transpose(v_exp, (1, 0, 2))  # (nh, T_tot, hd)
            ctx = probs @ v_t  # (nh, T_new, hd)
            ctx_flat = np.transpose(ctx, (1, 0, 2)).reshape(t_new, cfg.d_model)

            x = x + (ctx_flat @ self.params[f"{p}.wo"])

            # SwiGLU FFN
            h2, _ = self._rmsnorm_fwd(x, self.params[f"{p}.rms2"])
            gate_pre = h2 @ self.params[f"{p}.w_gate"]
            up = h2 @ self.params[f"{p}.w_up"]
            gate_act, _ = self._silu_fwd(gate_pre)
            ffn_out = (gate_act * up) @ self.params[f"{p}.w_down"]
            x = x + ffn_out

        xf, _ = self._rmsnorm_fwd(x, self.params["rms_f"])
        logits = xf @ self.params["lm_head"]  # (T_new, V)
        return logits

    def prefill(self, token_ids: Sequence[int], cache: KVCache) -> np.ndarray:
        cache.truncate(0)
        ids = list(token_ids) if token_ids else [257]  # fallback BOS if empty prompt
        logits_block = self._forward_block_with_cache(ids, cache)
        return logits_block[-1]

    def step(self, token_id: int, cache: KVCache) -> np.ndarray:
        logits_block = self._forward_block_with_cache([token_id], cache)
        return logits_block[0]

    def verify_block(self, token_ids: Sequence[int], cache: KVCache) -> list[np.ndarray]:
        logits_block = self._forward_block_with_cache(token_ids, cache)
        return [logits_block[i] for i in range(logits_block.shape[0])]

    def forward_sequence(self, token_ids: Sequence[int]) -> np.ndarray:
        """Stateless full-sequence forward pass returning `(T, vocab_size)` logits."""
        tmp_cache = self.new_cache()
        return self._forward_block_with_cache(token_ids, tmp_cache)

    # --- Exact Analytical Backpropagation & AdamW Training ---

    def loss_and_grads(self, token_ids: Sequence[int]) -> tuple[float, dict[str, np.ndarray]]:
        """Compute exact next-token cross-entropy loss and analytical parameter gradients.

        Given sequence `token_ids` of length `T >= 2`, predicts `token_ids[1:]` from `token_ids[:-1]`.
        """
        if len(token_ids) < 2:
            raise ValueError("Need at least 2 tokens for causal next-token loss")

        inp = np.asarray(token_ids[:-1], dtype=np.int64)
        tgt = np.asarray(token_ids[1:], dtype=np.int64)
        t_len = inp.shape[0]
        cfg = self.config
        nh = cfg.n_heads
        nkv = cfg.n_kv_heads
        hd = cfg.head_dim
        grp = cfg.kv_group_size
        attn_scale = 1.0 / math.sqrt(hd)

        # Forward pass with saved activations
        x0 = self.params["tok_emb"][inp]  # (T, d)
        x = x0
        layer_tape: list[dict[str, Any]] = []

        q_pos = np.arange(t_len)[:, None]
        k_pos = np.arange(t_len)[None, :]
        causal_mask = (k_pos <= q_pos)[None, :, :]  # (1, T, T)

        for l_idx in range(cfg.n_layers):
            p = f"layers.{l_idx}"
            x_in = x
            h1, inv_rms1 = self._rmsnorm_fwd(x_in, self.params[f"{p}.rms1"])
            q_raw = (h1 @ self.params[f"{p}.wq"]).reshape(t_len, nh, hd)
            k_raw = (h1 @ self.params[f"{p}.wk"]).reshape(t_len, nkv, hd)
            v_raw = (h1 @ self.params[f"{p}.wv"]).reshape(t_len, nkv, hd)

            q_rot = self._apply_rope_fwd(q_raw, 0)
            k_rot = self._apply_rope_fwd(k_raw, 0)

            k_exp = np.repeat(k_rot, grp, axis=1) if grp > 1 else k_rot
            v_exp = np.repeat(v_raw, grp, axis=1) if grp > 1 else v_raw

            q_t = np.transpose(q_rot, (1, 0, 2))
            k_t = np.transpose(k_exp, (1, 2, 0))
            scores = (q_t @ k_t) * attn_scale
            scores_masked = np.where(causal_mask, scores, -1.0e30)
            s_max = np.max(scores_masked, axis=-1, keepdims=True)
            exp_s = np.where(causal_mask, np.exp(scores_masked - s_max), 0.0)
            probs = exp_s / np.sum(exp_s, axis=-1, keepdims=True)

            v_t = np.transpose(v_exp, (1, 0, 2))
            ctx = probs @ v_t
            ctx_flat = np.transpose(ctx, (1, 0, 2)).reshape(t_len, cfg.d_model)
            x_mid = x_in + (ctx_flat @ self.params[f"{p}.wo"])

            h2, inv_rms2 = self._rmsnorm_fwd(x_mid, self.params[f"{p}.rms2"])
            gate_pre = h2 @ self.params[f"{p}.w_gate"]
            up = h2 @ self.params[f"{p}.w_up"]
            gate_act, gate_sig = self._silu_fwd(gate_pre)
            hidden_ff = gate_act * up
            x = x_mid + (hidden_ff @ self.params[f"{p}.w_down"])

            layer_tape.append(
                {
                    "x_in": x_in,
                    "h1": h1,
                    "inv_rms1": inv_rms1,
                    "q_t": q_t,
                    "k_exp": k_exp,
                    "v_t": v_t,
                    "probs": probs,
                    "ctx_flat": ctx_flat,
                    "x_mid": x_mid,
                    "h2": h2,
                    "inv_rms2": inv_rms2,
                    "gate_pre": gate_pre,
                    "gate_act": gate_act,
                    "gate_sig": gate_sig,
                    "up": up,
                    "hidden_ff": hidden_ff,
                }
            )

        x_pre_f = x
        xf, inv_rmsf = self._rmsnorm_fwd(x_pre_f, self.params["rms_f"])
        logits = xf @ self.params["lm_head"]  # (T, V)

        l_max = np.max(logits, axis=-1, keepdims=True)
        exp_l = np.exp(logits - l_max)
        sum_exp = np.sum(exp_l, axis=-1, keepdims=True)
        log_probs = (logits - l_max) - np.log(sum_exp)
        loss = float(-np.mean(log_probs[np.arange(t_len), tgt]))

        # Backward pass
        grads: dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in self.params.items()}
        dlogits = (exp_l / sum_exp) / float(t_len)
        dlogits[np.arange(t_len), tgt] -= 1.0 / float(t_len)

        grads["lm_head"] = xf.T @ dlogits
        dxf = dlogits @ self.params["lm_head"].T
        dx, grads["rms_f"] = self._rmsnorm_bwd(dxf, x_pre_f, self.params["rms_f"], inv_rmsf)

        for l_idx in range(cfg.n_layers - 1, -1, -1):
            p = f"layers.{l_idx}"
            tape = layer_tape[l_idx]

            # SwiGLU backward
            grads[f"{p}.w_down"] = tape["hidden_ff"].T @ dx
            dhidden = dx @ self.params[f"{p}.w_down"].T
            dgate_act = dhidden * tape["up"]
            dup = dhidden * tape["gate_act"]
            dgate_pre = self._silu_bwd(dgate_act, tape["gate_pre"], tape["gate_sig"])

            grads[f"{p}.w_gate"] = tape["h2"].T @ dgate_pre
            grads[f"{p}.w_up"] = tape["h2"].T @ dup
            dh2 = (dgate_pre @ self.params[f"{p}.w_gate"].T) + (dup @ self.params[f"{p}.w_up"].T)

            dx_norm2, grads[f"{p}.rms2"] = self._rmsnorm_bwd(
                dh2, tape["x_mid"], self.params[f"{p}.rms2"], tape["inv_rms2"]
            )
            dx_mid = dx + dx_norm2

            # GQA RoPE Causal Attention backward
            grads[f"{p}.wo"] = tape["ctx_flat"].T @ dx_mid
            dctx_flat = dx_mid @ self.params[f"{p}.wo"].T
            dctx = np.transpose(dctx_flat.reshape(t_len, nh, hd), (1, 0, 2))  # (nh, T, hd)

            probs = tape["probs"]
            dprobs = dctx @ np.transpose(tape["v_t"], (0, 2, 1))  # (nh, T, T)
            dv_t = np.transpose(probs, (0, 2, 1)) @ dctx  # (nh, T, hd)

            # Softmax backward: ds = probs * (dprobs - sum(dprobs * probs))
            p_dp_sum = np.sum(dprobs * probs, axis=-1, keepdims=True)
            dscores = np.where(causal_mask, probs * (dprobs - p_dp_sum), 0.0) * attn_scale

            k_exp_t = np.transpose(tape["k_exp"], (1, 0, 2))  # (nh, T, hd)
            dq_t = dscores @ k_exp_t  # (nh, T, hd)
            dk_exp_t = np.transpose(dscores, (0, 2, 1)) @ tape["q_t"]  # (nh, T, hd)

            dq_rot = np.transpose(dq_t, (1, 0, 2))  # (T, nh, hd)
            dk_exp = np.transpose(dk_exp_t, (1, 0, 2))  # (T, nh, hd)
            dv_exp = np.transpose(dv_t, (1, 0, 2))  # (T, nh, hd)

            # Collapse GQA head repetitions back to `n_kv_heads`
            if grp > 1:
                dk_rot = dk_exp.reshape(t_len, nkv, grp, hd).sum(axis=2)
                dv_raw = dv_exp.reshape(t_len, nkv, grp, hd).sum(axis=2)
            else:
                dk_rot = dk_exp
                dv_raw = dv_exp

            dq_raw = self._apply_rope_bwd(dq_rot, 0).reshape(t_len, cfg.d_model)
            dk_raw = self._apply_rope_bwd(dk_rot, 0).reshape(t_len, nkv * hd)
            dv_flat = dv_raw.reshape(t_len, nkv * hd)

            grads[f"{p}.wq"] = tape["h1"].T @ dq_raw
            grads[f"{p}.wk"] = tape["h1"].T @ dk_raw
            grads[f"{p}.wv"] = tape["h1"].T @ dv_flat

            dh1 = (
                (dq_raw @ self.params[f"{p}.wq"].T)
                + (dk_raw @ self.params[f"{p}.wk"].T)
                + (dv_flat @ self.params[f"{p}.wv"].T)
            )
            dx_norm1, grads[f"{p}.rms1"] = self._rmsnorm_bwd(
                dh1, tape["x_in"], self.params[f"{p}.rms1"], tape["inv_rms1"]
            )
            dx = dx_mid + dx_norm1

        np.add.at(grads["tok_emb"], inp, dx)
        return loss, grads

    def train_step(
        self,
        token_ids: Sequence[int],
        *,
        lr: float = 5e-3,
        betas: tuple[float, float] = (0.9, 0.99),
        weight_decay: float = 1e-3,
        grad_clip: float = 1.0,
    ) -> float:
        """Run one analytical backprop + clipped AdamW optimization step, returning scalar loss."""
        loss, grads = self.loss_and_grads(token_ids)

        total_sq = sum(float(np.sum(g * g)) for g in grads.values())
        norm = math.sqrt(total_sq)
        clip_coef = min(1.0, grad_clip / max(norm, 1e-12))

        self._adam_step += 1
        b1, b2 = betas
        bc1 = 1.0 - (b1**self._adam_step)
        bc2 = 1.0 - (b2**self._adam_step)

        for name, param in self.params.items():
            g = grads[name] * clip_coef
            m = self._adam_m[name]
            v = self._adam_v[name]
            m[:] = b1 * m + (1.0 - b1) * g
            v[:] = b2 * v + (1.0 - b2) * (g * g)
            m_hat = m / bc1
            v_hat = v / bc2
            if param.ndim >= 2 and weight_decay > 0.0:
                param -= lr * weight_decay * param
            param -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

        return loss

    def fit_corpus(
        self,
        encoded_sequences: Sequence[Sequence[int]],
        *,
        epochs: int = 12,
        lr: float = 6e-3,
    ) -> list[float]:
        """Fit the model over tokenized structured examples, returning per-epoch mean losses."""
        epoch_losses: list[float] = []
        for _ in range(epochs):
            losses = [self.train_step(seq, lr=lr) for seq in encoded_sequences if len(seq) >= 2]
            epoch_losses.append(sum(losses) / max(1, len(losses)))
        return epoch_losses
