#!/usr/bin/env python3
# Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
# License: Boost Software License   See LICENSE.txt for the full license.
"""
Reference forward pass of Qwen4 (the qwen4exp architecture of the GGUF files), written with
numpy after the reference implementation of Qwen4-35B-A3B (modeling_qwen4_moe.py), to validate
the processor runtime of the engine on the tiny model of tests/tiny_gguf.h.

The file is read by the small GGUF reader of this script (tensors in F32, F16, BF16 and Q8_0),
so that neither the parser nor the kernels of the engine are involved, and the products run in
double precision.  The script takes the weights back to the layout of the reference before it
computes: the value heads of a gated delta net, which the GGUF conversion orders by their key
heads, return to the order in which each key head serves consecutive value heads.  The weights
of the norms that the reference stores as offsets from one hold that one in the file, and are
used as they are.  The tokens are read one after the other by the recurrent layers, the others
reading the whole sequence, and the script writes the logits of every position as raw float32
rows.

    python3 reference_qwen4.py model.gguf out.bin id id id ...
"""

import math
import struct
import sys

import numpy as np

GGUF_SCALARS = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}


class gguf_file:
    """The metadata and the tensors of a GGUF file, the tensors expanded to float64 arrays."""

    def __init__(self, path):
        self.data = open(path, 'rb').read()
        self.pos = 4
        if self.data[:4] != b'GGUF':
            raise ValueError('not a GGUF file')
        version, n_tensors, n_kv = self.take('I'), self.take('Q'), self.take('Q')
        if version != 3:
            raise ValueError('GGUF version %d' % version)
        self.meta = {}
        for _ in range(n_kv):
            key = self.string()
            self.meta[key] = self.value(self.take('I'))
        infos = []
        for _ in range(n_tensors):
            name = self.string()
            dims = [self.take('Q') for _ in range(self.take('I'))]
            infos.append((name, dims, self.take('I'), self.take('Q')))
        alignment = self.meta.get('general.alignment', 32)
        base = (self.pos + alignment - 1) // alignment * alignment
        self.tensors = {}
        for name, dims, kind, offset in infos:
            self.tensors[name] = self.expand(base + offset, dims, kind)

    def take(self, fmt):
        v = struct.unpack_from('<' + fmt, self.data, self.pos)[0]
        self.pos += struct.calcsize('<' + fmt)
        return v

    def string(self):
        n = self.take('Q')
        s = self.data[self.pos:self.pos + n].decode('utf-8')
        self.pos += n
        return s

    def value(self, kind):
        if kind == 8:
            return self.string()
        if kind == 9:
            element, n = self.take('I'), self.take('Q')
            return [self.value(element) for _ in range(n)]
        return self.take(GGUF_SCALARS[kind])

    def expand(self, at, dims, kind):
        n = int(np.prod(dims))
        if kind == 0:
            v = np.frombuffer(self.data, '<f4', n, at).astype(np.float64)
        elif kind == 1:
            v = np.frombuffer(self.data, '<f2', n, at).astype(np.float64)
        elif kind == 30:
            bits = np.frombuffer(self.data, '<u2', n, at).astype(np.uint32) << 16
            v = bits.view(np.float32).astype(np.float64)
        elif kind == 8:
            blocks = np.frombuffer(self.data, np.uint8, n // 32 * 34, at).reshape(-1, 34)
            scales = blocks[:, :2].copy().view('<f2').astype(np.float64)
            values = blocks[:, 2:].copy().view(np.int8).astype(np.float64)
            v = (values * scales).reshape(-1)
        else:
            raise ValueError('tensor type %d' % kind)
        # The rows of the outer dimension first, as numpy orders them.
        return v.reshape(list(reversed(dims)))


def rms(x, w, eps, group=None):
    """x / rms(x) * w over its last axis, or over each group of group values of it."""
    shape = x.shape
    if group is not None:
        x = x.reshape(shape[:-1] + (shape[-1] // group, group))
    y = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return y.reshape(shape) * w


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def silu(x):
    return x * sigmoid(x)


def softplus(x):
    return np.where(x > 20.0, x, np.log1p(np.exp(np.minimum(x, 20.0))))


def rotate(x, cos, sin):
    """The rotary positions of the reference on the first 2 * len(cos) values of the last axis."""
    half = cos.shape[-1]
    y = x.copy()
    a, b = x[..., :half], x[..., half:2 * half]
    y[..., :half] = a * cos - b * sin
    y[..., half:2 * half] = a * sin + b * cos
    return y


class qwen4:
    def __init__(self, f):
        m, a = f.meta, 'qwen4exp.'
        self.t = f.tensors
        self.layers = m[a + 'block_count']
        self.d = m[a + 'embedding_length']
        self.heads = m[a + 'attention.head_count']
        self.kv_heads = m[a + 'attention.head_count_kv']
        self.hd = m[a + 'attention.key_length']
        self.eps = m[a + 'attention.layer_norm_rms_epsilon']
        self.base = m[a + 'rope.freq_base']
        self.rope = m[a + 'rope.dimension_count']
        self.hc = m[a + 'hyper_connection.count']
        self.rank = m[a + 'hyper_connection.low_rank']
        self.recurrent = [bool(v) for v in m[a + 'attention.recurrent_layers']]
        self.group = max(m[a + 'attention.compress_ratios'])
        self.index_heads = m[a + 'attention.indexer.head_count']
        self.index_dim = m[a + 'attention.indexer.key_length']
        self.budget = m[a + 'attention.indexer.top_k']
        self.conv = m[a + 'ssm.conv_kernel']
        self.sd = m[a + 'ssm.state_size']
        self.key_heads = m[a + 'ssm.group_count']
        self.value_heads = m[a + 'ssm.time_step_rank']
        self.used = m[a + 'expert_used_count']
        self.ple_layers = m.get(a + 'ple.layers', [])
        self.ngram = m.get(a + 'ple.ngram_size', 0)
        self.per_ngram = m.get(a + 'ple.heads_per_ngram', 0)
        self.ple_conv = m.get(a + 'ple.conv_kernel', 0)
        self.eos = m.get(a + 'ple.eos_token_id', -1)
        self.multipliers = m.get(a + 'ple.layer_multipliers', [])
        self.offsets = m.get(a + 'ple.head_offsets', [])
        self.sizes = m.get(a + 'ple.head_vocab_sizes', [])
        # The value head of the reference that each value head of the file holds.
        r, k = self.value_heads // self.key_heads, self.key_heads
        gguf_of = [i // r + k * (i % r) for i in range(self.value_heads)]
        self.order = np.array(gguf_of)

    def w(self, name):
        return self.t[name]

    def angles(self, positions):
        inv = 1.0 / (self.base ** (np.arange(0, self.rope, 2, dtype=np.float64) / self.rope))
        f = np.outer(np.asarray(positions, dtype=np.float64), inv)
        return np.cos(f), np.sin(f)

    def read(self, x, prefix, inject=True):
        """The read of a hyper-connection: the mixed input, the weights of the writes."""
        xn = rms(x, self.w(prefix + '_norm.weight'), self.eps, self.d)
        lo = xn @ self.w(prefix + ('_down_inject.weight' if inject else '_down.weight')).T
        mix = sigmoid(silu(lo[:, :self.rank] / self.hc) @ self.w(prefix + '_up.weight').T)
        mixed = (mix * xn).reshape(-1, self.hc, self.d).mean(axis=1)
        weights = 2.0 * sigmoid(lo[:, self.rank:] / self.hc) if inject else None
        return mixed, weights

    def ngram_ids(self, tokens):
        """The n-gram identifiers of each token, after _shift_right_ignore_eos of the reference."""
        history = np.array([self.eos] * (self.ngram - 1) + list(tokens), dtype=np.int64)
        n = len(history)
        positions = np.arange(n)
        eos_at = np.where(history == self.eos, positions, -1)
        before = np.concatenate([[-1], np.maximum.accumulate(eos_at)[:-1]])
        in_segment = positions - (before + 1)
        shifted = []
        for shift in range(self.ngram):
            source = positions - shift
            valid = (in_segment >= shift) & (source >= 0)
            shifted.append(np.where(valid, history[np.maximum(source, 0)], self.eos))
        rows = []
        for size in range(2, self.ngram + 1):
            mixed = [0] * n
            for p in range(n):
                v = 0
                for k in range(size):
                    v ^= int(shifted[k][p]) * self.multipliers[k]
                mixed[p] = v & ((1 << 64) - 1)
            start = (size - 2) * self.per_ngram
            for h in range(start, start + self.per_ngram):
                rows.append([mixed[p] % self.sizes[h] + self.offsets[h] for p in range(n)])
        return np.array(rows, dtype=np.int64).T[self.ngram - 1:]

    def ple(self, x, tokens, p):
        table = self.w('per_layer_token_embd.weight')
        ids = self.ngram_ids(tokens)
        emb = table[ids].reshape(len(tokens), -1)
        key = rms(emb @ self.w(p + 'ple_key.weight').T, self.w(p + 'ple_norm_key.weight'), self.eps, self.d)
        value = emb @ self.w(p + 'ple_value.weight').T
        query = rms(x, self.w(p + 'ple_norm_query.weight'), self.eps, self.d)
        gate = (key * query).reshape(-1, self.hc, self.d).sum(axis=-1) / math.sqrt(self.d)
        gate = np.sqrt(np.maximum(np.abs(gate), 1e-6)) * np.sign(gate)
        gated = (sigmoid(gate)[:, :, None] * value[:, None, :]).reshape(len(tokens), -1)
        normed = rms(gated, self.w(p + 'ple_norm_conv.weight'), self.eps, self.d)
        w = self.w(p + 'ple_conv1d.weight')
        k, dilation = self.ple_conv, self.ngram
        out = np.zeros_like(normed)
        for t in range(len(tokens)):
            acc = np.zeros(normed.shape[1])
            for j in range(k):
                src = t - (k - 1 - j) * dilation
                if src >= 0:
                    acc += w[:, j] * normed[src]
            out[t] = silu(acc)
        return gated + out

    def delta_net(self, u, p):
        T = u.shape[0]
        kh, vh, sd = self.key_heads, self.value_heads, self.sd
        kd, vd = kh * sd, vh * sd
        r = vh // kh
        o = self.order
        proj = u @ self.w(p + 'attn_qkv_gate.weight').T
        q, k = proj[:, :kd], proj[:, kd:2 * kd]
        # The value heads, the gates and the constants back in the order of the reference.
        v = proj[:, 2 * kd:2 * kd + vd].reshape(T, vh, sd)[:, o].reshape(T, vd)
        z = proj[:, 2 * kd + vd:].reshape(T, vh, sd)[:, o]
        ba = u @ self.w(p + 'ssm_beta_alpha.weight').T
        b, a = ba[:, :vh][:, o], ba[:, vh:][:, o]
        A = self.w(p + 'ssm_a')[o]
        dt = self.w(p + 'ssm_dt.bias')[o]
        conv_w = self.w(p + 'ssm_conv1d.weight')
        conv_w = np.concatenate([conv_w[:2 * kd], conv_w[2 * kd:].reshape(vh, sd, -1)[o].reshape(vd, -1)])
        out_w = self.w(p + 'ssm_out.weight').reshape(self.d, vh, sd)[:, o].reshape(self.d, vd)
        x = np.concatenate([q, k, v], axis=1)
        conv = np.zeros_like(x)
        for t in range(T):
            acc = np.zeros(x.shape[1])
            for j in range(self.conv):
                src = t - (self.conv - 1 - j)
                if src >= 0:
                    acc += conv_w[:, j] * x[src]
            conv[t] = silu(acc)
        q = conv[:, :kd].reshape(T, kh, sd)
        k = conv[:, kd:2 * kd].reshape(T, kh, sd)
        v = conv[:, 2 * kd:].reshape(T, vh, sd)
        q = q / np.sqrt((q * q).sum(-1, keepdims=True) + 1e-6) / math.sqrt(sd)
        k = k / np.sqrt((k * k).sum(-1, keepdims=True) + 1e-6)
        # Each key head serves consecutive value heads.
        q = np.repeat(q, r, axis=1)
        k = np.repeat(k, r, axis=1)
        beta = sigmoid(b)
        g = A * softplus(a + dt)
        state = np.zeros((vh, sd, sd))
        out = np.zeros((T, vh, sd))
        for t in range(T):
            state *= np.exp(g[t])[:, None, None]
            memory = np.einsum('hij,hi->hj', state, k[t])
            delta = (v[t] - memory) * beta[t][:, None]
            state += k[t][:, :, None] * delta[:, None, :]
            out[t] = np.einsum('hij,hi->hj', state, q[t])
        out = rms(out, self.w(p + 'ssm_norm.weight'), self.eps) * sigmoid(z)
        return out.reshape(T, vd) @ out_w.T

    def attention(self, u, p):
        T = u.shape[0]
        H, KVH, hd, G = self.heads, self.kv_heads, self.hd, self.group
        qg = (u @ self.w(p + 'attn_q.weight').T).reshape(T, H, 2 * hd)
        q, gate = qg[:, :, :hd], qg[:, :, hd:].reshape(T, H * hd)
        k = (u @ self.w(p + 'attn_k.weight').T).reshape(T, KVH, hd)
        v = (u @ self.w(p + 'attn_v.weight').T).reshape(T, KVH, hd)
        q = rms(q, self.w(p + 'attn_q_norm.weight'), self.eps)
        k = rms(k, self.w(p + 'attn_k_norm.weight'), self.eps)
        cos, sin = self.angles(range(T))
        q = rotate(q, cos[:, None, :], sin[:, None, :])
        k = rotate(k, cos[:, None, :], sin[:, None, :])

        # The indexer: its queries, and the compressed keys of the groups of positions.
        iq = (u @ self.w(p + 'indexer.q_proj.weight').T).reshape(T, self.index_heads, self.index_dim)
        iq = rotate(rms(iq, self.w(p + 'indexer.q_norm.weight'), self.eps), cos[:, None, :], sin[:, None, :])
        ik = u @ self.w(p + 'indexer.k_proj.weight').T
        groups = []
        for b in range(T // G):
            key = rms(ik[b * G:(b + 1) * G].mean(axis=0), self.w(p + 'indexer.k_norm.weight'), self.eps)
            groups.append(rotate(key, cos[b * G], sin[b * G]))
        groups = np.array(groups).reshape(-1, self.index_dim)

        out = np.zeros((T, H, hd))
        for t in range(T):
            nb = (t + 1) // G
            if nb <= self.budget // G:
                seen = list(range(t + 1))
            else:
                scores = np.maximum(iq[t] @ groups[:nb].T, 0.0).sum(axis=0) / math.sqrt(self.index_dim)
                # The best scores, ties going to the earlier group (a stable sort).
                best = sorted(np.argsort(-scores, kind='stable')[:self.budget // G])
                seen = [b * G + j for b in best for j in range(G)] + list(range(nb * G, t + 1))
            for h in range(H):
                kv = h // (H // KVH)
                s = k[seen, kv] @ q[t, h] / math.sqrt(hd)
                e = np.exp(s - s.max())
                out[t, h] = (e / e.sum()) @ v[seen, kv]
        return (out.reshape(T, H * hd) * sigmoid(gate)) @ self.w(p + 'attn_output.weight').T

    def experts(self, u, p):
        logits = u @ self.w(p + 'ffn_gate_inp.weight').T
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        gate, up, down = (self.w(p + 'ffn_%s_exps.weight' % n) for n in ('gate', 'up', 'down'))
        out = np.zeros_like(u)
        for t in range(u.shape[0]):
            chosen = np.argsort(-probs[t], kind='stable')[:self.used]
            weights = probs[t][chosen] / probs[t][chosen].sum()
            for e, w in zip(chosen, weights):
                out[t] += w * (down[e] @ (silu(gate[e] @ u[t]) * (up[e] @ u[t])))
        shared = (silu(u @ self.w(p + 'ffn_gate_shexp.weight').T) * (u @ self.w(p + 'ffn_up_shexp.weight').T)) \
            @ self.w(p + 'ffn_down_shexp.weight').T
        return out + sigmoid(u @ self.w(p + 'ffn_gate_inp_shexp.weight'))[:, None] * shared

    def forward(self, tokens):
        T = len(tokens)
        x = np.tile(self.w('token_embd.weight')[tokens], (1, self.hc))
        for layer in range(self.layers):
            p = 'blk.%d.' % layer
            if layer in self.ple_layers:
                x = x + self.ple(x, tokens, p)
            u, weights = self.read(x, p + 'hc_attn')
            y = self.delta_net(u, p) if self.recurrent[layer] else self.attention(u, p)
            x = x + (weights[:, :, None] * y[:, None, :]).reshape(T, -1)
            u, weights = self.read(x, p + 'hc_ffn')
            y = self.experts(u, p)
            x = x + (weights[:, :, None] * y[:, None, :]).reshape(T, -1)
        h, _ = self.read(x, 'output_hc', inject=False)
        return h @ self.w('output.weight').T


def main():
    if len(sys.argv) < 4:
        print(__doc__)
        return 2
    f = gguf_file(sys.argv[1])
    if f.meta.get('general.architecture') != 'qwen4exp':
        print('not a qwen4exp model')
        return 2
    tokens = [int(t) for t in sys.argv[3:]]
    logits = qwen4(f).forward(tokens)
    logits.astype('<f4').tofile(sys.argv[2])
    print('%d positions, %d logits each, written to %s' % (logits.shape[0], logits.shape[1], sys.argv[2]))
    return 0


if __name__ == '__main__':
    sys.exit(main())
