"""Opt-in hand-written Metal kernels for the per-voxel network of a training step.

Off unless MORPHOVOXEL_METAL_FUSED=1. When on, a genome-conditioned NeuralCA3D training
step on an Apple GPU (gradients on, prepared gene conditioning, one or two equal hidden
layers, no environment context or active blocks) computes its network with two kernels:

- forward: a threadgroup takes a tile of voxels, runs every layer with 8x8 simdgroup
  matrix instructions in threadgroup memory, and skips tiles with no voxel that is alive
  and firing (the living update multiplies every other voxel's delta by zero);
- backward: recomputes the activations and accumulates the weight, bias, offset and scale
  gradients per threadgroup into a small buffer that PyTorch then sums.

The step's state and gradients match the standard path to float rounding
(tests/test_metal_fused.py), but not bit for bit: over a run the rounding differences
grow, so a run with the kernels is not reproducible against one without (losses differed
by about 0.1% after 40 updates; the standard path repeats exactly). A whole training
update ran about 1.5x faster in the prototype (1.6x with 16 channels and 128 units).
Any failure turns the kernels off for the rest of the process and falls back to the
standard path.

To remove: delete this file and tests/test_metal_fused.py, and the lines marked
"metal_fused" in model_3d.py.
"""
from __future__ import annotations

import functools
import logging
import os

import torch

LOGGER = logging.getLogger(__name__)
ENABLED = os.environ.get("MORPHOVOXEL_METAL_FUSED", "0") == "1"

SOURCE = r"""
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
constant constexpr uint F = {F}, FP = {FP}, H = {H}, O = {O}, OP = {OP}, V = {V}, T = {T}, TWO = {TWO};
constant constexpr uint NS = {NS}, THREADS = NS * 32, CHUNK = {CHUNK};
// Partial-gradient slot layout (floats): dW1 [H, FP], dW2 [H, H], dW3 [OP, H], db2 [H], db3 [OP], doff [H], dscale [H].
constant constexpr uint P_W1 = 0, P_W2 = P_W1 + H * FP, P_W3 = P_W2 + H * H, P_B2 = P_W3 + OP * H,
                        P_B3 = P_B2 + H, P_OFF = P_B3 + OP, P_SC = P_OFF + H, P_SIZE = P_SC + H;

// out[M, T] = (transpose ? A^T : A)[M, K] . B[K, T]; A in device memory with row stride lda,
// B and out in threadgroup memory with row stride T. Simdgroup `sg` of NS takes every NS-th 8x8 tile.
template <bool TRANS>
inline void matmul(device const float* A, uint lda, threadgroup const float* B, threadgroup float* out,
                   uint M, uint K, uint sg) {{
  for (uint tile = sg; tile < (M / 8) * (T / 8); tile += NS) {{
    const uint m0 = (tile / (T / 8)) * 8, t0 = (tile % (T / 8)) * 8;
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), a, b;
    for (uint k0 = 0; k0 < K; k0 += 8) {{
      if (TRANS) simdgroup_load(a, A + k0 * lda + m0, lda, ulong2(0, 0), true);
      else simdgroup_load(a, A + m0 * lda + k0, lda);
      simdgroup_load(b, B + k0 * T + t0, T);
      simdgroup_multiply_accumulate(acc, a, b, acc);
    }}
    simdgroup_store(acc, out + m0 * T + t0, T);
  }}
}}

// slot[M, N] += A[M, T] . B[N, T]^T, both in threadgroup memory (row stride T).
inline void accumulate(threadgroup const float* A, threadgroup const float* B, device float* slot,
                       uint M, uint N, uint sg) {{
  for (uint tile = sg; tile < (M / 8) * (N / 8); tile += NS) {{
    const uint m0 = (tile / (N / 8)) * 8, n0 = (tile % (N / 8)) * 8;
    simdgroup_float8x8 acc, a, b;
    simdgroup_load(acc, slot + m0 * N + n0, N);
    for (uint t0 = 0; t0 < T; t0 += 8) {{
      simdgroup_load(a, A + m0 * T + t0, T);
      simdgroup_load(b, B + n0 * T + t0, T, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(acc, a, b, acc);
    }}
    simdgroup_store(acc, slot + m0 * N + n0, N);
  }}
}}

inline bool load_tile(device const float* x, device const float* mask, threadgroup float* xs,
                      threadgroup float* ms, threadgroup atomic_uint* live, uint b, uint v0, uint tid) {{
  if (tid == 0) atomic_store_explicit(live, 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint t = tid; t < T; t += THREADS) {{
    const float m = mask[b * V + v0 + t];
    ms[t] = m;
    if (m != 0.0f) atomic_store_explicit(live, 1u, memory_order_relaxed);
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (atomic_load_explicit(live, memory_order_relaxed) == 0u) return false;
  for (uint i = tid; i < FP * T; i += THREADS) {{
    const uint f = i / T;
    xs[i] = f < F ? x[(b * F + f) * V + v0 + i % T] : 0.0f;
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return true;
}}

kernel void forward(device const float* x [[buffer(0)]], device const float* mask [[buffer(1)]],
                    device const float* offset [[buffer(2)]], device const float* scale [[buffer(3)]],
                    device const float* w1 [[buffer(4)]], device const float* w2 [[buffer(5)]],
                    device const float* b2 [[buffer(6)]], device const float* w3 [[buffer(7)]],
                    device const float* b3 [[buffer(8)]], device float* out [[buffer(9)]],
                    uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]]) {{
  threadgroup float xs[FP * T], h1[H * T], h2[H * T], os[OP * T], ms[T];
  threadgroup atomic_uint live;
  const uint b = (group * T) / V, v0 = (group * T) % V;
  if (!load_tile(x, mask, xs, ms, &live, b, v0, tid)) {{
    for (uint i = tid; i < O * T; i += THREADS) out[(b * O + i / T) * V + v0 + i % T] = 0.0f;
    return;
  }}
  matmul<false>(w1, FP, xs, h1, H, FP, sg);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = tid; i < H * T; i += THREADS) {{
    const uint j = i / T;
    h1[i] = max((h1[i] + offset[b * H + j]) * scale[b * H + j], 0.0f);
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* last = h1;
  if (TWO) {{
    matmul<false>(w2, H, h1, h2, H, H, sg);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < H * T; i += THREADS) h2[i] = max(h2[i] + b2[i / T], 0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    last = h2;
  }}
  matmul<false>(w3, H, last, os, OP, H, sg);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = tid; i < O * T; i += THREADS) {{
    const uint o = i / T, t = i % T;
    out[(b * O + o) * V + v0 + t] = ms[t] != 0.0f ? os[i] + b3[o] : 0.0f;
  }}
}}

kernel void backward(device const float* x [[buffer(0)]], device const float* mask [[buffer(1)]],
                     device const float* offset [[buffer(2)]], device const float* scale [[buffer(3)]],
                     device const float* w1 [[buffer(4)]], device const float* w2 [[buffer(5)]],
                     device const float* b2 [[buffer(6)]], device const float* w3 [[buffer(7)]],
                     device const float* gout [[buffer(8)]], device float* gx [[buffer(9)]],
                     device float* partial [[buffer(10)]],
                     uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]]) {{
  threadgroup float xs[FP * T], p1[H * T], h1[H * T], h2[H * T], d2[H * T], gs[OP * T], ms[T];
  threadgroup atomic_uint live;
  device float* slot = partial + group * P_SIZE;
  for (uint c = 0; c < CHUNK; c++) {{
    const uint tile = group * CHUNK + c, b = (tile * T) / V, v0 = (tile * T) % V;
    if (!load_tile(x, mask, xs, ms, &live, b, v0, tid)) {{
      for (uint i = tid; i < F * T; i += THREADS) gx[(b * F + i / T) * V + v0 + i % T] = 0.0f;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      continue;
    }}
    for (uint i = tid; i < OP * T; i += THREADS) {{
      const uint o = i / T, t = i % T;
      gs[i] = o < O ? gout[(b * O + o) * V + v0 + t] * ms[t] : 0.0f;
    }}
    // Recompute the forward activations.
    matmul<false>(w1, FP, xs, p1, H, FP, sg);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < H * T; i += THREADS) {{
      const uint j = i / T;
      const float p = p1[i] + offset[b * H + j];
      p1[i] = p;
      h1[i] = max(p * scale[b * H + j], 0.0f);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* last = h1;
    if (TWO) {{
      matmul<false>(w2, H, h1, h2, H, H, sg);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint i = tid; i < H * T; i += THREADS) h2[i] = max(h2[i] + b2[i / T], 0.0f);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      last = h2;
    }}
    // Output layer: dW3 += g . last^T, db3 += sum g, then dL/d(last) = W3^T g.
    accumulate(gs, last, slot + P_W3, OP, H, sg);
    for (uint o = tid; o < OP; o += THREADS) {{
      float s = 0.0f;
      for (uint t = 0; t < T; t++) s += gs[o * T + t];
      slot[P_B3 + o] += s;
    }}
    matmul<true>(w3, H, gs, d2, H, OP, sg);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (TWO) {{
      for (uint i = tid; i < H * T; i += THREADS) d2[i] = h2[i] > 0.0f ? d2[i] : 0.0f;   // dL/d(pre2)
      threadgroup_barrier(mem_flags::mem_threadgroup);
      accumulate(d2, h1, slot + P_W2, H, H, sg);
      for (uint j = tid; j < H; j += THREADS) {{
        float s = 0.0f;
        for (uint t = 0; t < T; t++) s += d2[j * T + t];
        slot[P_B2 + j] += s;
      }}
      matmul<true>(w2, H, d2, h2, H, H, sg);    // h2 now holds dL/d(h1)
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
    threadgroup float* dh1 = TWO ? h2 : d2;
    for (uint i = tid; i < H * T; i += THREADS) {{
      const uint j = i / T;
      const float sc = scale[b * H + j], p = p1[i];
      const float ds = p * sc > 0.0f ? dh1[i] : 0.0f;
      dh1[i] = ds * sc;     // dL/d(W1 x + offset)
      p1[i] = ds * p;       // dL/dscale, per voxel
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = tid; j < H; j += THREADS) {{
      float so = 0.0f, ss = 0.0f;
      for (uint t = 0; t < T; t++) {{ so += dh1[j * T + t]; ss += p1[j * T + t]; }}
      slot[P_OFF + j] += so;
      slot[P_SC + j] += ss;
    }}
    accumulate(dh1, xs, slot + P_W1, H, FP, sg);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    matmul<true>(w1, FP, dh1, xs, FP, H, sg);   // xs now holds dL/dx
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < F * T; i += THREADS) gx[(b * F + i / T) * V + v0 + i % T] = xs[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }}
}}
"""



def _pad(n: int) -> int:
    return (n + 7) // 8 * 8


@functools.lru_cache(maxsize=None)
def _library(F: int, H: int, O: int, V: int, B: int, two: bool):
    T = 16 if H <= 64 else 8          # threadgroup memory is 32 KB
    tiles = B * V // T
    chunk = next(c for c in (16, 8, 4, 2, 1) if (V // T) % c == 0)   # chunks never cross trees
    source = SOURCE.format(F=F, FP=_pad(F), H=H, O=O, OP=_pad(O), V=V, T=T, TWO=int(two), NS=4, CHUNK=chunk)
    return torch.mps.compile_shader(source), T, tiles, chunk


def _padded(w1, w2, b2, w3):
    H, F = w1.shape
    W1 = w1.new_zeros(H, _pad(F))
    W1[:, :F] = w1
    W3 = w3.new_zeros(_pad(w3.shape[0]), H)
    W3[: w3.shape[0]] = w3
    W2 = w2.contiguous() if w2 is not None else w1.new_zeros(1)
    B2 = b2.contiguous() if b2 is not None else w1.new_zeros(1)
    return W1, W2, B2, W3


class _FusedNetwork(torch.autograd.Function):
    """delta = (W3 h + b3) * mask with h = relu(W2 relu((W1 x + offset) * scale) + b2)."""

    @staticmethod
    def forward(ctx, x, mask, offset, scale, w1, w2, b2, w3, b3):
        B, F, V = x.shape
        H, O, two = w1.shape[0], w3.shape[0], w2 is not None
        lib, T, tiles, _ = _library(F, H, O, V, B, two)
        W1, W2, B2, W3 = _padded(w1, w2, b2, w3)
        x, mask, offset, scale = x.contiguous(), mask.contiguous(), offset.contiguous(), scale.contiguous()
        out = x.new_empty(B, O, V)
        lib.forward(x, mask, offset, scale, W1, W2, B2, W3, b3.contiguous(), out, threads=tiles * 128, group_size=128)
        ctx.shape = (B, F, V, H, O, two)
        ctx.save_for_backward(x, mask, offset, scale, W1, W2, B2, W3)
        return out

    @staticmethod
    def backward(ctx, gout):
        x, mask, offset, scale, W1, W2, B2, W3 = ctx.saved_tensors
        B, F, V, H, O, two = ctx.shape
        lib, T, tiles, chunk = _library(F, H, O, V, B, two)
        FP, OP = _pad(F), _pad(O)
        groups = tiles // chunk
        partial = x.new_zeros(groups, H * FP + H * H + OP * H + H + OP + 2 * H)
        gx = torch.empty_like(x)
        lib.backward(x, mask, offset, scale, W1, W2, B2, W3, gout.contiguous(), gx, partial,
                     threads=groups * 128, group_size=128)
        cut = [H * FP, H * H, OP * H, H, OP]
        gw1, gw2, gw3, gb2, gb3 = torch.split(partial.sum(0)[: sum(cut)], cut)
        per_tree = partial[:, sum(cut):].view(B, groups // B, 2, H).sum(1)
        return (gx, None, per_tree[:, 0], per_tree[:, 1], gw1.view(H, FP)[:, :F],
                gw2.view(H, H) if two else None, gb2 if two else None, gw3.view(OP, H)[:O], gb3[:O])


def applies(model, state: torch.Tensor, prepared_conditioning) -> bool:
    """Whether this step may use the kernels (opt-in, Apple GPU, training, supported shape)."""
    if not (ENABLED and prepared_conditioning is not None and state.device.type == "mps" and torch.is_grad_enabled()):
        return False
    convs = [layer for layer in model.update if isinstance(layer, torch.nn.Conv3d)]
    widths = {layer.out_channels for layer in convs[:-1]}
    tile = 16 if max(widths) <= 64 else 8
    return (not model.context_channels and not model.active_blocks and len(convs) in (2, 3) and len(widths) == 1
            and next(iter(widths)) % 8 == 0 and state[0, 0].numel() % (tile * 16) == 0)


def delta(model, state: torch.Tensor, features: torch.Tensor, fire: torch.Tensor, prepared_conditioning):
    """The network's update for this step, zero wherever the living update discards it.

    Returns None (and turns the kernels off) if they fail, so the caller falls back."""
    global ENABLED
    try:
        from .model_3d import _shifted_max
        from .perception_3d import compiled

        weight, offset, *rest = prepared_conditioning
        convs = [layer for layer in model.update if isinstance(layer, torch.nn.Conv3d)]
        B, H = state.shape[0], convs[0].out_channels
        scale = rest[0].reshape(B, H) if rest else offset.new_ones(B, H)
        before = compiled(_shifted_max)(state[:, :1]) > 0.1
        mask = (before & fire).to(features.dtype).reshape(B, -1)
        two = len(convs) == 3
        out = _FusedNetwork.apply(
            features.reshape(B, features.shape[1], -1), mask, offset.reshape(B, H), scale,
            weight.reshape(H, -1), convs[1].weight.reshape(H, H) if two else None, convs[1].bias if two else None,
            convs[-1].weight.reshape(convs[-1].out_channels, H), convs[-1].bias,
        )
        return out.view_as(state)
    except Exception as error:  # noqa: BLE001 - any failure falls back to the standard path
        ENABLED = False
        LOGGER.warning("Metal fused kernels failed (%s); using the standard path from now on", error)
        return None
