"""Pure NVIDIA Warp LearnedOptimizer (width=96, depth=1) with Tensor-Core tile_matmul & CUDA Graph capture.

Zero PyTorch / zero Triton dependencies. Numerically matches nedo/nn/network.py in float32.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
if __package__:
    from . import compiler_paths as _compiler_paths
else:
    import compiler_paths as _compiler_paths

_compiler_paths.apply()
import warp as wp

if __package__:
    from .nedo_weights import DEFAULT_CHECKPOINT, load_nedo_checkpoint
else:
    from nedo_weights import DEFAULT_CHECKPOINT, load_nedo_checkpoint

wp.set_module_options({"enable_backward": False})

_MIN_LOG_SCALE = wp.constant(-20.0)
_MAX_LOG_SCALE = wp.constant(-3.0)
_LN_EPS = wp.constant(1.0e-5)
_F32_TINY = wp.constant(1.17549435e-38)
_INV_SQRT2 = wp.constant(0.7071067811865475)


@wp.func
def _silu(x: float) -> float:
    return x / (1.0 + wp.exp(-x))


@wp.func
def _gelu(x: float) -> float:
    z = x * _INV_SQRT2
    sign = 1.0
    if z < 0.0:
        sign = -1.0
    az = wp.abs(z)
    t = 1.0 / (1.0 + 0.3275911 * az)
    poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t
    erf_val = sign * (1.0 - poly * wp.exp(-az * az))
    return 0.5 * x * (1.0 + erf_val)


@wp.func
def _soft_clip(x: float) -> float:
    return 10.0 * wp.tanh(x * 0.1)


@wp.kernel
def _reset_scalars(peak_out: wp.array[float], sumsq_out: wp.array[float], global_mean: wp.array[float]):
    i = wp.tid()
    if i == 0:
        peak_out[0] = 0.0
        sumsq_out[0] = 0.0
    if i < global_mean.shape[0]:
        global_mean[i] = 0.0


@wp.kernel
def _mask_and_peak(
    grad: wp.array[wp.vec3],
    pinned: wp.array[wp.int32],
    raw_grad: wp.array[wp.vec3],
    peak_out: wp.array[float],
):
    i = wp.tid()
    if pinned[i] != 0:
        raw_grad[i] = wp.vec3(0.0, 0.0, 0.0)
        return
    g = grad[i]
    if not (wp.isfinite(g[0]) and wp.isfinite(g[1]) and wp.isfinite(g[2])):
        g = wp.vec3(0.0, 0.0, 0.0)
    else:
        g = wp.vec3(
            wp.clamp(g[0], -1.0e5, 1.0e5),
            wp.clamp(g[1], -1.0e5, 1.0e5),
            wp.clamp(g[2], -1.0e5, 1.0e5),
        )
    raw_grad[i] = g
    m = wp.max(wp.abs(g[0]), wp.max(wp.abs(g[1]), wp.abs(g[2])))
    if m > 0.0:
        wp.atomic_max(peak_out, 0, m)


@wp.kernel
def _accumulate_scaled_sq(
    raw_grad: wp.array[wp.vec3],
    peak_in: wp.array[float],
    sumsq_out: wp.array[float],
):
    i = wp.tid()
    pk = peak_in[0]
    inv = 1.0
    if pk > 0.0:
        inv = 1.0 / pk
    g = raw_grad[i] * inv
    wp.atomic_add(sumsq_out, 0, wp.dot(g, g))


@wp.kernel
def _enc_l1_silu(
    raw_grad: wp.array[wp.vec3],
    last_grad: wp.array[wp.vec3],
    last_upd: wp.array[wp.vec3],
    pinned: wp.array[wp.int32],
    peak_in: wp.array[float],
    sumsq_in: wp.array[float],
    free_count_x3_arr: wp.array[float],
    log_scale: wp.array[float],
    w0: wp.array2d[float],
    b0: wp.array[float],
    num_verts: int,
    out_h0: wp.array2d[float],
):
    i, j = wp.tid()
    if i >= num_verts:
        out_h0[i, j] = 0.0
        return
    pk = peak_in[0]
    free_count_x3 = wp.max(free_count_x3_arr[0], 1.0)
    ms = wp.max(sumsq_in[0] / free_count_x3, _F32_TINY)
    g_rms = wp.max(pk * wp.sqrt(ms), _F32_TINY)
    inv_g = 1.0 / g_rms
    sx = 1.0 / wp.max(wp.exp(log_scale[0]), _F32_TINY)
    sy = 1.0 / wp.max(wp.exp(log_scale[1]), _F32_TINY)
    sz = 1.0 / wp.max(wp.exp(log_scale[2]), _F32_TINY)

    rg = raw_grad[i]
    if pinned[i] != 0:
        lg = wp.vec3(0.0, 0.0, 0.0)
        lu = wp.vec3(0.0, 0.0, 0.0)
    else:
        lg = last_grad[i]
        lu = last_upd[i]

    f0 = _soft_clip(rg[0] * inv_g)
    f1 = _soft_clip(rg[1] * inv_g)
    f2 = _soft_clip(rg[2] * inv_g)
    f3 = _soft_clip(lg[0] * inv_g)
    f4 = _soft_clip(lg[1] * inv_g)
    f5 = _soft_clip(lg[2] * inv_g)
    f6 = _soft_clip(lu[0] * sx)
    f7 = _soft_clip(lu[1] * sy)
    f8 = _soft_clip(lu[2] * sz)

    acc = (
        b0[j]
        + w0[j, 0] * f0 + w0[j, 1] * f1 + w0[j, 2] * f2
        + w0[j, 3] * f3 + w0[j, 4] * f4 + w0[j, 5] * f5
        + w0[j, 6] * f6 + w0[j, 7] * f7 + w0[j, 8] * f8
    )
    out_h0[i, j] = _silu(acc)


@wp.kernel
def _tiled_matmul_k3(A: wp.array2d[float], B_t: wp.array2d[float], C: wp.array2d[float]):
    bi, bj = wp.tid()
    acc = wp.tile_zeros(shape=(32, 32), dtype=float)
    for k in range(3):
        a = wp.tile_load(A, shape=(32, 32), offset=(bi * 32, k * 32))
        b = wp.tile_load(B_t, shape=(32, 32), offset=(k * 32, bj * 32))
        wp.tile_matmul(a, b, acc)
    wp.tile_store(C, acc, offset=(bi * 32, bj * 32))


@wp.kernel
def _tiled_matmul_k3_add(A: wp.array2d[float], B_t: wp.array2d[float], k_base: int, C: wp.array2d[float]):
    bi, bj = wp.tid()
    acc = wp.tile_load(C, shape=(32, 32), offset=(bi * 32, bj * 32))
    for k in range(3):
        a = wp.tile_load(A, shape=(32, 32), offset=(bi * 32, k_base + k * 32))
        b = wp.tile_load(B_t, shape=(32, 32), offset=(k_base + k * 32, bj * 32))
        wp.tile_matmul(a, b, acc)
    wp.tile_store(C, acc, offset=(bi * 32, bj * 32))


@wp.kernel
def _bias_act_res_2d(
    x: wp.array2d[float],
    b: wp.array[float],
    act_mode: int,  # 0=none, 1=silu, 2=gelu
    res: wp.array2d[float],
    use_res: int,
    num_verts: int,
):
    i, j = wp.tid()
    if i >= num_verts:
        x[i, j] = 0.0
        return
    v = x[i, j] + b[j]
    if act_mode == 1:
        v = _silu(v)
    elif act_mode == 2:
        v = _gelu(v)
    if use_res != 0:
        v += res[i, j]
    x[i, j] = v


@wp.kernel
def _layernorm_2d(
    x: wp.array2d[float],
    gamma: wp.array[float],
    beta: wp.array[float],
    width: int,
    out: wp.array2d[float],
):
    i = wp.tid()
    mean = float(0.0)
    for k in range(width):
        mean += x[i, k]
    mean /= float(width)
    var = float(0.0)
    for k in range(width):
        d = x[i, k] - mean
        var += d * d
    inv_std = 1.0 / wp.sqrt(var / float(width) + _LN_EPS)
    for k in range(width):
        out[i, k] = ((x[i, k] - mean) * inv_std) * gamma[k] + beta[k]


@wp.kernel
def _layernorm_and_mean(
    x: wp.array2d[float],
    gamma: wp.array[float],
    beta: wp.array[float],
    width: int,
    inv_n: float,
    out: wp.array2d[float],
    global_mean: wp.array[float],
):
    i = wp.tid()
    mean = float(0.0)
    for k in range(width):
        mean += x[i, k]
    mean /= float(width)
    var = float(0.0)
    for k in range(width):
        d = x[i, k] - mean
        var += d * d
    inv_std = 1.0 / wp.sqrt(var / float(width) + _LN_EPS)
    for k in range(width):
        v = ((x[i, k] - mean) * inv_std) * gamma[k] + beta[k]
        out[i, k] = v
        wp.atomic_add(global_mean, k, v * inv_n)


@wp.kernel
def _neighbor_mean(
    x: wp.array2d[float],
    neighbors: wp.array[wp.int32],
    row_ptr: wp.array[wp.int32],
    num_verts: int,
    out: wp.array2d[float],
):
    i, j = wp.tid()
    if i >= num_verts:
        out[i, j] = 0.0
        return
    start = row_ptr[i]
    end = row_ptr[i + 1]
    cnt = end - start
    if cnt <= 0:
        out[i, j] = 0.0
        return
    acc = float(0.0)
    for ptr in range(start, end):
        acc += x[neighbors[ptr], j]
    out[i, j] = acc / float(cnt)


@wp.kernel
def _update_log_scale(
    global_mean: wp.array[float],
    ws0: wp.array2d[float],
    bs0: wp.array[float],
    ws2: wp.array2d[float],
    bs2: wp.array[float],
    width: int,
    log_scale: wp.array[float],
    tmp_s0: wp.array[float],
):
    for j in range(width):
        acc = bs0[j]
        for k in range(width):
            acc += ws0[j, k] * global_mean[k]
        tmp_s0[j] = _silu(acc)
    for c in range(3):
        acc = bs2[c]
        for k in range(width):
            acc += ws2[c, k] * tmp_s0[k]
        ctrl = 2.0 * wp.tanh(0.5 * acc) - 1.0
        log_scale[c] = wp.clamp(log_scale[c] + ctrl, _MIN_LOG_SCALE, _MAX_LOG_SCALE)


@wp.kernel
def _direction_out_and_step(
    d0: wp.array2d[float],
    wd2: wp.array2d[float],
    bd2: wp.array[float],
    log_scale: wp.array[float],
    pinned: wp.array[wp.int32],
    width: int,
    update_out: wp.array[wp.vec3],
):
    i = wp.tid()
    if pinned[i] != 0:
        update_out[i] = wp.vec3(0.0, 0.0, 0.0)
        return
    sx = wp.exp(log_scale[0])
    sy = wp.exp(log_scale[1])
    sz = wp.exp(log_scale[2])
    a0 = bd2[0]
    a1 = bd2[1]
    a2 = bd2[2]
    for k in range(width):
        v = d0[i, k]
        a0 += wd2[0, k] * v
        a1 += wd2[1, k] * v
        a2 += wd2[2, k] * v
    update_out[i] = wp.vec3(sx * wp.tanh(a0), sy * wp.tanh(a1), sz * wp.tanh(a2))


def build_mesh_graph_csr(edges_np: np.ndarray, num_verts: int) -> tuple[np.ndarray, np.ndarray]:
    edges_np = np.asarray(edges_np, dtype=np.int32).reshape(-1, 2)
    loops = np.arange(num_verts, dtype=np.int32)
    if len(edges_np):
        src = np.concatenate([edges_np[:, 0], edges_np[:, 1], loops])
        dst = np.concatenate([edges_np[:, 1], edges_np[:, 0], loops])
    else:
        src = loops
        dst = loops
    order = np.argsort(dst, kind="stable")
    neighbors = np.ascontiguousarray(src[order], dtype=np.int32)
    counts = np.bincount(dst, minlength=num_verts).astype(np.int32)
    row_ptr = np.empty(num_verts + 1, dtype=np.int32)
    row_ptr[0] = 0
    np.cumsum(counts, out=row_ptr[1:])
    return neighbors, row_ptr


class WarpLearnedOptimizer:
    """Pure-Warp GPU implementation of NeDO's LearnedOptimizer (width=96, depth=1) with CUDA Graph."""

    def __init__(
        self,
        edges_np: np.ndarray,
        pinned_np: np.ndarray,
        *,
        checkpoint_path: str | Path | None = None,
        device: str = "cuda:0",
    ):
        weights, cfg = load_nedo_checkpoint(checkpoint_path or DEFAULT_CHECKPOINT)
        net_cfg = cfg.get("network", {})
        self.width = int(net_cfg.get("width", 96))
        self.depth = int(net_cfg.get("depth", 1))
        self.initial_scale = float(net_cfg.get("initial_scale", 1e-4))
        if self.width != 96 or self.depth != 1:
            raise ValueError(f"Expected width=96, depth=1 checkpoint, got width={self.width}, depth={self.depth}")

        self.device = device
        pinned_i32 = np.asarray(pinned_np, dtype=np.int32)
        self.num_verts = len(pinned_i32)
        self.n_pad = ((self.num_verts + 31) // 32) * 32
        self.m_tiles = self.n_pad // 32
        self.free_count_x3 = float(max(1, int(np.sum(pinned_i32 == 0)) * 3))
        self.free_count_x3_wp = wp.full(1, self.free_count_x3, dtype=float, device=device)
        self.inv_n = 1.0 / float(self.num_verts)

        neighbors, row_ptr = build_mesh_graph_csr(edges_np, self.num_verts)
        self.pinned = wp.array(pinned_i32, dtype=wp.int32, device=device)
        self.neighbors = wp.array(neighbors, dtype=wp.int32, device=device)
        self.row_ptr = wp.array(row_ptr, dtype=wp.int32, device=device)

        def _w(name: str):
            return wp.array(weights[name], dtype=float, device=device)

        def _wt(name: str):
            return wp.array(np.ascontiguousarray(weights[name].T), dtype=float, device=device)

        self.w_enc0, self.b_enc0 = _w("input_encoder.0.weight"), _w("input_encoder.0.bias")
        self.wt_enc2, self.b_enc2 = _wt("input_encoder.2.weight"), _w("input_encoder.2.bias")
        self.g_n1, self.b_n1 = _w("blocks.0.norm1.weight"), _w("blocks.0.norm1.bias")
        self.wt_proj, self.b_proj = _wt("blocks.0.projection.weight"), _w("blocks.0.projection.bias")
        self.g_n2, self.b_n2 = _w("blocks.0.norm2.weight"), _w("blocks.0.norm2.bias")
        self.wt_mlp0, self.b_mlp0 = _wt("blocks.0.mlp.0.weight"), _w("blocks.0.mlp.0.bias")
        self.wt_mlp2, self.b_mlp2 = _wt("blocks.0.mlp.2.weight"), _w("blocks.0.mlp.2.bias")
        self.g_out, self.b_out = _w("output_norm.weight"), _w("output_norm.bias")
        self.wt_dir0, self.b_dir0 = _wt("direction_head.0.weight"), _w("direction_head.0.bias")
        self.w_dir2, self.b_dir2 = _w("direction_head.2.weight"), _w("direction_head.2.bias")
        self.w_sc0, self.b_sc0 = _w("scale_head.0.weight"), _w("scale_head.0.bias")
        self.w_sc2, self.b_sc2 = _w("scale_head.2.weight"), _w("scale_head.2.bias")

        n, npad, w = self.num_verts, self.n_pad, self.width
        self.raw_grad = wp.zeros(n, dtype=wp.vec3, device=device)
        self.last_grad = wp.zeros(n, dtype=wp.vec3, device=device)
        self.last_upd = wp.zeros(n, dtype=wp.vec3, device=device)
        self.log_scale = wp.full(3, math.log(self.initial_scale), dtype=float, device=device)

        self.peak = wp.zeros(1, dtype=float, device=device)
        self.sumsq = wp.zeros(1, dtype=float, device=device)
        self.global_mean = wp.zeros(w, dtype=float, device=device)
        self.tmp_s0 = wp.zeros(w, dtype=float, device=device)

        self.h0 = wp.zeros((npad, w), dtype=float, device=device)
        self.h1 = wp.zeros((npad, w), dtype=float, device=device)
        self.n1 = wp.zeros((npad, w), dtype=float, device=device)
        self.m1 = wp.zeros((npad, w), dtype=float, device=device)
        self.h2 = wp.zeros((npad, w), dtype=float, device=device)
        self.n2 = wp.zeros((npad, w), dtype=float, device=device)
        self.u_mlp = wp.zeros((npad, 4 * w), dtype=float, device=device)
        self.h3 = wp.zeros((npad, w), dtype=float, device=device)
        self.out_n = wp.zeros((npad, w), dtype=float, device=device)
        self.d0 = wp.zeros((npad, w), dtype=float, device=device)
        self.dummy_res = wp.zeros((1, 1), dtype=float, device=device)
        self._graph = None
        self._graph_ptrs = None

    def reset_history(self):
        self.last_grad.zero_()
        self.last_upd.zero_()
        self.log_scale.fill_(math.log(self.initial_scale))

    def set_pinned_mask(self, pinned_np: np.ndarray):
        """Update frozen/pinned vertex mask in place without recapturing CUDA Graph."""
        pinned_i32 = np.asarray(pinned_np, dtype=np.int32)
        if len(pinned_i32) != self.num_verts:
            raise ValueError(f"Expected pinned mask length {self.num_verts}, got {len(pinned_i32)}")
        self.pinned.assign(pinned_i32)
        self.free_count_x3 = float(max(1, int(np.sum(pinned_i32 == 0)) * 3))
        self.free_count_x3_wp.fill_(self.free_count_x3)

    def _launch_all(self, gradient_wp: wp.array, update_out_wp: wp.array):
        n, npad, w, mt, dev = self.num_verts, self.n_pad, self.width, self.m_tiles, self.device
        wp.launch(_reset_scalars, dim=w, inputs=[self.peak, self.sumsq, self.global_mean], device=dev)
        wp.launch(_mask_and_peak, dim=n, inputs=[gradient_wp, self.pinned, self.raw_grad, self.peak], device=dev)
        wp.launch(_accumulate_scaled_sq, dim=n, inputs=[self.raw_grad, self.peak, self.sumsq], device=dev)
        wp.launch(
            _enc_l1_silu, dim=(npad, w),
            inputs=[
                self.raw_grad, self.last_grad, self.last_upd, self.pinned,
                self.peak, self.sumsq, self.free_count_x3_wp, self.log_scale,
                self.w_enc0, self.b_enc0, n, self.h0,
            ],
            device=dev,
        )
        wp.launch_tiled(_tiled_matmul_k3, dim=(mt, 3), inputs=[self.h0, self.wt_enc2, self.h1], block_dim=128, device=dev)
        wp.launch(_bias_act_res_2d, dim=(npad, w), inputs=[self.h1, self.b_enc2, 0, self.dummy_res, 0, n], device=dev)

        wp.launch(_layernorm_2d, dim=n, inputs=[self.h1, self.g_n1, self.b_n1, w, self.n1], device=dev)
        wp.launch(_neighbor_mean, dim=(npad, w), inputs=[self.n1, self.neighbors, self.row_ptr, n, self.m1], device=dev)
        wp.launch_tiled(_tiled_matmul_k3, dim=(mt, 3), inputs=[self.m1, self.wt_proj, self.h2], block_dim=128, device=dev)
        wp.launch(_bias_act_res_2d, dim=(npad, w), inputs=[self.h2, self.b_proj, 0, self.h1, 1, n], device=dev)

        wp.launch(_layernorm_2d, dim=n, inputs=[self.h2, self.g_n2, self.b_n2, w, self.n2], device=dev)
        wp.launch_tiled(_tiled_matmul_k3, dim=(mt, 12), inputs=[self.n2, self.wt_mlp0, self.u_mlp], block_dim=128, device=dev)
        wp.launch(_bias_act_res_2d, dim=(npad, 4 * w), inputs=[self.u_mlp, self.b_mlp0, 2, self.dummy_res, 0, n], device=dev)

        wp.launch_tiled(_tiled_matmul_k3, dim=(mt, 3), inputs=[self.u_mlp, self.wt_mlp2, self.h3], block_dim=128, device=dev)
        wp.launch_tiled(_tiled_matmul_k3_add, dim=(mt, 3), inputs=[self.u_mlp, self.wt_mlp2, 96, self.h3], block_dim=128, device=dev)
        wp.launch_tiled(_tiled_matmul_k3_add, dim=(mt, 3), inputs=[self.u_mlp, self.wt_mlp2, 192, self.h3], block_dim=128, device=dev)
        wp.launch_tiled(_tiled_matmul_k3_add, dim=(mt, 3), inputs=[self.u_mlp, self.wt_mlp2, 288, self.h3], block_dim=128, device=dev)
        wp.launch(_bias_act_res_2d, dim=(npad, w), inputs=[self.h3, self.b_mlp2, 0, self.h2, 1, n], device=dev)

        wp.launch(_layernorm_and_mean, dim=n, inputs=[self.h3, self.g_out, self.b_out, w, self.inv_n, self.out_n, self.global_mean], device=dev)
        wp.launch_tiled(_tiled_matmul_k3, dim=(mt, 3), inputs=[self.out_n, self.wt_dir0, self.d0], block_dim=128, device=dev)
        wp.launch(_bias_act_res_2d, dim=(npad, w), inputs=[self.d0, self.b_dir0, 1, self.dummy_res, 0, n], device=dev)

        wp.launch(_update_log_scale, dim=1, inputs=[self.global_mean, self.w_sc0, self.b_sc0, self.w_sc2, self.b_sc2, w, self.log_scale, self.tmp_s0], device=dev)
        wp.launch(_direction_out_and_step, dim=n, inputs=[self.d0, self.w_dir2, self.b_dir2, self.log_scale, self.pinned, w, update_out_wp], device=dev)

    def capture_graph(self, gradient_wp: wp.array, update_out_wp: wp.array):
        """Pre-warm kernels and capture the entire 17-kernel forward pass into one CUDA Graph."""
        if not wp.get_device(self.device).is_cuda:
            return
        # Save state around warmup so history/log_scale stay untouched
        saved_ls = self.log_scale.numpy().copy()
        self._launch_all(gradient_wp, update_out_wp)
        wp.synchronize_device(self.device)
        with wp.ScopedCapture(device=self.device) as cap:
            self._launch_all(gradient_wp, update_out_wp)
        self._graph = cap.graph
        self._graph_ptrs = (gradient_wp.ptr, update_out_wp.ptr)
        self.log_scale.assign(saved_ls)
        wp.synchronize_device(self.device)

    def step_into(self, gradient_wp: wp.array, update_out_wp: wp.array):
        ptrs = (gradient_wp.ptr, update_out_wp.ptr)
        if self._graph is not None and self._graph_ptrs == ptrs:
            wp.capture_launch(self._graph)
        else:
            self._launch_all(gradient_wp, update_out_wp)
