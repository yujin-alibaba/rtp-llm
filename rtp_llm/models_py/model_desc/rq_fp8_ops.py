"""SM120 W8A8 producers for dense RQ. No mutable per-request buffers."""

import torch
import triton
import triton.language as tl


@triton.jit
def _produce(
    X,
    G,
    Q,
    S,
    K: tl.constexpr,
    KIND: tl.constexpr,
    EPS: tl.constexpr,
    MODE: tl.constexpr,
    B: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid // tl.cdiv(K, B)
    block = pid % tl.cdiv(K, B)
    col = block * B + tl.arange(0, B)
    mask = col < K
    offset = row * K + col
    if KIND == "silu":
        gate = tl.load(X + row * (2 * K) + col, mask, 0.0).to(tl.float32)
        up = tl.load(X + row * (2 * K) + K + col, mask, 0.0).to(tl.float32)
        v = gate * tl.sigmoid(gate) * up
    else:
        v = tl.load(X + offset, mask, 0.0).to(tl.float32)
        if KIND == "norm":
            gamma = tl.load(G + col, mask, 0.0).to(tl.float32)
            v = v * tl.rsqrt(tl.sum(v * v, axis=0) / K + EPS) * gamma
    # Match the BF16 producer boundary without materializing it in global memory.
    v = v.to(tl.bfloat16).to(tl.float32)
    if MODE == "static":
        scale = tl.load(S)
    else:
        scale = tl.maximum(tl.max(tl.abs(v), axis=0) / 448.0, 1.0e-9)
        tl.store(S + pid, scale)
    tl.store(Q + offset, tl.maximum(-448.0, tl.minimum(448.0, v / scale)), mask)


@triton.jit
def _group_mm(
    A,
    W,
    AS,
    WS,
    C,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    # Each 128-wide partial product needs its own activation scale.
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.full((BM, BN), 0.0, tl.float32)
    for i in range(K // 128):
        k = i * 128 + tl.arange(0, 128)
        a = tl.load(A + m[:, None] * K + k[None, :], m[:, None] < M, 0.0)
        w = tl.load(W + n[:, None] * K + k[None, :], n[:, None] < N, 0.0)
        scale = tl.load(AS + m * (K // 128) + i, m < M, 0.0)
        acc += tl.dot(a, tl.trans(w)) * scale[:, None]
    tl.store(
        C + m[:, None] * N + n[None, :],
        acc * tl.load(WS),
        (m[:, None] < M) & (n[None, :] < N),
    )


def _reference(x, gamma, kind, eps):
    t = x.float()
    if kind == "norm":
        t = t * torch.rsqrt(t.square().mean(-1, keepdim=True) + eps) * gamma.float()
    elif kind == "silu":
        gate, up = t.chunk(2, dim=-1)
        t = torch.nn.functional.silu(gate) * up
    return t


def _forward(x, w, ws, gamma, scale, kind, eps, mode):
    n, k = w.shape
    a = x.contiguous().view(-1, x.shape[-1])
    m = a.shape[0]
    if not m:
        return x.new_empty((*x.shape[:-1], n)), None
    q = torch.empty((m, k), device=x.device, dtype=torch.float8_e4m3fn)
    block = 128 if mode == "group" else triton.next_power_of_2(k)
    if mode == "static" and kind != "norm":
        block = min(block, 1024)
    if mode != "static":
        scale = torch.empty(
            (m, triton.cdiv(k, block)), device=x.device, dtype=torch.float32
        )
    with torch.cuda.device(x.device):
        _produce[(m * triton.cdiv(k, block),)](
            a,
            gamma,
            q,
            scale,
            k,
            kind,
            eps,
            mode,
            block,
            num_warps=1 if block == 128 else 4,
        )
        if mode == "group":
            y = x.new_empty((*x.shape[:-1], n))
            _group_mm[(triton.cdiv(m, 64), triton.cdiv(n, 64))](
                q, w, scale, ws, y, m, n, k, 64, 64, num_stages=3
            )
        else:
            y = torch._scaled_mm(q, w.T, scale, ws, out_dtype=torch.bfloat16)
            y = y.view(*x.shape[:-1], n)
    return y, scale


class _Projection(torch.autograd.Function):
    """Frozen FP8 weights and scales. Use clipped STE for X and norm parameters."""

    @staticmethod
    def forward(ctx, x, w, ws, gamma, scale, kind, eps, mode):
        y, scale = _forward(x, w, ws, gamma, scale, kind, eps, mode)
        ctx.save_for_backward(x, w, ws, gamma, scale)
        ctx.kind, ctx.eps, ctx.mode = kind, eps, mode
        return y

    @staticmethod
    def backward(ctx, dy):
        x, w, ws, gamma, scale = ctx.saved_tensors
        if not x.numel():
            return (
                torch.zeros_like(x),
                None,
                None,
                torch.zeros_like(gamma) if gamma is not None else None,
                None,
                None,
                None,
                None,
            )
        with torch.enable_grad():
            inp = x.detach().requires_grad_(True)
            g = gamma.detach().requires_grad_(True) if gamma is not None else None
            z = _reference(inp, g, ctx.kind, ctx.eps)
            # Only fixed scales can saturate. Dynamic amax is stop-gradient.
            active = (
                z.detach().reshape(-1, w.size(1)).abs() <= 448 * scale
                if ctx.mode == "static"
                else 1.0
            )
            dw = w.float() * ws.float().reshape(-1, 1)
            grad = (dy.float().reshape(-1, w.size(0)) @ dw) * active
            grads = torch.autograd.grad(
                z, (inp, g) if g is not None else (inp,), grad.reshape_as(z)
            )
        return (
            grads[0],
            None,
            None,
            grads[1] if g is not None else None,
            None,
            None,
            None,
            None,
        )


def project(x, w, ws, gamma, scale, kind, eps, mode):
    """Inference projection. W is a frozen contiguous [N,K] E4M3 buffer."""
    if (
        x.dtype != torch.bfloat16
        or x.ndim < 2
        or not x.is_cuda
        or x.size(-1) != w.size(1) * (2 if kind == "silu" else 1)
    ):
        raise ValueError("Invalid RQ FP8 input")
    if torch.is_grad_enabled() and (
        x.requires_grad or (gamma is not None and gamma.requires_grad)
    ):
        return _Projection.apply(x, w, ws, gamma, scale, kind, eps, mode)
    return _forward(x, w, ws, gamma, scale, kind, eps, mode)[0]
