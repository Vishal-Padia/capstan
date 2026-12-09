import torch
import triton
import triton.language as tl
from diffusers.models.attention_dispatch import dispatch_attention_fn
from diffusers.models.transformers import transformer_qwenimage as qwen
from triton.language.extra import libdevice

D = 128
ROWS = 16


# Eager's mean over the last dim is a CUDA reduce whose add order sets the last bit. RED picks the order that
# reproduces it, found at first use by comparing against torch (see _calibrate). Bit 0: each of 32 threads sums
# its 4 values in order, either 4 adjacent ones or 4 that are 32 apart. Bit 1: the 32 thread sums combine as a
# tree of adjacent pairs, or by folding the upper half onto the lower. RED 4: one tree of adjacent pairs over 128.
@triton.jit
def _pairs(t, R: tl.constexpr, N: tl.constexpr):
    a, b = tl.split(tl.reshape(t, [R, N // 2, 2]))
    return libdevice.add_rn(a, b)


@triton.jit
def _halves(t, R: tl.constexpr, N: tl.constexpr):
    a, b = tl.split(tl.permute(tl.reshape(t, [R, 2, N // 2]), (0, 2, 1)))
    return libdevice.add_rn(a, b)


@triton.jit
def _rowsum(x, R: tl.constexpr, RED: tl.constexpr):
    if RED == 4:
        t = _pairs(_pairs(x, R, 128), R, 64)
        t = _pairs(_pairs(_pairs(_pairs(_pairs(t, R, 32), R, 16), R, 8), R, 4), R, 2)
    else:
        if RED % 2 == 0:
            q = tl.reshape(x, [R, 32, 2, 2])
        else:
            q = tl.reshape(tl.permute(tl.reshape(x, [R, 4, 32]), (0, 2, 1)), [R, 32, 2, 2])
        even, odd = tl.split(q)
        x0, x2 = tl.split(even)
        x1, x3 = tl.split(odd)
        t = libdevice.add_rn(libdevice.add_rn(libdevice.add_rn(x0, x1), x2), x3)
        if RED // 2 == 0:
            t = _pairs(_pairs(_pairs(_pairs(_pairs(t, R, 32), R, 16), R, 8), R, 4), R, 2)
        else:
            t = _halves(_halves(_halves(_halves(_halves(t, R, 32), R, 16), R, 8), R, 4), R, 2)
    return tl.reshape(t, [R])


# c10::complex multiply is (ac - bd) + (ad + bc)i, and nvcc may contract either product into an fma. Which one it
# did is also picked at first use: 0 no fma, 1 fma on the first product, 2 fma on the second.
@triton.jit
def _cmul(a, b, c, d, CRE: tl.constexpr, CIM: tl.constexpr):
    if CRE == 0:
        re = libdevice.sub_rn(libdevice.mul_rn(a, c), libdevice.mul_rn(b, d))
    elif CRE == 1:
        re = libdevice.fma_rn(a, c, -libdevice.mul_rn(b, d))
    else:
        re = libdevice.fma_rn(-b, d, libdevice.mul_rn(a, c))
    if CIM == 0:
        im = libdevice.add_rn(libdevice.mul_rn(a, d), libdevice.mul_rn(b, c))
    elif CIM == 1:
        im = libdevice.fma_rn(a, d, libdevice.mul_rn(b, c))
    else:
        im = libdevice.fma_rn(b, c, libdevice.mul_rn(a, d))
    return re, im


@triton.jit
def _rows(N, S, H, R: tl.constexpr):
    rows = tl.program_id(0) * R + tl.arange(0, R)
    cols = tl.arange(0, 128)
    mask = rows[:, None] < N
    offs = rows[:, None] * 128 + cols[None, :]
    foffs = ((rows // H) % S)[:, None] * 128 + tl.arange(0, 64)[None, :] * 2
    return rows, cols, mask, offs, foffs


@triton.jit
def _bf16(x):
    return x.to(tl.bfloat16).to(tl.float32)


# Every step is one eager op, rounded where eager rounds: the fp32 casts, pow, mean, + eps, rsqrt, x * r,
# the cast back to bf16, * weight in bf16, then RoPE in fp32 on the complex pairs and the cast to bf16.
@triton.jit
def _fwd(q, w, f, out, r_out, N, S, H, eps, R: tl.constexpr, RED: tl.constexpr, CRE: tl.constexpr, CIM: tl.constexpr):
    rows, cols, mask, offs, foffs = _rows(N, S, H, R)
    x = tl.load(q + offs, mask=mask, other=0.0).to(tl.float32)
    s = _rowsum(libdevice.mul_rn(x, x), R, RED)
    r = libdevice.rsqrt(libdevice.add_rn(libdevice.mul_rn(s, 0.0078125), eps))
    h = _bf16(libdevice.mul_rn(x, r[:, None]))
    h = _bf16(libdevice.mul_rn(h, tl.load(w + cols).to(tl.float32)[None, :]))
    a, b = tl.split(tl.reshape(h, [R, 64, 2]))
    re, im = _cmul(a, b, tl.load(f + foffs), tl.load(f + foffs + 1), CRE, CIM)
    tl.store(out + offs, tl.reshape(tl.join(re, im), [R, 128]).to(tl.bfloat16), mask=mask)
    tl.store(r_out + rows, r, mask=rows < N)


# Autograd's backward of the same op chain, step for step: grad of the bf16 cast, complex mul by conj(freqs),
# * weight, then the two grads reaching q (through x * r and through pow/mean/rsqrt), each cast to bf16 as autograd
# does before it adds them.
@triton.jit
def _bwd(go, q, w, f, r_in, dq, N, S, H, R: tl.constexpr, RED: tl.constexpr, CRE: tl.constexpr, CIM: tl.constexpr):
    rows, cols, mask, offs, foffs = _rows(N, S, H, R)
    g = tl.load(go + offs, mask=mask, other=0.0).to(tl.float32)
    a, b = tl.split(tl.reshape(g, [R, 64, 2]))
    re, im = _cmul(a, b, tl.load(f + foffs), -tl.load(f + foffs + 1), CRE, CIM)
    dh = _bf16(tl.reshape(tl.join(re, im), [R, 128]))
    dh = _bf16(libdevice.mul_rn(dh, tl.load(w + cols).to(tl.float32)[None, :]))
    x = tl.load(q + offs, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(r_in + rows, mask=rows < N, other=1.0)
    through_mul = _bf16(libdevice.mul_rn(dh, r[:, None]))
    dr = _rowsum(libdevice.mul_rn(dh, x), R, RED)
    dv = libdevice.mul_rn(libdevice.mul_rn(-0.5, dr), libdevice.mul_rn(libdevice.mul_rn(r, r), r))
    through_var = _bf16(libdevice.mul_rn(libdevice.mul_rn(dv, 0.0078125)[:, None], libdevice.mul_rn(2.0, x)))
    tl.store(dq + offs, libdevice.add_rn(through_mul, through_var).to(tl.bfloat16), mask=mask)


# Measured by _calibrate on torch 2.14.0+cu130, H100. They describe how that PyTorch build was compiled, so a
# different build needs `python -m capstan.qk_norm_rope` to confirm them. Calibrating at runtime instead would
# run on the first call, inside a checkpointed forward, and break the checkpoint's saved-tensor count.
VARIANTS = {"RED": 2, "CRE": 1, "CIM": 1}


def _grid(x):
    return (triton.cdiv(x.numel() // D, ROWS),)


class _QKNormRope(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, freqs, eps):
        out = torch.empty_like(x)
        r = torch.empty(x.shape[:-1], device=x.device, dtype=torch.float32)
        _, S, H, _ = x.shape
        _fwd[_grid(x)](x, weight, freqs, out, r, x.numel() // D, S, H, eps, R=ROWS, num_warps=4, **VARIANTS)
        ctx.save_for_backward(x, weight, freqs, r)
        return out

    @staticmethod
    def backward(ctx, grad):
        x, weight, freqs, r = ctx.saved_tensors
        dq = torch.empty_like(x)
        _, S, H, _ = x.shape
        n = x.numel() // D
        _bwd[_grid(x)](grad.contiguous(), x, weight, freqs, r, dq, n, S, H, R=ROWS, num_warps=4, **VARIANTS)
        return dq, None, None, None


def qk_norm_rope(x, norm, freqs):
    return _QKNormRope.apply(x.contiguous(), norm.weight, torch.view_as_real(freqs).contiguous(), float(norm.eps))


@torch.no_grad()
def _calibrate():
    g = torch.Generator(device="cuda").manual_seed(0)
    S, H = 256, 8
    x = torch.randn(4, S, H, D, device="cuda", generator=g)
    x = (x * torch.logspace(-2, 2, S, device="cuda")[None, :, None, None]).bfloat16()
    freqs = torch.polar(torch.ones(S, D // 2, device="cuda"), torch.rand(S, D // 2, device="cuda", generator=g) * 100)
    norm = qwen.RMSNorm(D, eps=1e-6).cuda().bfloat16()
    norm.weight.data = torch.rand(D, device="cuda", generator=g).bfloat16() + 0.5
    want_r = torch.rsqrt(x.float().pow(2).mean(-1) + norm.eps)
    want = qwen.apply_rotary_emb_qwen(norm(x), freqs, use_real=False)
    fr = torch.view_as_real(freqs).contiguous()

    def run(red, cre, cim):
        out, r = torch.empty_like(x), torch.empty(x.shape[:-1], device="cuda")
        _fwd[_grid(x)](
            x, norm.weight, fr, out, r, x.numel() // D, S, H, norm.eps, R=ROWS, num_warps=4, RED=red, CRE=cre, CIM=cim
        )
        return out, r

    red = next((v for v in range(5) if torch.equal(run(v, 0, 0)[1], want_r)), None)
    if red is None:
        raise RuntimeError("no reduction order reproduces eager's RMSNorm rsqrt(mean) bit for bit")
    for cre in range(3):
        for cim in range(3):
            if torch.equal(run(red, cre, cim)[0], want):
                return {"RED": red, "CRE": cre, "CIM": cim}
    raise RuntimeError(f"reduction order {red} matches, but no complex multiply reproduces eager RoPE bit for bit")


def _supported(attn, rope, *xs):
    norms = (attn.norm_q, attn.norm_k, attn.norm_added_q, attn.norm_added_k)
    return (
        rope is not None
        and all(isinstance(n, qwen.RMSNorm) and n.weight is not None and not n.weight.requires_grad for n in norms)
        and all(n.weight.dtype == torch.bfloat16 for n in norms)
        and attn.inner_dim // attn.heads == D
        and all(x.dtype == torch.bfloat16 for x in xs)
        and all(f.dtype == torch.complex64 for f in rope)
    )


_paths = set()


# A fallback is silent otherwise, and an unused kernel would pass the bit-exact check trivially.
def _path(name):
    if name not in _paths and not torch.compiler.is_compiling():
        _paths.add(name)
        print(f"capstan: qk_norm_rope path: {name}", flush=True)


# diffusers' QwenDoubleStreamAttnProcessor2_0.__call__ (0.43.0) with each QK RMSNorm and the RoPE after it
# replaced by one fused call.
def _make_call(original):
    def call(
        self,
        attn,
        hidden_states,
        encoder_hidden_states=None,
        encoder_hidden_states_mask=None,
        attention_mask=None,
        image_rotary_emb=None,
    ):
        if (
            encoder_hidden_states is None
            or attention_mask is not None
            or not _supported(attn, image_rotary_emb, hidden_states, encoder_hidden_states)
        ):
            _path("eager")
            return original(
                self,
                attn,
                hidden_states,
                encoder_hidden_states,
                encoder_hidden_states_mask,
                attention_mask,
                image_rotary_emb,
            )
        _path("fused")
        if encoder_hidden_states_mask is not None:
            image_mask = torch.ones(hidden_states.shape[:2], dtype=torch.bool, device=hidden_states.device)
            attention_mask = torch.cat([encoder_hidden_states_mask, image_mask], dim=1)[:, None, None, :]
        seq_txt = encoder_hidden_states.shape[1]
        head_dim = attn.inner_dim // attn.heads
        img_freqs, txt_freqs = image_rotary_emb

        def heads(linear, x):
            return linear(x).unflatten(-1, (-1, head_dim))

        img_query = qk_norm_rope(heads(attn.to_q, hidden_states), attn.norm_q, img_freqs)
        img_key = qk_norm_rope(heads(attn.to_k, hidden_states), attn.norm_k, img_freqs)
        img_value = heads(attn.to_v, hidden_states)
        txt_query = qk_norm_rope(heads(attn.add_q_proj, encoder_hidden_states), attn.norm_added_q, txt_freqs)
        txt_key = qk_norm_rope(heads(attn.add_k_proj, encoder_hidden_states), attn.norm_added_k, txt_freqs)
        txt_value = heads(attn.add_v_proj, encoder_hidden_states)

        joint_query = torch.cat([txt_query, img_query], dim=1)
        joint = dispatch_attention_fn(
            joint_query,
            torch.cat([txt_key, img_key], dim=1),
            torch.cat([txt_value, img_value], dim=1),
            attn_mask=attention_mask,
            dropout_p=0.0,
            is_causal=False,
            backend=self._attention_backend,
            parallel_config=self._parallel_config,
        )
        joint = joint.flatten(2, 3).to(joint_query.dtype)
        img = attn.to_out[0](joint[:, seq_txt:, :].contiguous())
        if len(attn.to_out) > 1:
            img = attn.to_out[1](img)
        return img, attn.to_add_out(joint[:, :seq_txt, :].contiguous())

    return call


def install():
    cls = qwen.QwenDoubleStreamAttnProcessor2_0
    original = cls.__call__
    cls.__call__ = _make_call(original)

    def undo():
        cls.__call__ = original

    return undo


if __name__ == "__main__":
    found = _calibrate()
    assert found == VARIANTS, f"this PyTorch build needs VARIANTS = {found}"
    print(f"qk_norm_rope variants confirmed: {found}")
