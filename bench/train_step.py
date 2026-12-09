import argparse
import json
from collections import defaultdict

import torch
from diffusers import QwenImageTransformer2DModel
from peft import LoraConfig

TARGETS = [
    "to_q",
    "to_k",
    "to_v",
    "to_out.0",
    "add_q_proj",
    "add_k_proj",
    "add_v_proj",
    "to_add_out",
    "img_mlp.net.0.proj",
    "img_mlp.net.2",
    "txt_mlp.net.0.proj",
    "txt_mlp.net.2",
]
H100_BF16_DENSE = 989e12


def inputs(traj, batch):
    d = torch.load(traj)
    n = d["all_latents"].shape[0]
    idx = torch.arange(batch) % n
    x = d["all_latents"][idx, 4].cuda().to(torch.bfloat16)
    t = d["all_timesteps"][idx, 4].cuda().float() / 1000
    out = []
    for prefix in ("", "negative_"):
        out.append(
            {
                "hidden_states": x,
                "timestep": t,
                "encoder_hidden_states": d[f"{prefix}prompt_embeds"][idx].cuda().to(torch.bfloat16),
                "encoder_hidden_states_mask": d[f"{prefix}prompt_embeds_mask"][idx].cuda(),
                "img_shapes": [[(1, 32, 32)]] * batch,
                "return_dict": False,
            }
        )
    return out


# Useful FLOPs of one CFG-pair training step with frozen base weights: forward plus input-gradient (2x forward),
# LoRA forward/backward ignored (<2%), checkpoint recompute not counted as useful.
def useful_flops(cfg, kw):
    dim = cfg.num_attention_heads * cfg.attention_head_dim
    img = kw[0]["hidden_states"].shape[0] * kw[0]["hidden_states"].shape[1]
    total = 0.0
    for k in kw:
        txt = int(k["encoder_hidden_states_mask"].sum())
        lens = k["encoder_hidden_states_mask"].sum(1) + k["hidden_states"].shape[1]
        dense = 2 * cfg.num_layers * 12 * dim * dim * (img + txt)
        attn = 4 * cfg.num_layers * dim * float((lens.double() ** 2).sum())
        total += dense + attn
    return 2 * total


def step(model, kw, cfg_scale=4.0):
    pos = model(**kw[0])[0]
    neg = model(**kw[1])[0]
    comb = neg + cfg_scale * (pos - neg)
    pred = comb * (pos.norm(dim=-1, keepdim=True) / comb.norm(dim=-1, keepdim=True))
    pred.float().pow(2).mean().backward()


def category(name):
    n = name.lower()
    if "flash" in n or "fmha" in n or "attention" in n:
        return "attention"
    if "gemm" in n or "cutlass" in n or "sm90_xmma" in n or "nvjet" in n or "cublas" in n:
        return "gemm"
    if "memcpy" in n or "memset" in n:
        return "memcpy"
    if "norm" in n:
        return "norm"
    return "elementwise/other"


def build(path, lora, compile, backend):
    model = QwenImageTransformer2DModel.from_pretrained(path, subfolder="transformer", torch_dtype=torch.bfloat16)
    model.requires_grad_(False)
    model.add_adapter(LoraConfig(r=64, lora_alpha=128, target_modules=TARGETS, init_lora_weights="gaussian"))
    # verl-omni's FSDP mixed precision computes LoRA in bf16; PEFT alone would upcast the adapters to fp32.
    model = model.to(torch.bfloat16).cuda().train()
    if lora == "addmm":
        from peft.tuners.lora.layer import Linear

        # Gaussian init leaves B at zero, which would hide a wrong LoRA path; check against PEFT with B nonzero.
        layer = next(m for m in model.modules() if isinstance(m, Linear))
        torch.nn.init.normal_(layer.lora_B["default"].weight, std=0.02)
        x = torch.randn(2, 77, layer.in_features, device="cuda", dtype=torch.bfloat16)
        from capstan.adapters import wrap
        from capstan.adapters.verl_omni import _addmm_lora

        def no_fallback(*args, **kwargs):
            raise AssertionError("addmm LoRA fell back to PEFT")

        with torch.no_grad():
            ref = layer(x)
            torch.testing.assert_close(_addmm_lora(no_fallback)(layer, x), ref, rtol=2e-2, atol=2e-2)
            wrap(Linear, "forward", _addmm_lora)
        print("addmm LoRA matches PEFT")
    if compile:
        for block in model.transformer_blocks:
            block.compile()
    model.set_attention_backend(backend)
    return model


def main():
    p = argparse.ArgumentParser(description="One trainer update micro-step of Qwen-Image LoRA, timed and profiled.")
    p.add_argument("--model", required=True)
    p.add_argument("--traj", required=True)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--backend", default="_flash_3_varlen_hub")
    p.add_argument("--no-ckpt", action="store_true")
    p.add_argument("--lora", choices=["peft", "addmm"], default="peft")
    p.add_argument("--compile", action="store_true", help="torch.compile each transformer block")
    p.add_argument("--qknorm", action="store_true", help="fused QK RMSNorm + RoPE kernel")
    p.add_argument("--iters", type=int, default=5)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    if a.qknorm:
        from capstan.qk_norm_rope import install

        install()
    model = build(a.model, a.lora, a.compile, a.backend)
    if not a.no_ckpt:
        model.enable_gradient_checkpointing()
    kw = inputs(a.traj, a.batch)

    for _ in range(2):
        step(model, kw)
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(a.iters):
        step(model, kw)
    end.record()
    torch.cuda.synchronize()
    sec = start.elapsed_time(end) / 1000 / a.iters

    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        step(model, kw)
        torch.cuda.synchronize()
    kernels = defaultdict(float)
    for e in prof.key_averages():
        if e.device_type == torch.autograd.DeviceType.CUDA:
            kernels[e.key] += e.self_device_time_total / 1e6
    gpu = sum(kernels.values())
    cats = defaultdict(float)
    for k, v in kernels.items():
        cats[category(k)] += v

    flops = useful_flops(model.config, kw)
    res = {
        "batch": a.batch,
        "backend": a.backend,
        "ckpt": not a.no_ckpt,
        "lora": a.lora,
        "compile": a.compile,
        "qknorm": a.qknorm,
        "sec_per_step": sec,
        "useful_tflops": flops / sec / 1e12,
        "useful_mfu": flops / sec / H100_BF16_DENSE,
        "profiled_gpu_sec": gpu,
        "peak_mem_gb": torch.cuda.max_memory_allocated() / 2**30,
        "categories": {k: [round(v, 4), round(v / gpu, 4)] for k, v in sorted(cats.items(), key=lambda x: -x[1])},
        "top_kernels": [
            [k[:120], round(v, 4), round(v / gpu, 4), category(k)]
            for k, v in sorted(kernels.items(), key=lambda x: -x[1])[:30]
        ],
    }
    print(json.dumps(res, indent=1))
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
