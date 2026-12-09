import argparse
import importlib
import json
import re
import traceback
from collections import defaultdict

import diffusers
import torch
from torch.autograd import DeviceType
from torch.profiler import ProfilerActivity
from torch.utils._python_dispatch import TorchDispatchMode
from train_step import build, inputs

BLOCKS = (0, 30, 59)
OUTS = ("encoder_hidden_states", "hidden_states")


def detached(x):
    if isinstance(x, torch.Tensor):
        return x.detach().clone()
    if isinstance(x, (tuple, list)):
        return type(x)(detached(v) for v in x)
    if isinstance(x, dict):
        return {k: detached(v) for k, v in x.items()}
    return x


def capture(model, kw):
    saved = {}

    def hook(i):
        def pre(module, args, kwargs):
            saved[i] = (detached(args), detached(kwargs))

        return pre

    handles = [model.transformer_blocks[i].register_forward_pre_hook(hook(i), with_kwargs=True) for i in BLOCKS]
    with torch.no_grad():
        model(**kw)
    for h in handles:
        h.remove()
    return saved


def run_block(block, args, kwargs, seeds):
    kwargs = dict(kwargs)
    for name in ("hidden_states", "encoder_hidden_states"):
        kwargs[name] = kwargs[name].detach().requires_grad_(True)
    block.zero_grad(set_to_none=True)
    outs = block(*args, **kwargs)
    torch.autograd.backward(outs, seeds)
    params = {n: p.grad for n, p in block.named_parameters() if p.grad is not None}
    return {
        "out.encoder_hidden_states": outs[0].detach(),
        "out.hidden_states": outs[1].detach(),
        "grad.hidden_states": kwargs["hidden_states"].grad,
        "grad.encoder_hidden_states": kwargs["encoder_hidden_states"].grad,
        **{f"grad.{n}": g for n, g in params.items()},
    }


def diff(ref, new):
    res = {}
    for k, r in ref.items():
        n = new[k]
        bad = r != n
        res[k] = [int(bad.sum()), float((r.float() - n.float()).abs().max())]
    return res


def block_ms(block, args, kwargs, seeds, iters=10):
    run_block(block, args, kwargs, seeds)
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        run_block(block, args, kwargs, seeds)
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def frame(frames):
    for path, line, code in reversed(frames):
        if "/torch/" not in path and not path.endswith("elementwise.py"):
            return f"{'/'.join(path.split('/')[-2:])}:{line} {(code or '').strip()[:90]}"
    return "unattributed"


def op_category(op):
    if "flash" in op or "attention" in op:
        return "attention"
    if op in ("mm", "addmm", "bmm", "baddbmm"):
        return "gemm"
    if op in ("copy_", "_to_copy", "clone", "cat", "_unsafe_view", "contiguous"):
        return "copy"
    if "norm" in op:
        return "norm"
    return "elementwise"


# Labels every aten op with the source line that issued it, as a profiler range. Backward ops have no Python
# stack of their own, so they take the forward traceback anomaly mode stores on the autograd node running them.
class Label(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        node = torch._C._current_autograd_node()
        if node is not None:
            tb = node.metadata.get("traceback_", [])
            frames = [
                (m[0], int(m[1]), m[2]) for m in re.findall(r'File "(.+?)", line (\d+), in .+?\n\s*(.*)', "".join(tb))
            ]
            phase = "bwd"
        else:
            frames = [(f.filename, f.lineno, f.line) for f in traceback.extract_stack()]
            phase = "fwd"
        op = func._overloadpacket.__name__
        with torch.profiler.record_function(f"capstan|{phase}|{op}|{frame(frames)}"):
            return func(*args, **(kwargs or {}))


def attribute(block, args, kwargs, seeds):
    with torch.profiler.profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        with torch.autograd.detect_anomaly(check_nan=False), Label():
            run_block(block, args, kwargs, seeds)
        torch.cuda.synchronize()
    total = sum(e.self_device_time_total for e in prof.events() if e.device_type == DeviceType.CUDA) / 1e3
    rows = defaultdict(lambda: [0.0, 0])
    for e in prof.events():
        if e.name.startswith("capstan|"):
            _, phase, op, src = e.name.split("|", 3)
            rows[(src, phase, op, op_category(op))][0] += e.device_time_total / 1e3
            rows[(src, phase, op, op_category(op))][1] += 1
    cats = defaultdict(float)
    for (_, _, _, cat), (ms, _) in rows.items():
        cats[cat] += ms
    return total, rows, cats


def main():
    p = argparse.ArgumentParser(
        description="Attribute Qwen-Image block kernels to source lines; check a patch is bit-exact."
    )
    p.add_argument("--model", required=True)
    p.add_argument("--traj", required=True)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lora", choices=["peft", "addmm"], default="addmm")
    p.add_argument("--patch", action="append", default=[], help="module:function that patches the block, returns undo")
    p.add_argument(
        "--selftest", action="store_true", help="also check the harness passes a same-math patch and fails fp32"
    )
    p.add_argument("--out", required=True)
    a = p.parse_args()
    if a.selftest:
        a.patch += ["selftest_patches:same", "selftest_patches:fp32_modulate"]

    model = build(a.model, a.lora, False, "_flash_3_varlen_hub")
    saved = capture(model, inputs(a.traj, a.batch)[0])
    torch.manual_seed(0)
    seeds = {
        i: [torch.randn(kw[n].shape, device="cuda", dtype=torch.bfloat16) * 1e-3 for n in OUTS]
        for i, (_, kw) in saved.items()
    }
    res = {"diffusers": diffusers.__version__, "torch": torch.__version__, "batch": a.batch, "blocks": {}}

    for i, (args, kwargs) in saved.items():
        block = model.transformer_blocks[i]
        for _ in range(2):
            run_block(block, args, kwargs, seeds[i])
        eager_ms = block_ms(block, args, kwargs, seeds[i])
        total, rows, cats = attribute(block, args, kwargs, seeds[i])
        labelled = sum(cats.values())
        res["blocks"][i] = {
            "gpu_ms": round(total, 3),
            "eager_ms": round(eager_ms, 3),
            "labelled_share": round(labelled / total, 4),
            "categories": {k: [round(v, 3), round(v / total, 4)] for k, v in sorted(cats.items(), key=lambda x: -x[1])},
            "lines": [
                [*k, round(v[0], 3), round(v[0] / total, 4), v[1]]
                for k, v in sorted(rows.items(), key=lambda kv: -kv[1][0])[:80]
            ],
        }

    # FA3's backward accumulates dq with atomics, so it never reproduces bit for bit; the check runs attention
    # through the deterministic math backend instead, and a patch must then match eager exactly.
    model.set_attention_backend("_native_math")
    refs = {}
    for i, (args, kwargs) in saved.items():
        refs[i] = run_block(model.transformer_blocks[i], args, kwargs, seeds[i])
        rerun = diff(refs[i], run_block(model.transformer_blocks[i], args, kwargs, seeds[i]))
        res["blocks"][i]["eager_rerun_mismatch"] = {k: v for k, v in rerun.items() if v[0]}
    for name in a.patch:
        module, fn = name.split(":")
        undo = getattr(importlib.import_module(module), fn)()
        res.setdefault("patches", {})[name] = {}
        for i, (args, kwargs) in saved.items():
            d = diff(refs[i], run_block(model.transformer_blocks[i], args, kwargs, seeds[i]))
            res["patches"][name][i] = {k: v for k, v in d.items() if v[0]}
        model.set_attention_backend("_flash_3_varlen_hub")
        res.setdefault("patch_ms", {})[name] = {
            i: round(block_ms(model.transformer_blocks[i], args, kwargs, seeds[i]), 3)
            for i, (args, kwargs) in saved.items()
        }
        model.set_attention_backend("_native_math")
        undo()

    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    for i, b in res["blocks"].items():
        print(f"\nblock {i}: {b['gpu_ms']} ms GPU fwd+bwd, {b['labelled_share']:.1%} labelled")
        print(f"eager rerun mismatch: {b['eager_rerun_mismatch']}")
        print(json.dumps(b["categories"]))
        for line in b["lines"][:40]:
            print(f"{line[5]:7.2%} {line[4]:8.3f} ms x{line[6]:<4}", *line[1:4], line[0])
    for name, blocks in res.get("patches", {}).items():
        ms = {i: f"{res['blocks'][i]['eager_ms']} -> {t} ms" for i, t in res["patch_ms"][name].items()}
        print(f"\npatch {name}: {'bit-exact' if not any(blocks.values()) else 'MISMATCH'}, block fwd+bwd {ms}")
        for i, m in blocks.items():
            for k, v in list(m.items())[:5]:
                print(f"  block {i} {k}: {v[0]} elements differ, max abs {v[1]}")
    if a.selftest:
        assert not any(b["eager_rerun_mismatch"] for b in res["blocks"].values()), "eager is not deterministic"
        assert not any(res["patches"]["selftest_patches:same"].values()), "same-math patch flagged"
        assert all(res["patches"]["selftest_patches:fp32_modulate"].values()), "fp32 modulate not caught"
        print("selftest passed: eager reruns match, same-math patch is bit-exact, fp32 modulate is caught")


if __name__ == "__main__":
    main()
