import contextlib
import re
import traceback
from collections import defaultdict

import torch
from torch.autograd import DeviceType
from torch.profiler import ProfilerActivity
from torch.utils._python_dispatch import TorchDispatchMode


def frame(frames):
    for path, line, code in reversed(frames):
        if "/torch/" not in path and not path.endswith(("elementwise.py", "attribution.py")):
            return f"{'/'.join(path.split('/')[-2:])}:{line} {(code or '').strip()[:90]}"
    return "unattributed"


def op_category(op):
    if "flash" in op or "attention" in op:
        return "attention"
    if op in ("mm", "addmm", "bmm", "baddbmm", "matmul", "linear"):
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


# Runs fn once under the profiler with every aten op labelled by its source line. Kernels launched outside the
# dispatcher (a direct Triton call) are unlabelled; the per-kernel table still counts them.
def profile_by_line(fn, backward=False):
    anomaly = torch.autograd.detect_anomaly(check_nan=False) if backward else contextlib.nullcontext()
    with torch.profiler.profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        with anomaly, Label():
            fn()
        torch.cuda.synchronize()
    # Each label range also shows up as a GPU-side event spanning its kernels; counting those alongside the kernels
    # doubled every total. Kernels are the GPU events without a label name; lines are the GPU-side label spans.
    gpu = [e for e in prof.events() if e.device_type == DeviceType.CUDA]
    kernels = defaultdict(lambda: [0.0, 0])
    rows = defaultdict(lambda: [0.0, 0])
    for e in gpu:
        if e.name.startswith("capstan|"):
            _, phase, op, src = e.name.split("|", 3)
            key = (src, phase, op, op_category(op))
        else:
            key = e.name
        table = rows if isinstance(key, tuple) else kernels
        table[key][0] += e.self_device_time_total / 1e3
        table[key][1] += 1
    total = sum(ms for ms, _ in kernels.values())
    cats = defaultdict(float)
    for (_, _, _, cat), (ms, _) in rows.items():
        cats[cat] += ms
    return total, rows, cats, kernels
