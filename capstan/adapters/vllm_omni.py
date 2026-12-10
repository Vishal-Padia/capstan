import logging
import os

import capstan
from capstan.adapters import when_imported, wrap

logger = logging.getLogger("capstan")

# Hook vllm-omni's DiffusionModelRunner.load_model so any diffusion pipeline it loads (Qwen-Image, SD3.5, Flux,
# Wan 2.2, etc.) gets timed without hardcoding model classes. The scheduler is found on the pipeline instance.
RUNNER_MODULE = "vllm_omni.diffusion.worker.diffusion_model_runner"
RUNNER_CLASS = "DiffusionModelRunner"
TESTED_WITH = "verl-omni 81f3b65"

# (label, CUDA event) pairs for the request this process is generating; None outside a request.
_marks = None


def _mark(label):
    import torch

    event = torch.cuda.Event(enable_timing=True)
    event.record()
    _marks.append((label, event))


def _record(marks):
    labels = [label for label, _ in marks]
    if "diffuse_start" not in labels or "diffuse_end" not in labels:
        return
    marks[-1][1].synchronize()
    first, last = labels.index("diffuse_start"), labels.index("diffuse_end")
    events = [event for _, event in marks]
    capstan.record_phase("rollout/encode", events[0].elapsed_time(events[first]) / 1000)
    for before, (label, after) in zip(events[first : last - 1], marks[first + 1 : last], strict=True):
        capstan.record_phase(f"rollout/{label}_step", before.elapsed_time(after) / 1000)
    capstan.record_phase("rollout/decode", events[last].elapsed_time(events[-1]) / 1000)


def _forward(original):
    def forward(self, *args, **kwargs):
        global _marks
        scheduler = getattr(self, "scheduler", None)
        if scheduler is not None:
            wrap(type(scheduler), "step", _step)
        _marks = []
        _mark("start")
        try:
            return original(self, *args, **kwargs)
        finally:
            _mark("end")
            marks, _marks = _marks, None
            _record(marks)

    return forward


def _diffuse(original):
    def diffuse(self, *args, **kwargs):
        if _marks is not None:
            _mark("diffuse_start")
        result = original(self, *args, **kwargs)
        if _marks is not None:
            _mark("diffuse_end")
        return result

    return diffuse


# ODE and SDE steps run the same transformer forward; only the scheduler step adds noise and a log-prob.
def _step(original):
    def step(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        if _marks is not None:
            level = kwargs.get("noise_level", 0.0)
            noisy = bool((level > 0).any()) if hasattr(level, "any") else level > 0
            _mark("sde" if noisy else "ode")
        return result

    return step


# Step mode (step_execution=True) never calls forward: the engine calls these per request, and denoise_step once per
# batch. Events wait for post_decode, which copies to the CPU and so has already synchronised.
_pending = []


def _in_sde_window(state):
    window = getattr(state, "sde_window", None)
    if window is None:
        level = getattr(state, "noise_level", 0.0) or 0.0
        return bool((level > 0).any()) if hasattr(level, "any") else level > 0
    start, end = window
    return start <= state.step_index < end


def _timed(part):
    def make(original):
        def method(self, *args, **kwargs):
            if _marks is not None:
                return original(self, *args, **kwargs)
            import torch

            label = part
            if part == "step":
                states = kwargs.get("states") or ()
                label = "sde_step" if any(_in_sde_window(s) for s in states) else "ode_step"
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            if part == "step" and _profile_this_step():
                result = _profile(lambda: original(self, *args, **kwargs), label)
            else:
                result = original(self, *args, **kwargs)
            end.record()
            _pending.append((label, start, end))
            if part == "decode":
                end.synchronize()
                for name, a, b in _pending:
                    capstan.record_phase(f"rollout/{name}", a.elapsed_time(b) / 1000)
                _pending.clear()
            return result

        return method

    return make


_steps_seen = 0


def _profile_this_step():
    global _steps_seen
    _steps_seen += 1
    return str(_steps_seen) == os.environ.get("CAPSTAN_PROFILE_ROLLOUT")


# One batched denoise step under the profiler, by source line and by kernel name, written next to the phases.
def _profile(fn, label):
    import json

    from capstan.attribution import profile_by_line

    holder = []
    total, rows, cats, kernels = profile_by_line(lambda: holder.append(fn()))
    top = sorted(rows.items(), key=lambda kv: -kv[1][0])[:120]
    res = {
        "step": label,
        "kernel_ms": round(total, 3),
        "labelled_share": round(sum(cats.values()) / total, 4) if total else 0,
        "categories": {k: round(v / total, 4) for k, v in sorted(cats.items(), key=lambda x: -x[1])},
        "lines": [[src, op, cat, round(ms, 3), round(ms / total, 4), n] for (src, _, op, cat), (ms, n) in top],
        "kernels": [
            [name[:160], round(ms, 3), round(ms / total, 4), n]
            for name, (ms, n) in sorted(kernels.items(), key=lambda kv: -kv[1][0])[:80]
        ],
    }
    with open(os.path.join(os.environ["CAPSTAN_OUT"], f"rollout_kernels_{os.getpid()}.json"), "w") as f:
        json.dump(res, f, indent=1)
    logger.warning("capstan: profiled rollout %s step %s", label, _steps_seen)
    return holder[0]


def _patch_pipeline(pipeline):
    has_request = pipeline is not None and hasattr(pipeline, "forward") and hasattr(pipeline, "diffuse")
    has_step = pipeline is not None and hasattr(pipeline, "denoise_step")
    if not has_request and not has_step:
        # A profiler must not break training: record nothing, say why, and let capstan report flag the gap.
        name = f"{pipeline.__module__}.{pipeline.__qualname__}" if pipeline is not None else "None"
        message = "%s has neither diffuse nor denoise_step; rollout split not recorded (tested with %s)"
        logger.warning(message, name, TESTED_WITH)
        return
    if has_request:
        wrap(pipeline, "forward", _forward)
        wrap(pipeline, "diffuse", _diffuse)
    if has_step:
        # The scheduler update between batched forwards is not timed in step mode; it is elementwise and small.
        for name, part in [("prepare_encode", "encode"), ("denoise_step", "step"), ("post_decode", "decode")]:
            if hasattr(pipeline, name):
                wrap(pipeline, name, _timed(part))


def _optimize_vae(pipeline):
    mode = os.environ.get("CAPSTAN_FAST_VAE", "").strip().lower()
    if mode not in ("bf16", "bf16-compile"):
        return
    vae = getattr(pipeline, "vae", None)
    if vae is None:
        return
    import torch

    vae.to(dtype=torch.bfloat16)
    if mode == "bf16-compile" and hasattr(vae, "decode"):
        vae.decode = torch.compile(vae.decode)
    logger.info("capstan: enabled %s VAE decode on %s", mode, type(vae).__name__)


def _load_model(original):
    def load_model(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        pipeline = getattr(self, "pipeline", None)
        if os.environ.get("CAPSTAN_OUT"):
            _patch_pipeline(type(pipeline) if pipeline is not None else None)
        if pipeline is not None:
            _optimize_vae(pipeline)
        return result

    return load_model


def _patch_runner(module):
    runner = getattr(module, RUNNER_CLASS, None)
    if runner is None or not hasattr(runner, "load_model"):
        message = "%s.%s.load_model not found; rollout split not recorded (tested with %s)"
        logger.warning(message, RUNNER_MODULE, RUNNER_CLASS, TESTED_WITH)
        return
    wrap(runner, "load_model", _load_model)


# vLLM general plugin: vllm-omni loads it in every engine process, including the diffusion worker.
def register():
    if not os.environ.get("CAPSTAN_OUT") and not os.environ.get("CAPSTAN_FAST_VAE"):
        return
    when_imported(RUNNER_MODULE, _patch_runner)
