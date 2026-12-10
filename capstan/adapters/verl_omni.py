import json
import os
import runpy
import sys

import capstan
from capstan.adapters import when_imported, wrap

TRAINER_MODULE = "verl_omni.trainer.main_diffusion"
TRAINER_V1_MODULE = "verl_omni.trainer.main_diffusion_v1"

PHASES = {
    "timing_s/step": "step",
    "timing_s/gen": "rollout",
    "timing_s/reward": "reward",
    "timing_s/old_log_prob": "recompute",
    "timing_s/update_actor": "update",
    "timing_s/update_weights": "sync",
}

# The drift hook runs before verl-omni logs the step, so log-probs wait here until Tracking.log gives the step number.
_pending = []


def _log(original):
    def log(self, data, step, *args, **kwargs):
        for arrays in _pending:
            capstan.record_logprobs(step=step, **arrays)
        _pending.clear()
        for key, phase in PHASES.items():
            if key in data:
                capstan.record_phase(phase, data[key], step)
        # Everything verl-omni logs, kept to cross-check against its own rollout_corr/* drift metrics.
        with open(capstan._out() / "verl_omni_metrics.jsonl", "a") as f:
            f.write(json.dumps({"step": step, **data}, default=float) + "\n")
        return original(self, data, step, *args, **kwargs)

    return log


# Called once per training step with the trainer recompute and the rollout log-probs of the same batch.
def _corr_metrics(original):
    def compute(log_prob, rollout_log_prob, timesteps=None):
        arrays = {"rollout": capstan._numpy(rollout_log_prob), "trainer": capstan._numpy(log_prob)}
        if timesteps is not None:
            arrays["timesteps"] = capstan._numpy(timesteps)
        _pending.append(arrays)
        return original(log_prob, rollout_log_prob, timesteps=timesteps)

    return compute


# Unsloth-style LoRA forward: addmm accumulates the scaled low-rank product into the base GEMM's output in its
# epilogue, instead of PEFT's separate scale and add kernels over the full activation. Anything this does not cover
# (merged or disabled adapters, several adapters, dropout, DoRA, LoRA bias, mixed dtypes) takes PEFT's own path.
_lora_paths_logged = set()


# Eager only: a print inside a region torch.compile traces would split the compiled graph.
def _lora_path(path):
    import torch

    if not torch.compiler.is_compiling() and path not in _lora_paths_logged:
        _lora_paths_logged.add(path)
        print(f"capstan: LoRA forward path: {path}", flush=True)


def _addmm_lora(original):
    def fallback(self, x, *args, **kwargs):
        _lora_path("peft")
        return original(self, x, *args, **kwargs)

    def forward(self, x, *args, **kwargs):
        import torch

        active = self.active_adapters
        if self.disable_adapters or self.merged or args or kwargs or len(active) != 1:
            return fallback(self, x, *args, **kwargs)
        name = active[0]
        if (
            name not in self.lora_A
            or self.use_dora.get(name)
            or getattr(self, "lora_bias", {}).get(name)
            or not isinstance(self.lora_dropout[name], torch.nn.Identity)
        ):
            return fallback(self, x, *args, **kwargs)
        # FSDP1 (verl's LoRA wrap policy) makes each LoRA linear its own unit, whose weight is gathered only by that
        # module's own forward; reading .weight here would see an empty shard. FSDP2 shards whole blocks instead.
        from torch.distributed.fsdp import FullyShardedDataParallel

        if isinstance(self.lora_A[name], FullyShardedDataParallel) or isinstance(
            self.lora_B[name], FullyShardedDataParallel
        ):
            return fallback(self, x, *args, **kwargs)
        a, b = self.lora_A[name].weight, self.lora_B[name].weight
        if not (x.dtype == a.dtype == b.dtype == self.base_layer.weight.dtype):
            return fallback(self, x, *args, **kwargs)
        _lora_path("addmm")
        out = self.base_layer(x)
        xa = torch.nn.functional.linear(x, a).reshape(-1, a.shape[0])
        flat = out.reshape(-1, out.shape[-1])
        return torch.addmm(flat, xa, b.t(), alpha=self.scaling[name]).view(out.shape)

    return forward


def _qknorm():
    from capstan.qk_norm_rope import install

    install()


def install():
    fast = set(os.environ.get("CAPSTAN_FAST_TRAIN", "").split(","))
    if "addmm" in fast:
        when_imported("peft.tuners.lora.layer", lambda m: wrap(m.Linear, "forward", _addmm_lora))
    if "qknorm" in fast:
        when_imported("diffusers.models.transformers.transformer_qwenimage", lambda m: _qknorm())
    if not os.environ.get("CAPSTAN_OUT"):
        return
    when_imported("verl.utils.tracking", lambda m: wrap(m.Tracking, "log", _log))
    when_imported(
        "verl_omni.trainer.diffusion.rollout_correction",
        lambda m: wrap(m, "compute_rollout_corr_metrics_from_logprobs", _corr_metrics),
    )


def _ray_init(original):
    # The trainer and its workers are Ray actors in other processes, so install() must run there too.
    def init(*args, **kwargs):
        runtime_env = dict(kwargs.get("runtime_env") or {})
        env_vars = dict(runtime_env.get("env_vars") or {})
        extra = {"CAPSTAN_OUT": os.environ["CAPSTAN_OUT"]}
        for key in ("CAPSTAN_FAST_VAE", "CAPSTAN_FAST_TRAIN", "CAPSTAN_PROFILE_ROLLOUT"):
            if value := os.environ.get(key):
                extra[key] = value
        runtime_env["env_vars"] = {**env_vars, **extra}
        runtime_env["worker_process_setup_hook"] = "capstan.adapters.verl_omni.install"
        kwargs["runtime_env"] = runtime_env
        return original(*args, **kwargs)

    return init


def _trainer_module(overrides, module=None):
    if module:
        return module
    if any(o.lower() == "trainer.use_v1=true" for o in overrides):
        return TRAINER_V1_MODULE
    return TRAINER_MODULE


def run(overrides, module=None):
    import ray

    target = _trainer_module(overrides, module)
    install()
    wrap(ray, "init", _ray_init)
    sys.argv = [target, *overrides]
    runpy.run_module(target, run_name="__main__", alter_sys=True)
