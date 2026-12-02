import json
import os
import sys
import types

import numpy as np

from capstan.adapters import verl_omni, vllm_omni, when_imported


def test_when_imported_patches_on_first_import(tmp_path, monkeypatch):
    (tmp_path / "capstan_fake_module.py").write_text("value = 1\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    seen = []
    when_imported("capstan_fake_module", lambda m: seen.append(m.value))
    assert seen == []
    import capstan_fake_module  # noqa: F401

    assert seen == [1]
    del sys.modules["capstan_fake_module"]


def test_logprobs_are_written_with_the_step_verl_omni_logs(tmp_path, monkeypatch):
    monkeypatch.setenv("CAPSTAN_OUT", str(tmp_path))
    compute = verl_omni._corr_metrics(lambda log_prob, rollout_log_prob, timesteps=None: {})
    log = verl_omni._log(lambda self, data, step: None)

    compute(np.array([[0.1]]), np.array([[0.0]]))
    log(None, {"timing_s/gen": 1.5}, 7)

    saved = np.load(tmp_path / f"logprobs_step000007_pid{os.getpid()}.npz")
    assert saved["trainer"].tolist() == [[0.1]] and saved["rollout"].tolist() == [[0.0]]


class _FakeEvent:
    def __init__(self, t):
        self.t = t

    def elapsed_time(self, later):
        return (later.t - self.t) * 1000

    def synchronize(self):
        pass


def test_rollout_split_into_encode_steps_and_decode(tmp_path, monkeypatch):
    monkeypatch.setenv("CAPSTAN_OUT", str(tmp_path))
    times = {"start": 0.0, "diffuse_start": 1.0, "ode": 3.0, "sde": 6.0, "diffuse_end": 6.5, "end": 8.0}
    vllm_omni._record([(label, _FakeEvent(t)) for label, t in times.items()])

    rows = [json.loads(line) for line in (tmp_path / f"phases_{os.getpid()}.jsonl").read_text().splitlines()]
    assert [(r["phase"], r["seconds"]) for r in rows] == [
        ("rollout/encode", 1.0),
        ("rollout/ode_step", 2.0),
        ("rollout/sde_step", 3.0),
        ("rollout/decode", 1.5),
    ]


def test_step_mode_records_batched_steps_at_decode(tmp_path, monkeypatch):
    monkeypatch.setenv("CAPSTAN_OUT", str(tmp_path))

    class Event(_FakeEvent):
        def __init__(self, enable_timing):
            self.t = 0

        def record(self):
            pass

    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=types.SimpleNamespace(Event=Event)))

    class Pipeline:
        def forward(self):
            pass

        def diffuse(self):
            pass

        def prepare_encode(self, state):
            return state

        def denoise_step(self, batch, states=None):
            return batch

        def post_decode(self, state):
            return "image"

    vllm_omni._patch_pipeline(Pipeline)
    pipe = Pipeline()
    ode = types.SimpleNamespace(step_index=0, sde_window=(1, 3))
    sde = types.SimpleNamespace(step_index=1, sde_window=(1, 3))
    pipe.prepare_encode(ode)
    pipe.denoise_step("batch", states=[ode, ode])
    pipe.denoise_step("batch", states=[ode, sde])
    assert not (tmp_path / f"phases_{os.getpid()}.jsonl").exists()
    assert pipe.post_decode(ode) == "image"

    rows = [json.loads(line) for line in (tmp_path / f"phases_{os.getpid()}.jsonl").read_text().splitlines()]
    assert [r["phase"] for r in rows] == ["rollout/encode", "rollout/ode_step", "rollout/sde_step", "rollout/decode"]


def test_runner_patches_arbitrary_pipeline_class_on_load(tmp_path, monkeypatch):
    monkeypatch.setenv("CAPSTAN_OUT", str(tmp_path))

    class Event(_FakeEvent):
        def __init__(self, enable_timing):
            self.t = 0

        def record(self):
            pass

    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=types.SimpleNamespace(Event=Event)))

    class Scheduler:
        def step(self, noise_level=0.0):
            return "latent"

    class Wan22Pipeline:
        def __init__(self):
            self.scheduler = Scheduler()

        def diffuse(self):
            self.scheduler.step(noise_level=0.0)
            self.scheduler.step(noise_level=1.2)

        def forward(self):
            self.diffuse()
            return "video"

    class Runner:
        def load_model(self):
            self.pipeline = Wan22Pipeline()

    vllm_omni._patch_runner(types.SimpleNamespace(DiffusionModelRunner=Runner))
    runner = Runner()
    runner.load_model()
    assert runner.pipeline.forward() == "video"

    rows = [json.loads(line) for line in (tmp_path / f"phases_{os.getpid()}.jsonl").read_text().splitlines()]
    assert [r["phase"] for r in rows] == ["rollout/encode", "rollout/ode_step", "rollout/sde_step", "rollout/decode"]


def test_in_sde_window_handles_missing_window():
    assert vllm_omni._in_sde_window(types.SimpleNamespace(step_index=1, sde_window=(1, 3)))
    assert not vllm_omni._in_sde_window(types.SimpleNamespace(step_index=0, sde_window=(1, 3)))
    assert vllm_omni._in_sde_window(types.SimpleNamespace(sde_window=None, noise_level=1.2))
    assert not vllm_omni._in_sde_window(types.SimpleNamespace(noise_level=0.0))


def test_missing_pipeline_or_runner_records_nothing_and_says_why(caplog):
    vllm_omni._patch_pipeline(object)
    vllm_omni._patch_runner(types.SimpleNamespace())
    assert caplog.text.count("rollout split not recorded") == 2


def test_verl_omni_selects_v1_trainer_module():
    assert verl_omni._trainer_module(["trainer.use_v1=false"]) == verl_omni.TRAINER_MODULE
    assert verl_omni._trainer_module(["trainer.use_v1=true"]) == verl_omni.TRAINER_V1_MODULE
    assert verl_omni._trainer_module(["trainer.use_v1=True"]) == verl_omni.TRAINER_V1_MODULE
    assert verl_omni._trainer_module([], module="custom.trainer") == "custom.trainer"


def test_fast_vae_casts_and_compiles_when_enabled(monkeypatch):
    compiled = []
    fake_torch = types.SimpleNamespace(
        bfloat16="bf16",
        compile=lambda fn: (compiled.append(fn), lambda *a, **k: ("compiled", fn(*a, **k)))[1],
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    class FakeVAE:
        def __init__(self):
            self.dtype = "fp32"

        def to(self, dtype=None):
            self.dtype = dtype
            return self

        def decode(self, z):
            return z

    # Off by default.
    monkeypatch.delenv("CAPSTAN_FAST_VAE", raising=False)
    vae = FakeVAE()
    vllm_omni._optimize_vae(types.SimpleNamespace(vae=vae))
    assert vae.dtype == "fp32" and not compiled

    # bf16 casts without compiling.
    monkeypatch.setenv("CAPSTAN_FAST_VAE", "bf16")
    vae = FakeVAE()
    vllm_omni._optimize_vae(types.SimpleNamespace(vae=vae))
    assert vae.dtype == "bf16" and not compiled

    # bf16-compile casts and wraps decode.
    monkeypatch.setenv("CAPSTAN_FAST_VAE", "bf16-compile")
    vae = FakeVAE()
    vllm_omni._optimize_vae(types.SimpleNamespace(vae=vae))
    assert vae.dtype == "bf16" and len(compiled) == 1
    assert vae.decode("z") == ("compiled", "z")
