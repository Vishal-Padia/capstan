import json
import os
import re
import select
import subprocess
import time
from pathlib import Path

import modal

VERL_OMNI_COMMIT = "81f3b65a43e5ee13f499c1cc2718004a372c29ff"
REPO = Path(__file__).resolve().parents[1]

image = (
    modal.Image.from_registry("nvidia/cuda:13.0.2-cudnn-devel-ubuntu22.04", add_python="3.12")
    .apt_install("git", "libgl1", "libglib2.0-0")
    .pip_install("uv")
    .run_commands(
        "uv pip install --system vllm==0.33.0 --torch-backend=cu130",
        "git clone https://github.com/verl-project/verl-omni.git /verl-omni"
        f" && cd /verl-omni && git checkout {VERL_OMNI_COMMIT}",
        "cd /verl-omni && uv pip install --system -e '.[gpu,ocr]' --torch-backend=cu130",
        "hf download tiny-random/Qwen-Image --local-dir /models/tiny-random/Qwen-Image",
        "hf download tiny-random/qwen3-vl --local-dir /models/tiny-random/qwen3-vl",
    )
    .add_local_dir(
        REPO,
        "/capstan",
        copy=True,
        ignore=[".venv", ".git", "**/__pycache__", "runs", "capstan.md", "plan.md", "drafts", "logs", "checkpoints.md"],
    )
    .run_commands("uv pip install --system -e /capstan")
)
app = modal.App("capstan", image=image)
volume = modal.Volume.from_name("capstan-models", create_if_missing=True)

# Shrinks the recipe to fit the tiny random-weight models on one small GPU; checks recording, measures nothing.
TINY = [
    "actor_rollout_ref.model.attn_backend=native",
    "actor_rollout_ref.rollout.rollout_attn_backend=TORCH_SDPA",
    "actor_rollout_ref.rollout.enforce_eager=True",
    "actor_rollout_ref.model.pipeline.height=256",
    "actor_rollout_ref.model.pipeline.width=256",
    "actor_rollout_ref.rollout.pipeline.height=256",
    "actor_rollout_ref.rollout.pipeline.width=256",
    "actor_rollout_ref.model.tokenizer_path=/models/tiny-random/Qwen-Image/tokenizer",
    "actor_rollout_ref.model.lora_rank=8",
    "actor_rollout_ref.model.lora_alpha=16",
    "actor_rollout_ref.model.target_modules=all-linear",
    "data.train_batch_size=2",
    "actor_rollout_ref.rollout.n=4",
    "actor_rollout_ref.actor.ppo_mini_batch_size=2",
    "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4",
    "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4",
    "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4",
    "actor_rollout_ref.rollout.layered_summon=False",
    "actor_rollout_ref.rollout.gpu_memory_utilization=0.3",
    "actor_rollout_ref.rollout.pipeline.true_cfg_scale=1.0",
    "reward.reward_model.rollout.gpu_memory_utilization=0.3",
]
STEP_MODE = ["actor_rollout_ref.rollout.step_execution=True", "actor_rollout_ref.rollout.max_num_seqs=16"]


ANSI = re.compile(r"\x1b\[[0-9;]*m")


def log(msg):
    print(f"[capstan {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# Writes the full output to log_path and prints only progress lines, plus a heartbeat with the latest output every
# two minutes, so the Modal dashboard shows where a run is without the full training log.
def stream(cmd, log_path, on_step=None, **kwargs):
    log(f"starting: {' '.join(cmd[:4])} -> {log_path}")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, **kwargs)
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    full = open(log_path, "a", buffering=1)
    tail, beat, last = [], time.time(), ""
    while True:
        ready, _, _ = select.select([proc.stdout], [], [], 120)
        if not ready:
            log(f"still running (no output for 120s); last: {last[:200]}")
            beat = time.time()
            continue
        line = proc.stdout.readline()
        if not line:
            break
        full.write(line)
        tail = (tail + [line])[-200:]
        cleaned = ANSI.sub("", line).strip()
        if cleaned:
            last = cleaned
        if cleaned and time.time() - beat > 120:
            log("running; latest: " + cleaned[:200])
            beat = time.time()
        if m := re.search(r"\bstep:(\d+) - ", line):
            t = re.search(r"timing_s/step:([\d.]+)", line)
            log(f"training step {m[1]} done" + (f" in {float(t[1]):.0f}s" if t else ""))
            if on_step:
                on_step()
        elif "Traceback" in line or "Error" in line.split(":")[0] or "rollout split not recorded" in line:
            log(line.rstrip()[:300])
    full.close()
    if proc.wait():
        print("".join(tail), flush=True)
        raise RuntimeError(f"{cmd[0]} exited with {proc.returncode}")


# Hosts behind the same Modal GPU type differ (CPU, PCIe, clocks), and the offload-heavy phases feel it.
def record_host(out):
    query = "name,driver_version,clocks.max.sm,clocks.sm,memory.total,pcie.link.gen.current,pcie.link.width.current"
    sh = lambda cmd: subprocess.run(["bash", "-c", cmd], capture_output=True, text=True).stdout  # noqa: E731
    gpus = sh(f"nvidia-smi --query-gpu={query} --format=csv")
    cpu = sh("lscpu | grep 'Model name' | sed 's/Model name: *//'").strip()
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / "host.txt").write_text(f"{gpus}\ncpu: {cpu}\nlogical cpus: {os.cpu_count()}\n{sh('free -g')}")
    first = gpus.splitlines()[1] if len(gpus.splitlines()) > 1 else gpus.strip()
    log(f"host: {len(gpus.splitlines()) - 1} x [{first}], cpu {cpu}")


def run_recipe(out, env, overrides, on_step=None, script="/capstan/bench/run_mixgrpo.sh"):
    cmd = ["bash", script, *overrides]
    stream(cmd, f"{out}/train.log", on_step=on_step, cwd="/verl-omni", env={**os.environ, "OUT": out, **env})
    log("training finished; writing report")
    subprocess.run(["capstan", "report", out, "--skip", env.get("SKIP", "2")], check=True)
    report = (Path(out) / "profile.md").read_text() + "\n" + (Path(out) / "drift.md").read_text()
    print(report, flush=True)
    return report


@app.function(volumes={"/vol": volume}, timeout=3600, cpu=4)
def stage():
    sh = lambda cmd: subprocess.run(["bash", "-c", cmd], check=True, cwd="/verl-omni")  # noqa: E731
    for name in ("Qwen/Qwen-Image", "Qwen/Qwen3-VL-8B-Instruct"):
        log(f"downloading {name}")
        sh(f"hf download {name} --local-dir /vol/{name.split('/')[1]}")
    log("building the OCR dataset")
    sh(
        "git clone -q --depth 1 --filter=blob:none --sparse https://github.com/yifan123/flow_grpo /tmp/fg"
        " && git -C /tmp/fg sparse-checkout set dataset/ocr"
    )
    sh(
        "python examples/flowgrpo_trainer/data_process/qwenimage_ocr.py"
        " --input_dir /tmp/fg/dataset/ocr --output_dir /vol/data/ocr/qwen_image"
    )
    volume.commit()
    log("staged")


@app.function(volumes={"/vol": volume}, timeout=3600, cpu=4)
def stage_wan22():
    sh = lambda cmd: subprocess.run(["bash", "-c", cmd], check=True, cwd="/verl-omni")  # noqa: E731
    log("downloading Wan-AI/Wan2.2-TI2V-5B-Diffusers")
    sh("hf download Wan-AI/Wan2.2-TI2V-5B-Diffusers --local-dir /vol/Wan2.2-TI2V-5B-Diffusers")
    log("downloading MizzenAI/HPSv3 (HPSv3.safetensors)")
    sh("hf download MizzenAI/HPSv3 HPSv3.safetensors --local-dir /vol/CKPT/HPSv3")
    log("building the HPSv3 video prompts dataset")
    sh("hf download --repo-type dataset Hao7/video_prompts --local-dir /tmp/video_prompts")
    sh(
        "python examples/dancegrpo_trainer/data_process/wan22_hpsv3.py"
        " --train_path /tmp/video_prompts/train.txt --test_path /tmp/video_prompts/test.txt"
        " --output_dir /vol/data/hpsv3"
    )
    volume.commit()
    log("staged wan22")


# Two GPUs, so FSDP really shards: one GPU hides sharding bugs (fast-train-dry-1 passed a path that fails on 4).
@app.function(gpu="A10G:2", volumes={"/vol": volume}, timeout=2400)
def dry(name: str, step_mode: bool = False, fast_train: str = ""):
    log(f"tiny MixGRPO dry run, {'step' if step_mode else 'request'} mode, 3 steps")
    env = {
        "WORKSPACE": "/vol",
        "NUM_GPUS": "2",
        "REWARD_TP": "1",
        "STEPS": "3",
        "SKIP": "0",
        "MODEL": "/models/tiny-random/Qwen-Image",
        "REWARD_MODEL": "/models/tiny-random/qwen3-vl",
        **({"CAPSTAN_FAST_TRAIN": fast_train} if fast_train else {}),
    }
    record_host(f"/vol/runs/{name}")
    overrides = TINY + (STEP_MODE if step_mode else []) + ([FSDP2] if fast_train else [])
    try:
        return run_recipe(f"/vol/runs/{name}", env, overrides)
    finally:
        volume.commit()


@app.function(gpu="H100", volumes={"/vol": volume}, timeout=3600)
def batch_invariance(name: str, a: int = 1, b: int = 16):
    record_host(f"/vol/runs/{name}")
    outs = []
    for batch in (a, b):
        log(f"generating at batch {batch}")
        out = f"/vol/runs/{name}/batch{batch}.npz"
        stream(
            [
                "python",
                "/capstan/bench/batch_invariance.py",
                "generate",
                "--model",
                "/vol/Qwen-Image",
                "--batch",
                str(batch),
                "--out",
                out,
            ],
            f"/vol/runs/{name}/batch{batch}.log",
            cwd="/verl-omni",
        )
        outs.append(out)
    table = subprocess.run(
        ["python", "/capstan/bench/batch_invariance.py", "compare", *outs], check=True, capture_output=True, text=True
    ).stdout
    print(table, flush=True)
    Path(f"/vol/runs/{name}/batch_invariance.md").write_text(table)
    volume.commit()
    return table


ROLLOUT_CONFIGS = {
    "stock": [],
    "eager": ["actor_rollout_ref.rollout.enforce_eager=True"],
    # Eager + bf16 + SDPA turns on vllm-omni's Qwen-Image reference_precision path: diffusers' RMSNorm, AdaLN,
    # QK-norm and RoPE instead of the fused Triton/CUDA kernels.
    "reference": [
        "actor_rollout_ref.rollout.enforce_eager=True",
        "actor_rollout_ref.rollout.rollout_attn_backend=TORCH_SDPA",
    ],
}
TRAINER_BACKENDS = ["_flash_3_varlen_hub", "native"]

FP8_QUANT = '{"transformer":{"method":"fp8","activation_scheme":"dynamic"}}'
FP8_CONFIGS = {
    "bf16-eager": ["actor_rollout_ref.rollout.enforce_eager=True"],
    "fp8-eager": [
        "actor_rollout_ref.rollout.enforce_eager=True",
        f"+actor_rollout_ref.rollout.engine_kwargs.vllm_omni.diffusion_quantization_config='{FP8_QUANT}'",
    ],
    "fp8-compile": [
        f"+actor_rollout_ref.rollout.engine_kwargs.vllm_omni.diffusion_quantization_config='{FP8_QUANT}'",
    ],
}


def _quant(cfg):
    return [
        "actor_rollout_ref.rollout.enforce_eager=True",
        f"+actor_rollout_ref.rollout.engine_kwargs.vllm_omni.diffusion_quantization_config='{cfg}'",
    ]


# Finer-grained W8A8 that vllm-omni 6039984 can do online on CUDA. Per-channel and block-wise FP8 weights need a
# serialized checkpoint there (online blocks are ROCm-only), so int8 is the per-channel-weight, per-token-activation
# option. img_mlp is vllm-omni's documented sensitive layer for Qwen-Image.
FP8_FINE_CONFIGS = {
    "bf16-eager": FP8_CONFIGS["bf16-eager"],
    "fp8-eager": FP8_CONFIGS["fp8-eager"],
    "fp8-skip-img-mlp": _quant(
        '{"transformer":{"method":"fp8","activation_scheme":"dynamic","ignored_layers":["img_mlp"]}}'
    ),
    "int8-eager": _quant('{"transformer":{"method":"int8","activation_scheme":"dynamic"}}'),
    "int8-skip-img-mlp": _quant(
        '{"transformer":{"method":"int8","activation_scheme":"dynamic","ignored_layers":["img_mlp"]}}'
    ),
}
# vLLM's is_layer_skipped matches exact layer names, so ["img_mlp"] above skips nothing. Qwen-Image's blocks are
# built as "transformer_blocks.{i}" (60 of them); the root is listed both with and without "transformer.".
IMG_MLP_LAYERS = [
    f"{root}transformer_blocks.{i}.img_mlp.{lin}"
    for root in ("", "transformer.")
    for i in range(60)
    for lin in ("net.0.proj", "net.2")
]
INT8_SKIP_CONFIGS = {
    "bf16-eager": FP8_CONFIGS["bf16-eager"],
    "int8-eager": FP8_FINE_CONFIGS["int8-eager"],
    "int8-skip-img-mlp-full": _quant(
        json.dumps(
            {"transformer": {"method": "int8", "activation_scheme": "dynamic", "ignored_layers": IMG_MLP_LAYERS}},
            separators=(",", ":"),
        )
    ),
}
PROBE_CONFIGS = {"fp8": FP8_CONFIGS, "fine": FP8_FINE_CONFIGS, "int8-skip": INT8_SKIP_CONFIGS}

# Workaround for upstream vllm-omni bug in DiffusersPipelineLoader._init_from_load_format:
# custom_pipeline builds the model on CPU (so online-FP8 linear weights start on meta with restore_device=cpu)
# and then calls model.to(target_device), crashing with "Cannot copy out of meta tensor".
CUSTOM_PIPELINE_ONLINE_QUANT_PATCH = """
from capstan.adapters import when_imported, wrap


def _patch(mod):
    def make(orig):
        def _init_from_load_format(
            self, load_format, target_device, custom_pipeline_name=None, is_hsdp=False, backbone_meta=False
        ):
            if load_format != "custom_pipeline" or self.quant_config is None:
                return orig(self, load_format, target_device, custom_pipeline_name, is_hsdp, backbone_meta)
            model_cls = mod._resolve_custom_pipeline_cls(custom_pipeline_name)
            with mod.set_current_diffusion_config(self.od_config):
                model = model_cls(od_config=self.od_config)
            if target_device.type != "cpu":
                if self._has_online_quant(model):
                    from vllm.model_executor.model_loader.reload.layerwise import get_layerwise_info

                    for m in model.modules():
                        if getattr(getattr(m, "quant_method", None), "uses_meta_device", False):
                            get_layerwise_info(m).restore_device = target_device
                        # vllm-omni's online int8 keeps its own materialize device, captured as CPU here.
                        if hasattr(m, "_load_device"):
                            m._load_device = target_device
                    model._apply(lambda t: t if t.device.type == "meta" else t.to(target_device))
                else:
                    model.to(target_device)
            mod.prepare_model_for_weight_reload(model, self.od_config, target_device)
            return model

        return _init_from_load_format

    wrap(mod.DiffusersPipelineLoader, "_init_from_load_format", make)


def _patch_scaled_mm(mod):
    def make(orig):
        def apply_weights(self, layer, x, bias=None):
            if hasattr(x, "is_contiguous") and not x.is_contiguous():
                x = x.contiguous()
            return orig(self, layer, x, bias)

        return apply_weights

    wrap(mod.FP8ScaledMMLinearKernel, "apply_weights", make)


when_imported("vllm_omni.diffusion.model_loader.diffusers_loader", _patch)
when_imported("vllm.model_executor.kernels.linear.scaled_mm.ScaledMMLinearKernel", _patch_scaled_mm)
"""


# Each rollout config generates trajectories once; each trainer backend recomputes their log-probs. Outputs that
# already exist are kept, so a rerun after a failure only redoes what is missing.
@app.function(gpu="H100", volumes={"/vol": volume}, timeout=3 * 3600)
def consistency(name: str):
    out = Path(f"/vol/runs/{name}")
    record_host(out)
    script = ["python", "/capstan/bench/consistency.py"]
    tables = []
    for config, overrides in ROLLOUT_CONFIGS.items():
        traj = out / f"{config}.pt"
        if not traj.exists():
            log(f"rollout: {config}")
            cmd = [*script, "generate", "--model", "/vol/Qwen-Image", "--out", str(traj), *overrides]
            stream(cmd, out / f"{config}_rollout.log", cwd="/verl-omni")
            subprocess.run(["ray", "stop", "--force"], capture_output=True)
            volume.commit()
        for backend in TRAINER_BACKENDS:
            result = out / f"{config}__{backend.strip('_')}.npz"
            if not result.exists():
                log(f"trainer recompute: {config} trajectories, {backend}")
                cmd = [*script, "recompute", "--model", "/vol/Qwen-Image", "--traj", str(traj)]
                cmd += ["--attn-backend", backend, "--out", str(result)]
                stream(cmd, out / f"{result.stem}.log", cwd="/verl-omni")
                volume.commit()
            tables.append(str(result))
    table = subprocess.run([*script, "table", *tables], check=True, capture_output=True, text=True).stdout
    print(table, flush=True)
    (out / "consistency.md").write_text(table)
    volume.commit()
    return table


# 1x H100 FP8 probe: measures steady-state denoising speed, drift vs BF16 diffusers trainer, and Qwen3-VL OCR quality
# across bf16-eager, fp8-eager, and fp8-compile on one host before spending on a 4x H100 training run.
@app.function(gpu="H100", volumes={"/vol": volume}, timeout=2 * 3600)
def fp8_probe(name: str, configs: str = "fp8"):
    configs = PROBE_CONFIGS[configs]
    out = Path(f"/vol/runs/{name}")
    scratch = Path(f"/vol/scratch/{name}")
    scratch.mkdir(parents=True, exist_ok=True)
    patch_dir = Path("/tmp/capstan_fp8_patch")
    patch_dir.mkdir(parents=True, exist_ok=True)
    (patch_dir / "sitecustomize.py").write_text(CUSTOM_PIPELINE_ONLINE_QUANT_PATCH)
    pythonpath = f"{patch_dir}:{os.environ.get('PYTHONPATH', '')}".rstrip(":")
    record_host(out)
    cons = ["python", "/capstan/bench/consistency.py"]
    probe = ["python", "/capstan/bench/fp8_probe.py"]
    pairs = []
    for config, overrides in configs.items():
        traj = scratch / f"{config}.pt"
        phases = out / f"{config}_phases"
        if not traj.exists():
            log(f"rollout: {config}")
            phases.mkdir(parents=True, exist_ok=True)
            cmd = [*cons, "generate", "--model", "/vol/Qwen-Image", "--out", str(traj), *overrides]
            env = {**os.environ, "CAPSTAN_OUT": str(phases), "PYTHONPATH": pythonpath}
            stream(cmd, out / f"{config}_rollout.log", cwd="/verl-omni", env=env)
            subprocess.run(["ray", "stop", "--force"], capture_output=True)
            volume.commit()
        result = out / f"{config}.npz"
        if not result.exists():
            log(f"trainer recompute: {config} -> _flash_3_varlen_hub")
            cmd = [*cons, "recompute", "--model", "/vol/Qwen-Image", "--traj", str(traj)]
            cmd += ["--attn-backend", "_flash_3_varlen_hub", "--out", str(result)]
            stream(cmd, out / f"{config}_recompute.log", cwd="/verl-omni")
            volume.commit()
        pairs.append(f"{config}={traj}")
    if not (out / "quality.json").exists():
        log("scoring generated images with Qwen3-VL-8B OCR reward")
        cmd = [*probe, "ocr", "--reward-model", "/vol/Qwen3-VL-8B-Instruct", "--out", str(out), *pairs]
        stream(cmd, out / "ocr.log", cwd="/verl-omni")
        volume.commit()
    cmd = [*probe, "summary", "--out", str(out), *configs.keys()]
    report = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    print(report, flush=True)
    volume.commit()
    return report


BLOCK_DUMPS = {
    "diff_fa3_pad": ["diffusers", "--backend", "_flash_3_varlen_hub"],
    "diff_sdpa_pad": ["diffusers", "--backend", "native"],
    "diff_sdpa_unpad": ["diffusers", "--backend", "native", "--unpadded"],
    "vllm_fa3": ["vllm", "--backend", "FLASH_ATTN_3_HUB"],
    "vllm_ref": ["vllm", "--backend", "TORCH_SDPA"],
}
# The first of each pair must be the side with unpadded text (the rollout's view), so text rows line up.
BLOCK_PAIRS = [
    ("vllm_fa3", "diff_fa3_pad"),
    ("vllm_ref", "diff_sdpa_pad"),
    ("vllm_ref", "diff_sdpa_unpad"),
    ("diff_sdpa_unpad", "diff_sdpa_pad"),
]


# Per-block activations of both transformers on one stock trajectory from the consistency run. Each dump is a
# separate process because the two 20B models don't fit on one H100 together. Dumps (about 1.5 GB each) go to a
# scratch dir on the volume, outside runs/ so they aren't downloaded, and are reused if a later dump fails.
@app.function(gpu="H100", volumes={"/vol": volume}, timeout=2 * 3600)
def blocks(name: str, traj: str = "c4-consistency/stock.pt"):
    out = Path(f"/vol/runs/{name}")
    record_host(out)
    script = ["python", "/capstan/bench/blocks.py"]
    scratch = Path(f"/vol/scratch/{name}")
    scratch.mkdir(parents=True, exist_ok=True)
    for dump, args in BLOCK_DUMPS.items():
        if (scratch / f"{dump}.pt").exists():
            continue
        log(f"dump: {dump}")
        cmd = [*script, args[0], "--model", "/vol/Qwen-Image", "--traj", f"/vol/runs/{traj}"]
        stream([*cmd, "--out", str(scratch / f"{dump}.pt"), *args[1:]], out / f"{dump}.log", cwd="/verl-omni")
        volume.commit()
    tables = []
    for a, b in BLOCK_PAIRS:
        cmd = [*script, "compare", str(scratch / f"{a}.pt"), str(scratch / f"{b}.pt")]
        table = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, text=True).stdout
        (out / f"{a}__{b}.md").write_text(table)
        tables.append(table)
        print(table, flush=True)
    volume.commit()
    return "\n".join(tables)


TRAIN_STEP_VARIANTS = {
    "bf16": [],
    "addmm": ["--lora", "addmm"],
    "compile": ["--compile"],
    "addmm-compile": ["--lora", "addmm", "--compile"],
    "addmm-qknorm": ["--lora", "addmm", "--qknorm"],
}


@app.function(gpu="H100", volumes={"/vol": volume}, timeout=3600)
def train_step(name: str, traj: str = "c4-consistency/stock.pt"):
    out = Path(f"/vol/runs/{name}")
    record_host(out)
    for variant, args in TRAIN_STEP_VARIANTS.items():
        if (out / f"{variant}.json").exists():
            continue
        log(f"train step: {variant}")
        cmd = ["python", "/capstan/bench/train_step.py", "--model", "/vol/Qwen-Image", "--traj", f"/vol/runs/{traj}"]
        try:
            stream([*cmd, "--out", str(out / f"{variant}.json"), *args], out / f"{variant}.log", cwd="/verl-omni")
        except RuntimeError as e:
            log(f"{variant} failed: {e}")
        volume.commit()


@app.function(gpu="H100", volumes={"/vol": volume}, timeout=3600)
def elementwise(name: str, traj: str = "c4-consistency/stock.pt"):
    out = Path(f"/vol/runs/{name}")
    record_host(out)
    stream(["python", "-m", "capstan.qk_norm_rope"], out / "elementwise.log", cwd="/verl-omni")
    cmd = ["python", "/capstan/bench/elementwise.py", "--model", "/vol/Qwen-Image", "--traj", f"/vol/runs/{traj}"]
    try:
        args = ["--selftest", "--patch", "capstan.qk_norm_rope:install", "--out", str(out / "elementwise.json")]
        stream([*cmd, *args], out / "elementwise.log", cwd="/verl-omni")
    finally:
        volume.commit()


def qwen_image(out, steps, overrides, extra_env=None):
    log(f"Qwen-Image MixGRPO on 4x H100, {steps} steps, overrides {overrides}, env {extra_env} -> {out}")
    env = {
        "WORKSPACE": "/vol",
        "STEPS": str(steps),
        "MODEL": "/vol/Qwen-Image",
        "REWARD_MODEL": "/vol/Qwen3-VL-8B-Instruct",
        **(extra_env or {}),
    }
    try:
        # Committing after every step means a timeout or crash still leaves the finished steps on the volume.
        return run_recipe(out, env, overrides, on_step=volume.commit)
    finally:
        volume.commit()


@app.function(gpu="H100:4", memory=262144, volumes={"/vol": volume}, timeout=3 * 3600)
def mixgrpo(name: str, steps: int = 5, step_mode: bool = False):
    record_host(f"/vol/runs/{name}")
    return qwen_image(f"/vol/runs/{name}", steps, STEP_MODE if step_mode else [])


@app.function(gpu="H100", cpu=8, memory=65536, volumes={"/vol": volume}, timeout=3600)
def wan22_vae_probe(name: str):
    out = f"/vol/runs/{name}"
    record_host(out)
    cmd = [
        "python",
        "/capstan/bench/wan22_vae_probe.py",
        "--model",
        "/vol/Wan2.2-TI2V-5B-Diffusers",
        "--hpsv3",
        "/vol/CKPT/HPSv3/HPSv3.safetensors",
        "--out",
        out,
    ]
    try:
        stream(cmd, f"{out}/probe.log", cwd="/verl-omni")
        report = (Path(out) / "wan22_vae_probe.md").read_text()
        print(report, flush=True)
        return report
    finally:
        volume.commit()


@app.function(gpu="H200", cpu=16, memory=131072, volumes={"/vol": volume}, timeout=3 * 3600)
def wan22_1gpu(name: str, steps: int = 5, batch_size: int = 8):
    out = f"/vol/runs/{name}"
    record_host(out)
    log(f"Wan2.2-TI2V-5B DanceGRPO on 1x H200, {steps} steps, batch_size={batch_size} -> {out}")
    env = {
        "WORKSPACE": "/vol",
        "NUM_GPUS": "1",
        "STEPS": str(steps),
        "SKIP": "0" if steps <= 2 else "2",
        "TRAIN_BATCH_SIZE": str(batch_size),
        "PPO_MINI_BATCH_SIZE": str(min(16, batch_size)),
        "MODEL": "/vol/Wan2.2-TI2V-5B-Diffusers",
    }
    try:
        return run_recipe(out, env, [], on_step=volume.commit, script="/capstan/bench/run_wan22.sh")
    finally:
        volume.commit()


@app.function(gpu=["H100:4", "H200:4"], cpu=32, memory=262144, volumes={"/vol": volume}, timeout=3 * 3600)
def wan22(name: str, steps: int = 5, batch_size: int = 32):
    out = f"/vol/runs/{name}"
    record_host(out)
    log(f"Wan2.2-TI2V-5B DanceGRPO on 4x H100, {steps} steps, batch_size={batch_size} -> {out}")
    env = {
        "WORKSPACE": "/vol",
        "STEPS": str(steps),
        "SKIP": "0" if steps <= 2 else "2",
        "TRAIN_BATCH_SIZE": str(batch_size),
        "MODEL": "/vol/Wan2.2-TI2V-5B-Diffusers",
    }
    try:
        return run_recipe(out, env, [], on_step=volume.commit, script="/capstan/bench/run_wan22.sh")
    finally:
        volume.commit()


WAN22_FA3 = [
    "actor_rollout_ref.model.attn_backend=_flash_3_varlen_hub",
    "actor_rollout_ref.rollout.rollout_attn_backend=FLASH_ATTN_3_HUB",
]
WAN22_REC = [*WAN22_FA3, "actor_rollout_ref.rollout.enforce_eager=True"]
WAN22_REC_ENV = {"CAPSTAN_FAST_VAE": "bf16-compile"}
CFG_BATCH = "+actor_rollout_ref.rollout.engine_kwargs.vllm_omni.enable_cfg_batching=True"
WAN22_PAIRS = {
    "fa3": [
        ("sdpa", [], {}),
        ("fa3", WAN22_FA3, {}),
    ],
    "eager": [
        ("compile", [], {}),
        ("eager", ["actor_rollout_ref.rollout.enforce_eager=True"], {}),
    ],
    "vae": [
        ("fa3-fp32vae", WAN22_FA3, {}),
        ("fa3-bf16vae", WAN22_FA3, {"CAPSTAN_FAST_VAE": "bf16-compile"}),
    ],
    "cfg": [
        ("cfg-seq", WAN22_REC, WAN22_REC_ENV),
        ("cfg-batch", [*WAN22_REC, CFG_BATCH], WAN22_REC_ENV),
    ],
}


@app.function(gpu=["H100:4", "H200:4"], cpu=32, memory=262144, volumes={"/vol": volume}, timeout=4 * 3600)
def wan22_pair(name: str, steps: int = 5, second: str = "fa3", batch_size: int = 32):
    record_host(f"/vol/runs/{name}")
    base_env = {
        "WORKSPACE": "/vol",
        "STEPS": str(steps),
        "SKIP": "0" if steps <= 2 else "2",
        "TRAIN_BATCH_SIZE": str(batch_size),
        "MODEL": "/vol/Wan2.2-TI2V-5B-Diffusers",
    }
    reports = []
    for mode, overrides, extra_env in WAN22_PAIRS[second]:
        out = f"/vol/runs/{name}/{mode}"
        try:
            reports.append(
                run_recipe(
                    out,
                    {**base_env, **extra_env},
                    overrides,
                    on_step=volume.commit,
                    script="/capstan/bench/run_wan22.sh",
                )
            )
        finally:
            volume.commit()
        subprocess.run(["ray", "stop", "--force"], capture_output=True)
    return "\n".join(reports)


STEP_EAGER = [*STEP_MODE, "actor_rollout_ref.rollout.enforce_eager=True"]
FSDP2 = "actor_rollout_ref.actor.strategy=fsdp2"
ADDMM = {"CAPSTAN_FAST_TRAIN": "addmm"}
FAST_TRAIN = {"CAPSTAN_FAST_TRAIN": "addmm,qknorm"}

PAIRS = {
    "step": [("request", [], {}), ("step", STEP_MODE, {})],
    "eager": [("step", STEP_MODE, {}), ("step-eager", STEP_EAGER, {})],
    # addmm needs FSDP2: FSDP1 wraps each LoRA linear separately, and the patch then falls back to PEFT.
    # The compile arm is verl-omni's own trainer regional compile, kept as the measured negative result.
    "fast-train": [
        ("base", STEP_EAGER, {}),
        ("fsdp2-addmm", [*STEP_EAGER, FSDP2], ADDMM),
        ("fsdp2-compile", [*STEP_EAGER, FSDP2, "actor_rollout_ref.model.use_regional_compile=True"], {}),
    ],
    # One training step with the 20th batched denoise step of each rollout worker profiled by line and kernel.
    "rollout-kernels": [("step-eager", STEP_EAGER, {"CAPSTAN_PROFILE_ROLLOUT": "20", "SKIP": "0"})],
    # The fused arm runs first so a failure in the Ray workers shows within minutes.
    "qknorm": [
        ("fsdp2-addmm-qknorm", [*STEP_EAGER, FSDP2], FAST_TRAIN),
        ("fsdp2-addmm", [*STEP_EAGER, FSDP2], ADDMM),
    ],
    # Stock recipe vs everything README recommends, on one host. The full arm runs first so a failure shows early.
    "e2e": [
        ("capstan", [*STEP_EAGER, FSDP2, "actor_rollout_ref.model.lora.merge=True"], FAST_TRAIN),
        ("stock", [], {}),
    ],
    # verl-omni's own merged sync: rollout gets base+LoRA as one bf16 weight per layer instead of running the adapter.
    "merge": [
        ("merge", [*STEP_EAGER, FSDP2, "actor_rollout_ref.model.lora.merge=True"], FAST_TRAIN),
        ("adapter", [*STEP_EAGER, FSDP2], FAST_TRAIN),
    ],
}


# Before then after in one container, so a before/after shares one host: separate containers can land on
# hosts whose offload-heavy phases differ by tens of percent.
@app.function(gpu="H100:4", memory=262144, volumes={"/vol": volume}, timeout=6 * 3600)
def mixgrpo_pair(name: str, steps: int = 5, second: str = "step"):
    record_host(f"/vol/runs/{name}")
    reports = []
    for mode, overrides, extra_env in PAIRS[second]:
        if (Path(f"/vol/runs/{name}/{mode}") / "drift.md").exists():
            continue
        # Also before the first arm: a cancelled call leaves its Ray cluster holding the GPUs, and Modal can reuse
        # that warm container for the next call.
        subprocess.run(["ray", "stop", "--force"], capture_output=True)
        reports.append(qwen_image(f"/vol/runs/{name}/{mode}", steps, overrides, extra_env))
    return "\n".join(reports)


def download(name):
    dest = REPO / "logs" / name
    for entry in volume.listdir(f"runs/{name}", recursive=True):
        if entry.type != modal.volume.FileEntryType.FILE:
            continue
        path = dest / Path(entry.path).relative_to(f"runs/{name}")
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            for chunk in volume.read_file(entry.path):
                f.write(chunk)
    print(f"saved {dest}")


# Runs a job and saves everything it recorded (full log, timings, log-probs, reports) to logs/<name>/ locally.
@app.local_entrypoint()
def run(job: str, name: str = "", steps: int = 5, step_mode: bool = False):
    name = name or f"{job}-{time.strftime('%Y%m%d-%H%M%S')}"
    jobs = {
        "dry": lambda: dry.remote(name, step_mode),
        "batch-invariance": lambda: batch_invariance.remote(name),
        "mixgrpo": lambda: mixgrpo.remote(name, steps, step_mode),
        "wan22": lambda: wan22.remote(name, steps),
        "wan22-1gpu": lambda: wan22_1gpu.remote(name, steps),
        "wan22-fa3-pair": lambda: wan22_pair.remote(name, steps, "fa3"),
        "wan22-eager-pair": lambda: wan22_pair.remote(name, steps, "eager"),
        "wan22-vae-pair": lambda: wan22_pair.remote(name, steps, "vae"),
        "wan22-cfg-pair": lambda: wan22_pair.remote(name, steps, "cfg"),
        "wan22-vae-probe": lambda: wan22_vae_probe.remote(name),
        "mixgrpo-pair": lambda: mixgrpo_pair.remote(name, steps),
        "eager-pair": lambda: mixgrpo_pair.remote(name, steps, "eager"),
        "fast-train-dry": lambda: dry.remote(name, True, "addmm"),
        "fast-train-pair": lambda: mixgrpo_pair.remote(name, steps, "fast-train"),
        "qknorm-pair": lambda: mixgrpo_pair.remote(name, steps, "qknorm"),
        "rollout-kernels": lambda: mixgrpo_pair.remote(name, 1, "rollout-kernels"),
        "merge-pair": lambda: mixgrpo_pair.remote(name, steps, "merge"),
        "e2e-pair": lambda: mixgrpo_pair.remote(name, steps, "e2e"),
        "consistency": lambda: consistency.remote(name),
        "fp8-probe": lambda: fp8_probe.remote(name),
        "fp8-fine-probe": lambda: fp8_probe.remote(name, "fine"),
        "int8-skip-probe": lambda: fp8_probe.remote(name, "int8-skip"),
        "blocks": lambda: blocks.remote(name),
        "train-step": lambda: train_step.remote(name),
        "elementwise": lambda: elementwise.remote(name),
    }
    try:
        jobs[job]()
    finally:
        download(name)


# For runs started with --detach, or whose local client went away before the download.
@app.local_entrypoint()
def fetch(name: str):
    download(name)
