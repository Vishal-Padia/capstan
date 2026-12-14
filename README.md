# capstan

Measure, verify, and speed up the rollout step of RL post-training for flow and diffusion models.

RL post-training for diffusion models spends most of its GPU time sampling trajectories (10–50 denoising steps per sample, doubled with CFG). Speeding up rollout is only safe if the sampler and trainer still compute the same per-step log-probabilities—otherwise training silently goes off-policy. Capstan sits on top of the RL framework you already run, profiles where step time goes, checks rollout-vs-trainer log-prob drift, and gates rollout optimisations on both.

## Results

### Image: Qwen-Image OCR LoRA (MixGRPO)

10 denoising steps, 2-step random SDE window, `true_cfg_scale=4.0`, `verl-omni` `81f3b65`, 5-step runs on Modal H100/H200s (timings averaged over steps 3–5):

| Check | Result | Hardware & setup | Details |
| --- | --- | --- | --- |
| **End to end: stock → recommended config** | Step 437.9 → 255.0 s (**1.72x**); rollout 235.2 → 87.3 s (**2.69x**), update 1.37x, recompute 1.20x. **3.5x fewer** drift failures (354 → 101 / 5120; baseline gate passes, `z = -12.13`). | 4x H100 80 GB HBM3, one container, Dec 10, 2026 | [bench/before_after.md](bench/before_after.md#end-to-end-stock-recipe--full-capstan-config) |
| Baseline profile | Rollout is **58.2%** of a 758 s step (update 19.6%, reward 14.3%, recompute 4.8%, sync 3.1%). Transformer forwards are **97.4%** of rollout GPU time. | 4x H100 80 GB, request mode | [bench/profile.md](bench/profile.md) |
| Baseline drift | **Fails** the 1% bar: **7.2%** of entries (370 / 5120) have \|ratio − 1\| > 1e-4, reaching 44% at `t = 673`. | Same run | [bench/drift.md](bench/drift.md) |
| Batched rollout | Rollout 294.7 → 104.3 s (**2.83x**); full step 533.0 → 345.2 s (**1.54x**). Drift unchanged (321 → 304 / 5120 over; baseline gate passes, `p = 0.76`). | 4x H100 80 GB HBM3, request vs step mode (`max_num_seqs=16`), same host | [bench/before_after.md](bench/before_after.md) |
| No `torch.compile` in rollout | No speed cost (rollout 104.7 → 102.8 s; step 363.5 → 358.3 s). **3.2x fewer** drift failures (6.6% → 2.05%, 340 → 105 / 5120; baseline gate passes, still fails 1% bar). | 4x H100 80 GB HBM3, step mode with `enforce_eager=True`, same host | [bench/before_after.md](bench/before_after.md) |
| Online per-tensor FP8 (rejected) | Denoising **1.33–1.48x** faster (0.849 → 0.640 / 0.574 s/step) and OCR reward still `0.99–1.00`, but **fails** gate: **85x** worse drift (69 / 80 over, `p = 7.7e-27`) and flat/cartoonified images (`PSNR 11.8 dB`). | 1x H200 143 GB, step mode, 16 samples, same host | [bench/fp8.md](bench/fp8.md) |
| Root cause of baseline drift | Reproduces at step 0 on 1 GPU. No single bad kernel: `diffusers` vs itself (unpadded vs padded prompt) diverges as much as vs `vllm-omni` (`1.8e-2` vs `2.1e-2` after CFG) across 60 `bf16` blocks. | 1x H100 80 GB HBM3 | [bench/consistency.md](bench/consistency.md) |
| Batch invariance | Max per-element sampler drift between batch 1 and 16: **1.19e-07** (one `fp32` ULP). | 1x H100 80 GB, step mode | [bench/drift.md](bench/drift.md#batch-invariance) |
| Rollout kernel breakdown | One batched denoise step is **78% GEMM**: base linears 61.3%, running the LoRA adapter **~18%**. vllm-omni already fuses QK-norm + RoPE (2.8%); the largest elementwise leftover is gated residuals (6.0%). | 4x H100 80 GB HBM3, step mode with `enforce_eager=True` | [bench/rollout.md](bench/rollout.md) |
| Merged LoRA in rollout (`lora.merge=True`) | verl-omni's own option: rollout runs base + LoRA as one merged bf16 weight. Rollout 103.9 → 91.9 s (**1.13x**), sync 14.2 → 12.4 s, step 297.3 → 285.7 s (**1.04x**). Drift gate passes (122 → 109 / 5120, `p = 0.81`). | 4x H100 80 GB HBM3, step mode with `enforce_eager=True`, FSDP2 + `addmm,qknorm`, same host | [bench/rollout.md](bench/rollout.md#merged-lora-in-rollout-loramergetrue) |
| Fast LoRA trainer (`CAPSTAN_FAST_TRAIN=addmm` + FSDP2) | Update 137.1 → 92.4 s (**1.48x**); step 366.6 → 322.9 s (**1.14x**). Drift gate passes (102 → 113 / 5120, `p = 0.224`). Trainer `torch.compile` rejected: no faster, gate fails (324 / 5120, `p = 2.2e-28`). | 4x H100 80 GB HBM3, step mode with `enforce_eager=True`, same host | [bench/trainer.md](bench/trainer.md) |
| Fused QK RMSNorm + RoPE (`CAPSTAN_FAST_TRAIN=addmm,qknorm`) | Triton kernel, **bit-exact** to eager forward and backward. Update 85.8 → 73.1 s (**1.17x**), recompute 27.9 → 24.6 s (**1.13x**), step 302.5 → 290.4 s (**1.04x**) on top of FSDP2 + `addmm`. Drift gate passes (113 → 93 / 5120, `p = 0.92`). | 4x H200 143 GB, step mode with `enforce_eager=True`, same host | [bench/trainer.md](bench/trainer.md#fused-qk-rmsnorm--rope-capstan_fast_trainaddmmqknorm) |

**Recommended Qwen-Image rollout config:** `step_execution=True`, `max_num_seqs=16`, `enforce_eager=True`, `actor_rollout_ref.model.lora.merge=True`. **Trainer:** `actor_rollout_ref.actor.strategy=fsdp2` with `CAPSTAN_FAST_TRAIN=addmm,qknorm`.

### Video: Wan 2.2 5B T2V (DanceGRPO)

`Wan2.2-TI2V-5B-Diffusers`, 256 videos/step (`704×1280`, 8 frames), 10 denoising steps, `true_cfg_scale=5.0`, `dance_sde`, 2-step SDE window, full-parameter 5B training, HPSv3 reward, `verl-omni` `81f3b65` (`v1` trainer), 5-step runs (timings averaged over steps 3–5):

| Check | Result | Hardware & setup | Details |
| --- | --- | --- | --- |
| Baseline profile & drift | Rollout is **49.7%** of a 282.4 s step (update 35.3%, recompute 11.6%, full-5B sync 1.0%). **Video VAE decode is 30.7%** of rollout GPU time (vs 0.8% on Qwen-Image). Drift **fails**: **35.1%** (898 / 2560) over `1e-4`, reaching 99.1% at `t = 882`. | 4x H100 80 GB SXM5 (Lambda), `TORCH_SDPA` / `native` | [bench/wan22.md](bench/wan22.md) |
| Matched FA3 attention | DiT rollout **1.11x** faster (297.5 → 269.0 GPU-s), step 305.1 → 292.5 s (**1.04x**). Drift unchanged (910 → 880 / 2560 over; baseline gate passes, `p = 0.81`). | 4x H100 80 GB HBM3 (Modal), SDPA vs FA3, same host | [bench/wan22.md](bench/wan22.md) |
| Fast Video VAE (`CAPSTAN_FAST_VAE=bf16-compile`) | `torch.compile` of the VAE decode; the rollout's VAE is already bf16, so the cast does nothing. Isolated bf16 decode **1.48x** faster on 1x H100 (`PSNR 54.7 dB` vs fp32, HPSv3 group corr `r = 0.989`). End-to-end on 4x H100: `rollout/decode` 146.7 → 105.9 GPU-s (**1.39x**), rollout 136.1 → 125.5 s (**1.08x**), step 277.9 → 266.2 s (**1.04x**); gate passes (`905 → 824 / 2560`, `p = 0.992`). | 4x H100 80 GB HBM3 (Modal), both FA3, same host | [bench/wan22.md](bench/wan22.md) |
| No `torch.compile` in rollout | **5.1x fewer** drift failures (33.5% → 6.5%, 857 → 167 / 2560; −45% mean abs drift; gate passes `z = −24.11`), +1.3% steady-state step time (step 1 is 16 s faster). | 4x H200 143 GB (Modal), `enforce_eager=True`, same host | [bench/wan22.md](bench/wan22.md) |

**Recommended Wan 2.2 rollout config:** `attn_backend=_flash_3_varlen_hub`, `rollout_attn_backend=FLASH_ATTN_3_HUB`, `enforce_eager=True`, `CAPSTAN_FAST_VAE=bf16-compile`.

Notes on reading the numbers:
- **Per-element drift:** `verl-omni`'s per-step log-prob is already a mean over latent elements. Drift is `trainer - rollout` per `(sample, SDE step)`, and the importance ratio is `exp(trainer - rollout)` (trainer in the numerator).
- **Host variance:** Two Modal 4x H100 hosts ran the identical request-mode recipe at 758 s/step vs 533 s/step. Every before/after comparison runs both halves in one container on one host.
- **Weight sync:** Sync is ~3–4% here because this is a LoRA run, not full-parameter training.

## What it does

- **Profiler (`capstan run`, `capstan report`):** Hooks `verl-omni` timers (both v0 and `v1` trainers) and `vllm-omni`'s `DiffusionModelRunner` (via a `vllm.general_plugins` entry point, no fork, works on any diffusion pipeline) to split each step into rollout, reward, recompute, update, sync, and idle—and splits rollout GPU time into text encode, ODE steps, SDE-window steps, and VAE decode.
- **Numerics check (`capstan report`, `capstan gate`):** Records rollout and trainer log-probs per step plus batch invariance across batch sizes.
  - **Absolute threshold** (fixed before the first real run): `|ratio − 1| ≤ 1e-4` for at least 99% of `(sample, SDE step)` entries. `1e-4` is the recipe's own PPO clip window (`diffusion_loss.clip_ratio`).
  - **Baseline gate** (fixed Nov 29, 2026, after the batching and eager runs and checked against them afterwards): because stock recipes already fail the absolute bar, `capstan gate <before> <after>` fails an optimisation if it produces significantly more entries over `1e-4` than its paired same-host baseline (one-sided two-proportion z-test, `p < 0.05`).
- **Optimisations:** Driven by the profile, measured in paired same-host runs, and gated by the drift check—including opt-in `CAPSTAN_FAST_VAE=bf16-compile` inside Capstan's `vllm-omni` plugin for video VAE decode.

## Quickstart

### Run locally

1. Install `verl-omni` at commit `81f3b65` following its [install guide](https://github.com/verl-project/verl-omni/blob/main/docs/start/install.md), add `uv pip install -e ".[ocr]"`, and build the OCR dataset into `$WORKSPACE/data/ocr/qwen_image/` with its `examples/flowgrpo_trainer/data_process/qwenimage_ocr.py`.
2. Install Capstan into the same active Python ≥ 3.11 venv:

```bash
uv pip install capstan-rl
```

(Or clone the repo for [`bench/run_mixgrpo.sh`](bench/run_mixgrpo.sh) and editable installs: `git clone https://github.com/Vishal-Padia/capstan && uv pip install -e capstan`.)

3. From the `verl-omni` repo root, run MixGRPO through Capstan. [`bench/run_mixgrpo.sh`](bench/run_mixgrpo.sh) is `verl-omni`'s `run_qwen_image_ocr_lora_mixgrpo.sh` wrapped with `capstan run`, `calculate_log_probs=True`, and no checkpoints/validation/W&B:

```bash
STEPS=5 bash /path/to/capstan/bench/run_mixgrpo.sh
```

Recordings are written to `runs/mixgrpo/` (`phases_<pid>.jsonl` per process, `logprobs_step<step>_pid<pid>.npz` per step).

4. Generate tables or gate a paired before/after run:

```bash
capstan report runs/mixgrpo            # writes profile.md and drift.md (--skip 2 default, --out DIR)
capstan gate runs/before runs/after    # baseline z-test gate
```

### Run on Modal

[`bench/modal_app.py`](bench/modal_app.py) builds the exact `verl-omni` `81f3b65` + `vllm 0.33` image and stores models, data, and runs on a Modal volume (`capstan-models`). Both models are public; no Hugging Face token is needed. Requires `pip install modal && modal setup`.

```bash
modal run bench/modal_app.py::stage                                  # download models + build OCR dataset (run once first)
modal run bench/modal_app.py::run --job dry                          # tiny random-weight check on 1x A10G/A10 (~8 min)
modal run bench/modal_app.py::run --job batch-invariance             # 1x H100, batch 1 vs 16
modal run bench/modal_app.py::run --job mixgrpo --name baseline      # 4x H100 stock recipe
modal run bench/modal_app.py::run --job mixgrpo-pair --name paired   # 4x H100 request vs step mode, same host
modal run bench/modal_app.py::run --job eager-pair --name eager      # 4x H100 compile on vs off, same host
```

- Every job saves `host.txt`, logs, timings, log-probs, and reports to the volume and downloads them to `logs/<name>/`.
- `stage` must be run once before any other job (including `dry`, which reads the OCR dataset).
- `dry` generates reports with `--skip 0`; to regenerate locally, pass `--skip 0 --out <dir>`.
- `--step-mode` on `dry` and `mixgrpo` enables `step_execution=True, max_num_seqs=16`.
- For long 4x H100 jobs on a flaky connection, `modal deploy bench/modal_app.py`, spawn via `modal.Function.from_name("capstan", "mixgrpo_pair").spawn(name, 5, "eager")`, and download later with `modal run bench/modal_app.py::fetch --name <name>`.

## Status, limitations, and roadmap

**Tested:** Qwen-Image OCR LoRA MixGRPO (4x H100, 1x H200 FP8 probe, 1x H100 consistency/blocks/batch-invariance), Wan 2.2 5B full-parameter video DanceGRPO (4x H100/H200, 1x H100 VAE probe), and tiny random-weight models on 1x A10/A10G — all on `verl-omni` `81f3b65`, 5-step runs.

**Untested:** Other frameworks or GPUs; multi-node; runs longer than 5 steps; held-out reward evaluation. Each optimisation is measured on one host pair and may not transfer to other recipes or hardware.

**Roadmap (not built yet):**
- Batched rollout (`step_execution` / CFG batching) for Wan 2.2 video DiTs
- Per-channel / block-wise FP8 (and experimental FP4) rollout paths gated by the same numerics check
- Streaming audio / TTS and state-space models
- Dedicated rollout kernels, engine, and weight-sync path
- Adapters for `verl`, `prime-rl`, `SkyRL`, and `TRL`

**Non-goals:** Not a new RL algorithm, not a replacement for existing RL frameworks, and not an autoregressive text-LLM inference server (vLLM and SGLang already cover that).

## Credits

A huge thank you to [Modal](https://modal.com) for giving us a generous amount of credits to experiment and build Capstan.

Built on [verl-omni](https://github.com/verl-project/verl-omni) and [vllm-omni](https://github.com/vllm-project/vllm-omni). Algorithms: [Flow-GRPO](https://arxiv.org/abs/2505.05470) and [MixGRPO](https://arxiv.org/abs/2507.21802). The batch-invariance check and direct rollout-vs-trainer log-prob drift reporting borrow from the vLLM team's train–inference consistency work ([Nov 2025](https://vllm.ai/blog/2025-11-10-bitwise-consistent-train-inference), [Oct 2026](https://vllm.ai/blog/2026-10-14-train-inference-consistency)); their work makes the two bitwise identical, while Capstan measures and gates the gap.

## License

[Apache 2.0](LICENSE)
