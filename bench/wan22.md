# Wan 2.2 5B Video DanceGRPO

## Baseline: `Wan2.2-TI2V-5B-Diffusers`, DanceGRPO, `TORCH_SDPA` / `native`

4x NVIDIA H100 80 GB HBM3 SXM5 (Lambda Cloud `us-southeast-1`, driver `580.105.08`, 104 Intel Xeon Platinum 8480+ CPUs), `verl-omni` `81f3b65`, [`run_wan22.sh`](run_wan22.sh): 32 prompts × 8 videos per step (256 videos/step), 704×1280, 8 frames (`responses` shape `9 × 3 × 704 × 1280`), 10 denoising steps, `true_cfg_scale=5.0`, `dance_sde`, 2-step SDE window in `[0, 5]`, full-parameter 5B training with FSDP offload, HPSv3 reward (`verl-omni` `v1` trainer, `trainer.use_v1=true`). Run on Dec 1, 2026; 5 training steps, profile averaged over steps 3–5 (steps 1–2 skipped as warm-up).

### Profile

| Phase | Time per step (s) | Share of step |
| --- | --- | --- |
| rollout | 140.51 | 49.7% |
| reward | 0.00 | 0.0% |
| recompute | 32.88 | 11.6% |
| update | 99.69 | 35.3% |
| sync | 2.94 | 1.0% |
| everything else, idle included | 6.42 | 2.3% |
| step | 282.43 | 100% |

In `verl-omni`'s `v1` trainer, HPSv3 reward scoring overlaps asynchronously inside `timing_s/gen`, so `reward` reports `0.00 s` separately. Full-parameter 5B weight sync takes `2.94 s` (`1.0%`) over NVLink SXM5.

### Inside rollout

GPU time summed over the 4 rollout workers, per training step.

| Part | GPU seconds per step | Share of rollout GPU time | Calls per step |
| --- | --- | --- | --- |
| Text encode | 15.35 | 3.4% | 256 |
| ODE steps | 236.64 | 52.9% | 2048 |
| SDE-window steps | 58.09 | 13.0% | 512 |
| VAE decode | 137.07 | 30.7% | 256 |

Unlike Qwen-Image 512×512 (where VAE decode was `0.8%` of rollout GPU time), **video VAE decode is `30.7%` of rollout GPU time** (`137.07 GPU-s`, 0.535 s/video). Transformer forwards are `65.9%` (`294.73 GPU-s`, 0.115 s per CFG pair).

### Drift

Threshold, fixed before the first real run: `|ratio − 1| ≤ 1e-4` for at least 99% of `(sample, SDE step)` entries. **Failed:** `898` of `2560` entries (**35.1%**) over `1e-4`.

| Step | Entries | Mean abs drift | Max abs drift | Ratio p50 | Ratio p99 | Over threshold |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 512 | 8.95e-05 | 0.000259 | 0.999916 | 0.999985 | 181 |
| 2 | 512 | 9.58e-05 | 0.000424 | 0.999914 | 0.999978 | 210 |
| 3 | 512 | 8.72e-05 | 0.000322 | 0.999918 | 0.999982 | 159 |
| 4 | 512 | 8.88e-05 | 0.000276 | 0.999919 | 0.999977 | 159 |
| 5 | 512 | 9.43e-05 | 0.000285 | 0.999913 | 0.999982 | 189 |
| all | 2560 | 9.11e-05 | 0.000424 | 0.999916 | 0.999982 | 898 |

Split by SDE timestep (`trainer − rollout`):

| Timestep | Entries | Mean drift (signed) | Max abs drift | Over threshold |
| --- | --- | --- | --- | --- |
| 1000 | 322 | −3.8e-05 | 9.04e-05 | 0 (0.0%) |
| 978.26 | 614 | −6.7e-05 | 0.000157 | 36 (5.9%) |
| 952.38 | 642 | −8.3e-05 | 0.000182 | 134 (20.9%) |
| 921.05 | 666 | −1.1e-04 | 0.000349 | 415 (62.3%) |
| 882.35 | 316 | −1.7e-04 | 0.000424 | 313 (99.1%) |

Mean training reward (`critic/rewards/mean`, steps 1–5): `0.666, 0.648, 0.735, 0.687, 0.651` (`critic/hpsv3_raw/mean`: `6.66, 6.48, 7.34, 6.87, 6.51`).

## Paired: `TORCH_SDPA` / `native` vs `FLASH_ATTN_3_HUB` / `_flash_3_varlen_hub` (one host)

Both halves in **one container on one host**: 4x NVIDIA H100 80 GB HBM3 (Modal, driver `620.70.06`, `cpu=32`, PCIe Gen 5 x16), `verl-omni` `81f3b65`, 5 steps each, profile averaged over steps 3–5. Run on Dec 2, 2026 with `modal run bench/modal_app.py::run --job wan22-fa3-pair --name wan22-fa3-pair-2 --steps 5`.

Overrides for the FA3 half (both sides must match per `verl-omni`'s `validate_attention_consistency`): `actor_rollout_ref.model.attn_backend=_flash_3_varlen_hub` and `actor_rollout_ref.rollout.rollout_attn_backend=FLASH_ATTN_3_HUB`.

| Measure | Before (`TORCH_SDPA` / `native`) | After (`FLASH_ATTN_3_HUB` / `_flash_3_varlen_hub`) |
| --- | --- | --- |
| Step time (s) | 305.11 | 292.46 (**1.04x**) |
| Rollout time per step (s) | 158.67 | 154.02 (**1.03x**) |
| DiT forwards (ODE + SDE, GPU-s) | 297.52 (240.38 + 57.14) | 268.97 (216.62 + 52.35, **1.11x**) |
| Video VAE decode (GPU-s) | 163.01 (33.4%) | 162.49 (35.4%) |
| Recompute / update / sync (s) | 31.31 / 101.15 / 6.67 | 28.95 / 94.88 / 6.91 |
| Per-element mean abs drift | 9.07e-05 | 9.13e-05 |
| Per-element max abs drift | 4.92e-04 | 5.61e-04 |
| Importance ratio p50 / p99 | 0.999917 / 0.999980 | 0.999917 / 0.999980 |
| Entries over the drift threshold | 910 of 2560 (35.5%, fail) | 880 of 2560 (34.4%, fail) |
| Signed drift at t = 882.35, over | −1.7e-04, 315 of 316 | −1.7e-04, 313 of 316 |
| Mean training reward, steps 1–5 | 0.663, 0.639, 0.728, 0.676, 0.642 | 0.664, 0.643, 0.735, 0.679, 0.655 |

- **Speed:** FA3 speeds up every transformer phase cleanly (−9.6% rollout DiT GPU time, −7.5% recompute, −6.2% update), but end-to-end step speedup is capped at 1.04x because **video VAE decode is 35.4% of rollout GPU time** and untouched by DiT attention.
- **Baseline gate** (`capstan gate`): **passed**, `910 → 880` of `2560` over, `z = −0.88`, `p = 0.81`.
- **Drift:** unchanged timestep by timestep, ruling out SDPA vs FA3 as the cause of Wan 2.2's 35% baseline drift failure rate.

## Video VAE decode probe (1x H100)

1x NVIDIA H100 80 GB HBM3 (Modal, driver `620.70.06`), `verl-omni` `81f3b65`, 8 real denoised `704×1280×9` `Wan2.2-TI2V-5B` latents (10 steps, CFG 5.0), scored with `verl-omni`'s `compute_score_hpsv3` (`frame_interval=4`). Run on Dec 2, 2026 with `modal run bench/modal_app.py::run --job wan22-vae-probe --name wan22-vae-probe-3` ([`wan22_vae_probe.py`](wan22_vae_probe.py)).

Because VAE decode runs *after* denoising (only to produce decoded video frames for HPSv3 reward), it introduces **zero policy log-prob drift** by construction.

**Correction (Dec 3, 2026):** the `fp32` row is diffusers' `AutoencoderKLWan` loaded in fp32 by the probe, not what the rollout runs. In `verl-omni` `81f3b65` the rollout's VAE is already **bf16**: `vllm-omni`'s `Wan22Pipeline` loads it with `od_config.dtype`, which comes from `actor_rollout_ref.rollout.dtype` (default `bfloat16`, logged as such in these runs). The rollout-relevant comparison is `bf16` → `bf16-compile`: **1.48x** (`0.477 → 0.323 s/video`). The probe also calls diffusers directly, so it does not include the Wan VAE fast path that `vllm-omni` installs on loaded Wan VAEs.

| Config | Warmup (s) | Median s/video | Speedup vs fp32 | PSNR vs fp32 (dB) | MAE (/255) | HPSv3 mean | Max \|ΔHPSv3\| | Group adv corr r |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `fp32` (diffusers reference, not the rollout's dtype) | 0.91 | 0.871 | **1.00x** | ref | 0 | 0.8084 | 0.00000 | 1.000000 |
| `bf16` | 0.49 | 0.477 | **1.83x** | 54.19 | 0.192 | 0.8097 | 0.01825 | 0.993534 |
| `bf16-compile` | 44.10 | 0.323 | **2.69x** | 54.70 | 0.179 | 0.8072 | 0.01227 | 0.988557 |
| `bf16-batch4` | 1.92 | 0.478 | **1.82x** | 54.19 | 0.192 | 0.8148 | 0.01706 | 0.992891 |

- **`torch.compile(vae.decode)` speeds up bf16 Video VAE decode 1.48x** (`0.477 → 0.323 s/video`). Against the fp32 diffusers reference it is 2.69x, but the rollout never runs fp32. Frames stay visually indistinguishable from fp32 (`PSNR = 54.70 dB`, `MAE = 0.179 / 255`) with near-identical HPSv3 group advantages (`r = 0.989`).
- `bf16-batch4` gives the same `1.82x` as `bf16` batch 1, confirming 3D video VAE decode already saturates H100 compute at batch 1.

## Paired: `CAPSTAN_FAST_VAE=bf16-compile` on 4x H100 (one host)

Both halves in **one container on one host**: 4x NVIDIA H100 80 GB HBM3 (Modal, driver `620.70.06`, `cpu=32`, PCIe Gen 5 x16), `verl-omni` `81f3b65`, both using FA3 (`_flash_3_varlen_hub` + `FLASH_ATTN_3_HUB`), 5 steps each, profile averaged over steps 3–5. Run on Dec 2, 2026 with `modal run --detach bench/modal_app.py::run --job wan22-vae-pair --name wan22-vae-pair-2 --steps 5`.

The change is one opt-in env var: `CAPSTAN_FAST_VAE=bf16-compile`, which casts `pipeline.vae` to `bfloat16` and wraps `pipeline.vae.decode` with `torch.compile` inside Capstan's `vllm-omni` plugin.

**Correction (Dec 3, 2026):** the run names say `fp32vae`, but the "before" VAE was already bf16 (see the correction above), so the cast is a no-op here and the measured speedup comes from `torch.compile` of `vae.decode` alone. We did not check whether `vllm-omni`'s Wan VAE fast path was active in either half.

| Measure | Before (`fa3-fp32vae`, bf16 VAE) | After (`fa3-bf16vae`, bf16 VAE + compile) |
| --- | --- | --- |
| Step time (s) | 277.91 | 266.18 (**1.04x**, −11.7 s) |
| Rollout time per step (s) | 136.14 | 125.52 (**1.08x**, −10.6 s) |
| Post-denoise `rollout/decode` (GPU-s) | 146.73 (34.3%) | 105.87 (27.2%, **1.39x**, −40.9 GPU-s) |
| DiT forwards (ODE + SDE, GPU-s) | 266.47 (213.71 + 52.76) | 268.70 (215.69 + 53.01) |
| Recompute / update / sync (s) | 31.08 / 93.15 / 4.28 | 30.42 / 92.44 / 4.81 |
| Per-element mean abs drift | 9.05e-05 | 8.92e-05 |
| Per-element max abs drift | 4.68e-04 | 5.49e-04 |
| Importance ratio p50 / p99 | 0.999916 / 0.999981 | 0.999919 / 0.999981 |
| Entries over the drift threshold | 905 of 2560 (35.4%, fail) | 824 of 2560 (32.2%, fail) |
| Mean training reward, steps 1–5 | 0.666, 0.648, 0.742, 0.693, 0.662 | 0.664, 0.642, 0.730, 0.678, 0.646 |

- **Speed:** `rollout/decode` (VAE decode + postprocessing + CPU copy) drops **1.39x** (`146.7 → 105.9 GPU-s`), cutting rollout wall time **7.8%** (`136.1 → 125.5 s`) and full step time **4.2%** (`277.9 → 266.2 s`). Step 1 pays a one-time compile warm-up (`356 → 445 s`), amortized over steady-state steps (`276–280 s → 266–267 s`).
- **Baseline gate** (`capstan gate`): **passed**, `905 → 824` of `2560` over, `z = −2.39`, `p = 0.992`.
- **Reward:** tracks the same per-step curve across all 5 steps (sanity check, not a held-out evaluation).

## Paired: no `torch.compile` in rollout (`enforce_eager=True`, one host)

Both halves in **one container on one host**: 4x NVIDIA H200 (143 GB, Modal, driver `620.70.06`, `cpu=32`, PCIe Gen 5 x16), `verl-omni` `81f3b65`, 5 steps each, profile averaged over steps 3–5. Run on Dec 2, 2026 with `modal run --detach bench/modal_app.py::run --job wan22-eager-pair --name wan22-eager-pair --steps 5`.

The change is one override: `actor_rollout_ref.rollout.enforce_eager=True`.

| Measure | Before (compile on) | After (`enforce_eager=True`) |
| --- | --- | --- |
| Step time (s) | 271.09 | 274.57 (+1.3%) |
| Rollout time per step (s) | 137.06 | 139.50 (+1.8%) |
| DiT forwards (ODE + SDE, GPU-s) | 290.36 (232.95 + 57.41) | 299.62 (240.54 + 59.08) |
| Video VAE decode (GPU-s) | 135.04 | 133.73 |
| Recompute / update / sync (s) | 28.47 / 93.29 / 4.53 | 29.39 / 93.55 / 4.19 |
| Per-element mean abs drift | 9.00e-05 | **4.97e-05** (−45%) |
| Per-element max abs drift | 4.95e-04 | 4.37e-04 |
| Importance ratio p50 / p99 | 0.999918 / 0.999982 | 0.999956 / 0.999996 |
| Entries over the drift threshold | 857 of 2560 (33.5%, fail) | **167 of 2560** (6.5%, fail) |
| At `t = 921.05`, over 1e-4 | 401 of 666 (60.2%) | **23 of 666** (3.5%) |
| At `t = 882.35`, over 1e-4 | 309 of 316 (97.8%, −1.7e-4) | **128 of 316** (40.5%, −1.0e-4) |
| Mean training reward, steps 1–5 | 0.664, 0.653, 0.741, 0.679, 0.660 | 0.668, 0.650, 0.736, 0.686, 0.658 |

- **Drift:** **5.1x fewer** entries over `1e-4` (`33.5% → 6.5%`), cutting mean abs drift by 45% and matching the same `torch.compile`-driven drift pattern found on Qwen-Image (`3.2x` fewer).
- **Speed:** +1.3% steady-state step time (`271.1 → 274.6 s`), while step 1 is 16 s faster without compile warm-up (`353 → 337 s`).
- **Baseline gate** (`capstan gate`): **passed**, `857 → 167` of `2560` over, `z = −24.11`, `p = 1`.

**Recommended Wan 2.2 rollout config:** `actor_rollout_ref.model.attn_backend=_flash_3_varlen_hub`, `actor_rollout_ref.rollout.rollout_attn_backend=FLASH_ATTN_3_HUB`, `actor_rollout_ref.rollout.enforce_eager=True`, `CAPSTAN_FAST_VAE=bf16-compile`.

## Paired: CFG batching (`enable_cfg_batching`, one host)

Both halves in **one container on one host**: 4x NVIDIA H100 (80 GB, Modal, driver `620.70.10`, 48 logical CPUs, PCIe Gen 5 x16), `verl-omni` `81f3b65`, 5 steps each, profile averaged over steps 3–5. Run on Dec 15, 2026 with the `wan22-cfg-pair` job in `bench/modal_app.py` (name `wan22-cfg-pair-1`). Both halves use the recommended config above.

The change is one override: `+actor_rollout_ref.rollout.engine_kwargs.vllm_omni.enable_cfg_batching=True`, which runs the positive and negative CFG branches as one batch-2 forward.

| Measure | Before (sequential CFG) | After (batched CFG) |
| --- | --- | --- |
| Step time (s) | 317.11 | 317.54 (+0.1%) |
| Rollout time per step (s) | 161.53 | 159.22 (−1.4%) |
| DiT forwards (ODE + SDE, GPU-s) | 306.92 (246.07 + 60.85) | 288.38 (231.91 + 56.47) |
| Video VAE decode (GPU-s) | 136.69 | 140.58 |
| Recompute / update / sync (s) | 29.57 / 95.67 / 9.91 | 30.89 / 97.12 / 10.05 |
| Per-element mean abs drift | 5.05e-05 | 5.10e-05 |
| Entries over the drift threshold | 169 of 2560 (6.6%, fail) | 177 of 2560 (6.9%, fail) |

- **Speed:** batching trims DiT GPU time by 6.0%, but it barely shows in rollout (−1.4%) and is gone by the step. Each rollout engine still serves one request at a time (the verl-omni DanceGRPO Wan adapter clamps `max_num_seqs` to 1), and VAE decode is untouched.
- **Baseline gate** (`capstan gate`): **passed**, `169 → 177` of `2560` over, `z = 0.45`, `p = 0.328`.
- **Not recommended:** no measurable step speedup. The larger lever is request batching, which needs a batched `forward` in the verl-omni adapter.
