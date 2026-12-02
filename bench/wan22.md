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
