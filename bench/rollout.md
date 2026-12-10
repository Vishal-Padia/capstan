# Qwen-Image rollout transformer

## Where a denoise step goes

`CAPSTAN_PROFILE_ROLLOUT=20` profiles the 20th batched `denoise_step` in each rollout worker with [`capstan/attribution.py`](../capstan/attribution.py), which labels every op with the source line that issued it, and writes `rollout_kernels_<pid>.json` next to the phase timings. Run `rollout-kernels-1`: one training step of the recommended config (step mode, `max_num_seqs=16`, `enforce_eager=True`), 4x NVIDIA H100 80GB HBM3, driver `620.70.06`, verl-omni `81f3b65`, vllm-omni `6039984`. One batched ODE step is about 1.0 s of GPU time; the four workers agree within 0.3 pt:

| Source | Share |
| --- | --- |
| Base linear GEMMs | 61.3% |
| LoRA B (`addmm`, `base_linear.py:188`) | 11.2% |
| LoRA A (`x @ A`, `base_linear.py:179`) | 5.1% |
| Reshape copy before LoRA (`base_linear.py:146`) | 1.6% |
| Gated residuals `x + g * y` | 6.0% |
| Attention (FA3) | 4.9% |
| FA varlen pad/unpad (`utils/fa.py`) | 3.7% |
| GELU | 3.3% |
| Fused QKV norm + RoPE (vllm-omni's CUDA kernel) | 2.8% |

vllm-omni already fuses QK-norm + RoPE and the AdaLN layer norms outside its `reference_precision` path, so unlike the trainer the rollout is GEMM-bound. Running the LoRA adapter separately is the largest piece that is not the base model: about 18% of each step.

## Merged LoRA in rollout (`lora.merge=True`)

verl-omni `81f3b65` already supports `actor_rollout_ref.model.lora.merge=True`: on each sync the trainer streams `bf16(W + scale * B @ A)` per tensor instead of adapter deltas, so the rollout runs one GEMM per layer. It is not bit-exact to running the adapter, so the gate was fixed before the run: the usual paired baseline gate (`p < 0.05` fails).

Run `merge-pair-1`: 4x NVIDIA H100 80GB HBM3, driver `620.70.06`, verl-omni `81f3b65`, vllm-omni `6039984`, both arms step mode + `enforce_eager=True` + FSDP2 + `CAPSTAN_FAST_TRAIN=addmm,qknorm`, one container, 5 steps, first 2 skipped:

| Phase | Adapter | Merged | Speedup |
| --- | --- | --- | --- |
| Rollout | 103.89 s | 91.85 s | **1.13x** |
| Reward | 77.51 s | 79.05 s | |
| Recompute | 24.94 s | 25.22 s | |
| Update | 76.79 s | 77.18 s | |
| Sync | 14.18 s | 12.35 s | 1.15x |
| **Step** | 297.31 s | 285.67 s | **1.04x** |

| | Over 1e-4 | Mean abs drift (step 2) |
| --- | --- | --- |
| Adapter | 122 / 5120 | 4.52e-05 |
| Merged | 109 / 5120 | 4.42e-05 |

Baseline gate passes: `z = -0.87`, `p = 0.807`. Both arms fail the absolute 99% bar, as the eager baseline does.

The rollout gain is close to the ~18% LoRA share above. Sending merged full weights did not slow the sync: it was 1.8 s faster than the adapter path here.
