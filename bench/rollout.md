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
