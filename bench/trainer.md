# Qwen-Image LoRA trainer update

## Where update time goes: one micro-step on 1x H100

[`train_step.py`](train_step.py): real Qwen-Image weights, LoRA r64 on the recipe's 12 target modules in bf16 (as under verl-omni's FSDP mixed precision), batch 16 CFG pair with gradient, gradient checkpointing, `_flash_3_varlen_hub` attention, latents from a real rollout at timestep index 4. 1x NVIDIA H100 80GB HBM3, driver `620.70.06`, `verl-omni` `81f3b65`. Mean of 5 steps after 2 warm-up. MFU counts forward plus input gradient (2x forward) against 989 TFLOPS bf16 dense; checkpoint recompute is not counted as useful.

| Variant | Time per step | Speedup | Useful MFU | GEMM share | Elementwise share |
| --- | --- | --- | --- | --- | --- |
| PEFT LoRA | 5.973 s | ref | 16.2% | 43.1% | 49.7% |
| `addmm` LoRA | 5.548 s | 1.08x | 17.4% | 48.4% | 43.8% |
| per-block `torch.compile` | 4.216 s | 1.42x | 22.9% | 64.5% | 24.2% |
| `addmm` + compile | 4.007 s | 1.49x | 24.1% | 69.6% | 18.6% |

Half the GPU time in the stock update is elementwise kernels, not GEMMs. PEFT's LoRA runs the scale and the add over the full activation as separate kernels; `CAPSTAN_FAST_TRAIN=addmm` folds both into the epilogue of one `torch.addmm`, the same trick Unsloth uses.

## End to end: 4x H100, paired in one container

`modal run bench/modal_app.py::run --job fast-train-pair`, 4x NVIDIA H100 80GB HBM3, driver `620.70.06`, `verl-omni` `81f3b65`, step mode with `enforce_eager=True`, 5 steps, timings averaged over steps 3–5. Drift gate fixed on Nov 29, 2026 (one-sided two-proportion z-test against the paired base, `p < 0.05` fails). Run on Dec 7, 2026.

| Arm | Update | Step | Over `1e-4` | Gate vs base |
| --- | --- | --- | --- | --- |
| base (FSDP1, PEFT) | 137.10 s | 366.60 s | 102 / 5120 | ref |
| FSDP2 + `addmm` | 92.44 s (**1.48x**) | 322.88 s (**1.14x**) | 113 / 5120 | **passes**, `p = 0.224` |
| FSDP2 + trainer compile | 96.89 s | 328.83 s | 324 / 5120 | **fails**, `p = 2.2e-28` |
| FSDP2 + trainer compile + Inductor `emulate_precision_casts`¹ | 95.03 s | 331.77 s | 347 / 5120 | **fails**, `p = 1.5e-32` |

- `addmm` needs FSDP2 (`actor_rollout_ref.actor.strategy=fsdp2`). verl's FSDP1 LoRA wrap policy makes every LoRA linear its own FSDP unit, so its weight is only gathered inside its own forward; the patch detects this and falls back to PEFT. The training log prints `capstan: LoRA forward path: addmm` when it is active.
- verl-omni's trainer regional compile (`actor_rollout_ref.model.use_regional_compile=True`) is rejected: it is no faster than FSDP2 + `addmm` end to end, and triples the entries over threshold. Rounding compiled intermediates like eager (`emulate_precision_casts`) does not fix it. The 1.42x it gives the isolated micro-step does not carry over.
- Not separated: this run has no FSDP2-only arm, and base update time differs between containers (113.18 s in an earlier pair on the same image, where FSDP2 alone gave 94.11 s), so how much of the 1.48x is FSDP2 and how much is `addmm` is not measured.

¹ Run with a since-removed `CAPSTAN_FAST_TRAIN=emulate` option that set `torch._inductor.config.emulate_precision_casts = True` in the trainer workers; its log confirmed the setting took effect.

## Fused QK RMSNorm + RoPE (`CAPSTAN_FAST_TRAIN=addmm,qknorm`)

### Where the remaining time goes

[`elementwise.py`](elementwise.py) runs blocks 0, 30 and 59 forward and backward on real activations (batch 16, `addmm` LoRA, FA3, no checkpointing) and labels every op with the source line that issued it; backward ops take the forward line from anomaly mode's traceback. 1x NVIDIA H100 80GB HBM3, driver `620.70.06`, diffusers `0.43.0`, torch `2.14.0+cu130`. Share of block 30's GPU time (blocks 0 and 59 within 0.1 pt):

| Source | Share |
| --- | --- |
| GEMMs (base + LoRA) | 46.5% |
| QK RMSNorm (`normalization.py:517–524`) | 19.7% |
| RoPE (`transformer_qwenimage.py:137–141`) | 6.4% |
| Attention | 6.0% |
| adaLN modulate | 3.4% |
| `addmm` grad-x add | 3.3% |
| GELU | 2.6% |
| gated residuals | 2.4% |
| varlen packing | 2.3% |

The QK RMSNorm and the RoPE after it run back to back on the same tensors, as a chain of separate casts, squares, reductions and multiplies.

### The kernel

[`capstan/qk_norm_rope.py`](../capstan/qk_norm_rope.py) fuses each QK RMSNorm with its RoPE into one Triton kernel for forward and one for backward. Each step rounds where eager rounds, so the result is bit-identical to eager, not merely close. Two details depend on how the PyTorch build was compiled and are hardcoded from measurement: the add order of the mean over `head_dim` (32 threads each sum 4 adjacent values, then fold halves), and which product nvcc fused into an fma in the complex multiply. `python -m capstan.qk_norm_rope` re-measures them and fails if they no longer match.

The bit-exact check (`elementwise.py --patch capstan.qk_norm_rope:install`) runs attention through the deterministic math backend, since FA3's backward differs run to run, and requires every output and gradient to match eager exactly. Its `--selftest` passes a same-math rewrite and catches an fp32-intermediate variant.

### Results

Bit-exact on blocks 0, 30 and 59 (outputs, input grads, all LoRA weight grads). Block forward + backward with FA3: 32.68 → 25.04 ms (block 0), 32.80 → 24.98 ms (block 30), 32.78 → 25.33 ms (block 59).

One trainer micro-step ([`train_step.py`](train_step.py), same setup as above with checkpointing, one container):

| Variant | Time per step | Useful MFU | Bit-exact to eager |
| --- | --- | --- | --- |
| PEFT LoRA | 5.997 s | 16.1% | yes |
| `addmm` | 5.606 s | 17.2% | no (passes drift gate) |
| `addmm` + fused QK norm/RoPE | 4.397 s | 21.9% | yes, vs `addmm` |
| `addmm` + per-block `torch.compile` | 4.022 s | 24.0% | no (fails drift gate) |

End to end, `modal run bench/modal_app.py::run --job qknorm-pair`: 4x NVIDIA H200 143GB, driver `620.70.06`, `verl-omni` `81f3b65`, step mode with `enforce_eager=True`, FSDP2, 5 steps, steps 3–5, both arms in one container. Run on Dec 8, 2026.

| Arm | Update | Recompute | Step | Over `1e-4` | Gate |
| --- | --- | --- | --- | --- | --- |
| FSDP2 + `addmm` | 85.78 s | 27.89 s | 302.47 s | 113 / 5120 | ref |
| FSDP2 + `addmm` + fused QK norm/RoPE | 73.05 s (**1.17x**) | 24.58 s (**1.13x**) | 290.41 s (**1.04x**) | 93 / 5120 | **passes**, `p = 0.92` |

The over-threshold counts differ although the trainer is bit-exact because the rollout side does not reproduce run to run. This arm ran on H200 where the `addmm` pair above ran on H100, so the two pairs are not combined into one number here.
