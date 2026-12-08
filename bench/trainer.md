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
