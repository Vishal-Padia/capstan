# Online per-tensor FP8 rollout (rejected)

1x NVIDIA H200 (143 GB, Modal, driver `620.70.06`, allocated for `gpu="H100"`), `verl-omni` `81f3b65` (`vllm-omni` `6039984`), real Qwen-Image. Run on Dec 1, 2026 with `modal run bench/modal_app.py::run --job fp8-probe --name fp8-probe-4`.

[`fp8_probe.py`](fp8_probe.py) runs 3 rollout configs in one container on one host (16 samples of one OCR prompt, batch 16, fixed seeds, `sde_window_size=5` covering all 5 trained timesteps `t = 1000..673`):

- `bf16-eager`: recommended `v0.1.0` config (`enforce_eager=True`).
- `fp8-eager`: `enforce_eager=True` + transformer-only online FP8 (`{"transformer":{"method":"fp8","activation_scheme":"dynamic"}}`, `vllm-omni`'s `DiffusionFp8Config` using `fp8_per_tensor_static` weights + dynamic activations; text encoder, VAE, and sensitive norm/mod/input/output layers stay in BF16).
- `fp8-compile`: same online FP8 with `torch.compile` enabled (`enforce_eager=False`).

Trainer recompute uses BF16 `diffusers` (`_flash_3_varlen_hub`). Image quality is measured with `Qwen3-VL-8B-Instruct` greedy OCR reward (`"CAPSTAN"`), plus pixel-space PSNR and MAE against `bf16-eager` on the same 16 seeds.

## Speed, drift, and OCR quality

| Config | Max step (s) | Median step (s) | Total denoise (s) | Mean abs drift | Over 1e-4 | Gate vs ref | OCR mean | Exact `'CAPSTAN'` | PSNR vs ref (dB) | MAE (/255) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `bf16-eager` | 0.855 | 0.849 | 9.12 | 2.19e-05 | 2/80 | ref | 0.991 | 15/16 | ref | 0 |
| `fp8-eager` | 0.892 | 0.640 (**1.33x**) | 7.06 | 1.87e-03 (**85x**) | 69/80 | **FAIL** (`p=7.7e-27`) | 0.991 | 15/16 | 11.81 | 44.64 |
| `fp8-compile` | 14.237 | 0.574 (**1.48x**) | 19.54 | 1.83e-03 (**84x**) | 69/80 | **FAIL** (`p=7.7e-27`) | 1.000 | 16/16 | 11.78 | 44.94 |

Model VRAM on load dropped from 52.53 GiB (BF16) to 39.99 GiB (FP8, −12.5 GiB).

## Drift by SDE timestep

| Config | Timestep | Mean signed drift | Max abs drift | Over 1e-4 |
| --- | --- | --- | --- | --- |
| `bf16-eager` | 1000 | −1.7e-06 | 1.14e-05 | 0/16 |
| `bf16-eager` | 928.97 | −1.0e-05 | 3.49e-05 | 0/16 |
| `bf16-eager` | 851.48 | −1.8e-05 | 4.76e-05 | 0/16 |
| `bf16-eager` | 766.62 | −1.6e-05 | 6.22e-05 | 0/16 |
| `bf16-eager` | 673.28 | −4.2e-05 | 1.20e-04 | 2/16 |
| `fp8-eager` | 1000 | −8.3e-05 | 1.85e-04 | 5/16 |
| `fp8-eager` | 928.97 | −4.9e-04 | 7.84e-04 | 16/16 |
| `fp8-eager` | 851.48 | −1.6e-03 | 2.07e-03 | 16/16 |
| `fp8-eager` | 766.62 | −2.6e-03 | 3.31e-03 | 16/16 |
| `fp8-eager` | 673.28 | −4.6e-03 | 5.31e-03 | 16/16 |
| `fp8-compile` | 1000 | −8.4e-05 | 2.13e-04 | 5/16 |
| `fp8-compile` | 928.97 | −4.8e-04 | 6.61e-04 | 16/16 |
| `fp8-compile` | 851.48 | −1.6e-03 | 1.94e-03 | 16/16 |
| `fp8-compile` | 766.62 | −2.6e-03 | 3.23e-03 | 16/16 |
| `fp8-compile` | 673.28 | −4.4e-03 | 4.88e-03 | 16/16 |

## Takeaways

- **Rejected by the gate:** mean abs drift jumps 85x (`2.19e-5` → `1.87e-3`), failing `16/16` samples at every timestep below `t = 1000` and reaching 46x the recipe's `1e-4` PPO clip at `t = 673` (`p = 7.7e-27`).
- **OCR reward missed the visual collapse:** `bf16-eager` generates photorealistic wood and sky, while both FP8 configs collapse into flat, cartoon-like images (`PSNR = 11.8 dB`, `MAE = 44.6 / 255`). Because the text `"CAPSTAN"` remained legible, `Qwen3-VL-8B` scored FP8 at `0.991`–`1.000`. Without the drift gate (or visual inspection), a reward-only check would have shipped a broken sampler.
- **Why:** `DiffusionFp8Config` uses coarse per-tensor weight scaling (`fp8_per_tensor_static`), which crushes outlier channels across 60 MMDiT blocks. Finer-grained (per-channel or block-wise) FP8 or selective BF16 layers would be needed before retrying FP8 on Qwen-Image.
- **Two upstream bugs worked around in [`modal_app.py`](modal_app.py):**
  1. `vllm-omni` (`diffusers_loader.py` `_init_from_load_format`): `load_format="custom_pipeline"` constructs online-FP8 weights on `meta` (with `restore_device=cpu`) and then calls `model.to(target_device)`, raising `NotImplementedError: Cannot copy out of meta tensor`.
  2. `vllm` (`FP8ScaledMMLinearKernel.apply_weights`) / `vllm-omni` (`qwen_image_transformer.py:944`): when `batch_size > 1`, slicing `img_attn_output` from joint `[txt, img]` attention is non-contiguous, and `apply_weights` calls `.view(-1, D)` instead of `.reshape(-1, D)`.

# Finer-grained W8A8 rollout (rejected)

Run with `modal run bench/modal_app.py::run --job fp8-fine-probe --name <name>`: the same harness, prompt, seeds and trainer recompute as above, on 1x H100. Configs (`FP8_FINE_CONFIGS` in [`modal_app.py`](modal_app.py)), all with `enforce_eager=True` and the transformer only:

- `bf16-eager`: reference.
- `fp8-eager`: the rejected per-tensor config, rerun for a same-host comparison.
- `fp8-skip-img-mlp`: per-tensor FP8 with `ignored_layers=["img_mlp"]`, `vllm-omni`'s documented setting for Qwen-Image, which the run above did not use.
- `int8-eager`: online int8 W8A8, per-channel weight scales and dynamic per-token activation scales.
- `int8-skip-img-mlp`: the same with `img_mlp` in BF16.
- `fp8-rowwise`: TorchAO `Float8DynamicActivationFloat8WeightConfig` with `PerRow` weight and per-token activation scales (TorchAO `0.18.0` defaults, fast accumulation on), through `vllm-omni`'s `torchao` method. **Did not load, so it was dropped:** vLLM's online TorchAO path turns the Qwen-Image linear weights into TorchAO tensors before loading, and `vllm-omni`'s Qwen-Image loader then `copy_`s the bf16 checkpoint into them, which TorchAO rejects (`AttributeError: 'Tensor' object has no attribute 'qdata'`).

Block-wise FP8 weights are not in the list: at `vllm-omni` `6039984` its own FP8 method needs a serialized checkpoint for per-channel or block-wise weights on CUDA (online block scaling is ROCm-only).

Pass criteria, fixed on Dec 3, 2026 before the run. A config is a candidate only if it meets all three against `bf16-eager` on the same host:

1. **Drift:** `capstan gate` passes (not significantly more entries over `1e-4`, one-sided p ≥ 0.05).
2. **Image quality:** PSNR vs `bf16-eager` ≥ 30 dB on the same 16 seeds. OCR reward is reported but does not decide, since it scored the collapsed per-tensor images at 0.991.
3. **Speed:** median denoising step ≥ 1.2x faster than `bf16-eager`.

## Result: nothing passes

1x NVIDIA H100 80GB HBM3 (Modal, driver `620.70.06`), `verl-omni` `81f3b65` (`vllm-omni` `6039984`), real Qwen-Image. Run on Dec 3, 2026 as `fp8-fine-probe-1` (the final pass was spawned on the deployed app after a local-client drop cancelled a `modal run`; finished configs were reused from the volume).

| Config | Median step (s) | Speedup | Mean abs drift | Over 1e-4 | Gate vs ref | PSNR vs ref (dB) | MAE (/255) | OCR mean | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `bf16-eager` | 0.858 | ref | 2.92e-05 | 1/80 | ref | ref | 0 | 0.982 | ref |
| `fp8-eager` | 0.652 | 1.32x | 1.86e-03 | 69/80 | **FAIL** (`p=1.2e-27`) | 11.78 | 45.12 | 0.991 | fails drift, quality |
| `fp8-skip-img-mlp` | 0.651 | 1.32x | 1.86e-03 | 69/80 | **FAIL** (`p=1.2e-27`) | 11.79 | 45.09 | 0.991 | invalid (nothing skipped) |
| `int8-eager` | 0.618 | **1.39x** | 7.47e-05 | 23/80 | **FAIL** (`p=5.6e-07`) | 18.70 | 12.71 | 0.991 | fails drift, quality |
| `int8-skip-img-mlp` | 0.619 | 1.39x | 7.47e-05 | 23/80 | **FAIL** (`p=5.6e-07`) | 18.70 | 12.71 | 0.991 | invalid (nothing skipped) |

Drift over `1e-4` by SDE timestep (`t = 1000, 928.97, 851.48, 766.62, 673.28`, 16 entries each):

| Config | Over 1e-4 per timestep | Max abs drift |
| --- | --- | --- |
| `bf16-eager` | 0, 0, 0, 0, 1 | 1.05e-04 |
| `fp8-eager` | 5, 16, 16, 16, 16 | 5.0e-03 |
| `int8-eager` | 0, 1, 3, 8, 11 | 4.68e-04 |

- **No config meets the pre-registered criteria.** Both quantized formats pass the speed bar (1.32x and 1.39x) and fail drift and image quality.
- **int8 W8A8 is 25x closer than per-tensor FP8** (mean drift `7.47e-5` vs `1.86e-3`, 2.6x the bf16 baseline). Per-channel weight and per-token activation scales recover most of what per-tensor FP8 loses, and the images keep the bf16 composition and photographic style (FP8 again turns them into flat cartoons), but textures are visibly sharpened and PSNR is 18.7 dB. Like the bf16 mismatch, its drift grows as denoising proceeds: 11 of 16 entries are over at `t = 673`.
- **The `skip-img-mlp` rows are not a test of skipping `img_mlp`.** vLLM's `is_layer_skipped` matches exact layer names by default, and Qwen-Image's layers are named like `transformer_blocks.N.img_mlp.net.0.proj`, so `["img_mlp"]` skipped nothing: drift matches the unskipped configs to every printed digit. A real test needs the full layer names.
- **Third upstream workaround:** online int8 under `custom_pipeline` materializes weights on the CPU (`Int8OnlineLinearMethod` captures `torch.get_default_device()` as `_load_device` while the model is built on CPU) and then calls the CUDA-only `scaled_int8_quant` (`NotImplementedError ... 'CPU' backend`). The existing loader patch in [`modal_app.py`](modal_app.py) now also sets `_load_device` to the target device.

## Rerun with `img_mlp` actually skipped: still nothing passes

Same host type, driver, and commits as above. Run on Dec 3, 2026 as `fp8-fine-probe-2` (`--job int8-skip-probe`). `int8-skip-img-mlp-full` lists all 240 `img_mlp` linear names (`transformer_blocks.{0..59}.img_mlp.net.0.proj` and `.net.2`, with and without a `transformer.` prefix) in `ignored_layers`.

| Config | Median step (s) | Speedup | Mean abs drift | Over 1e-4 | Gate vs ref | PSNR vs ref (dB) | MAE (/255) | OCR mean | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `bf16-eager` | 0.875 | ref | 2.68e-05 | 0/80 | ref | ref | 0 | 0.991 | ref |
| `int8-eager` | 0.620 | **1.41x** | 7.47e-05 | 23/80 | **FAIL** (`p=1.1e-07`) | 18.86 | 12.52 | 0.991 | fails drift, quality |
| `int8-skip-img-mlp-full` | 0.772 | 1.13x | 4.91e-05 | 12/80 | **FAIL** (`p=1.6e-04`) | 19.63 | 10.68 | 1.000 | fails all three |

Drift over `1e-4` by SDE timestep (`t = 1000, 928.97, 851.48, 766.62, 673.28`, 16 entries each):

| Config | Over 1e-4 per timestep | Max abs drift |
| --- | --- | --- |
| `bf16-eager` | 0, 0, 0, 0, 0 | 9.87e-05 |
| `int8-eager` | 0, 1, 3, 8, 11 | 4.68e-04 |
| `int8-skip-img-mlp-full` | 0, 1, 1, 4, 6 | 3.20e-04 |

- **The skip works this time:** drift falls from `7.47e-5` to `4.91e-5` (1.8x the bf16 baseline, down from 2.8x), and entries over `1e-4` from 23 to 12.
- **It costs most of the speed:** `img_mlp` is where int8 saves the most time, so keeping it in BF16 drops the speedup from 1.41x to 1.13x, under the 1.2x bar. It still fails the gate (`p = 1.6e-4`), and PSNR only moves from 18.9 to 19.6 dB.
- **Verdict:** online W8A8 at `vllm-omni` `6039984` has no setting that passes on Qwen-Image. The configs that keep the speed drift too far, and the one that cuts the drift loses the speed.
