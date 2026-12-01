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
