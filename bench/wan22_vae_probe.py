import argparse
import asyncio
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

PROMPT = "A golden retriever running across a sunlit green meadow, shallow depth of field, cinematic lighting."
HEIGHT, WIDTH, NUM_FRAMES, STEPS, CFG, N_SAMPLES = 704, 1280, 9, 10, 5.0, 8


@torch.no_grad()
def generate_latents(model_path, n=N_SAMPLES):
    from diffusers import WanPipeline

    pipe = WanPipeline.from_pretrained(model_path, torch_dtype=torch.bfloat16).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    latents = []
    for i in range(n):
        g = torch.Generator(device="cuda").manual_seed(42 + i)
        out = pipe(
            prompt=PROMPT,
            height=HEIGHT,
            width=WIDTH,
            num_frames=NUM_FRAMES,
            num_inference_steps=STEPS,
            guidance_scale=CFG,
            generator=g,
            output_type="latent",
        ).frames
        latents.append(out.float().cpu())
    del pipe
    torch.cuda.empty_cache()
    return torch.cat(latents, dim=0)


def _denorm(latents, vae):
    z = latents.to(device=vae.device, dtype=vae.dtype)
    mean = torch.tensor(vae.config.latents_mean, device=z.device, dtype=z.dtype).view(1, vae.config.z_dim, 1, 1, 1)
    std = 1.0 / torch.tensor(vae.config.latents_std, device=z.device, dtype=z.dtype).view(1, vae.config.z_dim, 1, 1, 1)
    return z / std + mean


def _to_u8_tchw(video):
    # video: (B, C, T, H, W) in [-1, 1] -> (B, T, C, H, W) uint8
    v = ((video.float().clamp(-1, 1) + 1.0) * 127.5).round().to(torch.uint8)
    return v.permute(0, 2, 1, 3, 4).cpu()


@torch.no_grad()
def bench_decode(model_path, latents, dtype, batch_size, compile_decode, use_slicing):
    from diffusers import AutoencoderKLWan

    vae = AutoencoderKLWan.from_pretrained(model_path, subfolder="vae", torch_dtype=dtype).to("cuda").eval()
    vae.use_slicing = use_slicing
    decode_fn = torch.compile(vae.decode) if compile_decode else vae.decode

    # Warm-up (also captures torch.compile time).
    w_start = torch.cuda.Event(enable_timing=True)
    w_end = torch.cuda.Event(enable_timing=True)
    w_start.record()
    _ = decode_fn(_denorm(latents[:batch_size], vae), return_dict=False)[0]
    w_end.record()
    w_end.synchronize()
    warmup_s = w_start.elapsed_time(w_end) / 1000.0

    times_per_video = []
    videos = []
    for i in range(0, latents.shape[0], batch_size):
        chunk = latents[i : i + batch_size]
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        out = decode_fn(_denorm(chunk, vae), return_dict=False)[0]
        e.record()
        e.synchronize()
        times_per_video.append((s.elapsed_time(e) / 1000.0) / chunk.shape[0])
        videos.append(_to_u8_tchw(out))

    del vae
    torch.cuda.empty_cache()
    return {
        "warmup_s": warmup_s,
        "median_s_per_video": float(np.median(times_per_video)),
        "mean_s_per_video": float(np.mean(times_per_video)),
        "videos": torch.cat(videos, dim=0),
    }


def _psnr_mae(ref_u8, cand_u8):
    a, b = ref_u8.float(), cand_u8.float()
    mae = float((a - b).abs().mean())
    mse = float(((a - b) ** 2).mean())
    psnr = float("inf") if mse == 0 else float(10.0 * np.log10((255.0**2) / mse))
    return psnr, mae


def _save_grid(videos_by_cfg, out_path, cols=4):
    names = list(videos_by_cfg)
    tw, th, pad, label_w = 320, 176, 8, 130
    canvas = Image.new("RGB", (label_w + cols * (tw + pad) + pad, len(names) * (th + pad) + pad), (20, 20, 22))
    draw = ImageDraw.Draw(canvas)
    for r, name in enumerate(names):
        y = pad + r * (th + pad)
        draw.text((12, y + th // 2 - 8), name, fill=(240, 240, 240))
        vids = videos_by_cfg[name]
        for c in range(min(cols, vids.shape[0])):
            # Middle frame of each video.
            frame = vids[c, vids.shape[1] // 2].permute(1, 2, 0).numpy()
            img = Image.fromarray(frame).resize((tw, th), Image.BILINEAR)
            canvas.paste(img, (label_w + pad + c * (tw + pad), y))
    canvas.save(out_path)


async def _score_all(videos_by_cfg, hpsv3_ckpt):
    import os

    os.environ["custom_reward_model_path"] = hpsv3_ckpt
    from verl_omni.utils.reward_score.hpsv3_reward import compute_score_hpsv3

    scores = {}
    for name, vids in videos_by_cfg.items():
        cfg_scores = []
        for i in range(vids.shape[0]):
            res = await compute_score_hpsv3(
                data_source="hpsv3",
                solution_image=vids[i],
                ground_truth=PROMPT,
                extra_info={"media_kind": "video", "fps": 24, "frame_interval": 4},
                max_batch_size=4,
            )
            cfg_scores.append(float(res["score"]))
        scores[name] = cfg_scores
    return scores


def _adv_corr(ref_scores, cand_scores):
    a = np.asarray(ref_scores, dtype=np.float64)
    b = np.asarray(cand_scores, dtype=np.float64)
    if np.std(a) == 0 or np.std(b) == 0:
        return 1.0
    return float(np.corrcoef(a, b)[0, 1])


def run_probe(model_path, hpsv3_ckpt, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Generating {N_SAMPLES} Wan 2.2 latents ({HEIGHT}x{WIDTH}x{NUM_FRAMES}, {STEPS} steps)...", flush=True)
    latents = generate_latents(model_path, N_SAMPLES)

    configs = [
        ("fp32", torch.float32, 1, False, True),
        ("bf16", torch.bfloat16, 1, False, True),
        ("bf16-compile", torch.bfloat16, 1, True, True),
        ("bf16-batch4", torch.bfloat16, 4, False, False),
    ]
    results = {}
    videos_by_cfg = {}
    for name, dtype, bs, comp, slicing in configs:
        print(f"Benchmarking VAE decode: {name}...", flush=True)
        r = bench_decode(model_path, latents, dtype, bs, comp, slicing)
        results[name] = {k: v for k, v in r.items() if k != "videos"}
        videos_by_cfg[name] = r["videos"]

    _save_grid(videos_by_cfg, out_dir / "grid.png")
    print("Scoring decoded videos with HPSv3...", flush=True)
    scores = asyncio.run(_score_all(videos_by_cfg, hpsv3_ckpt))

    ref_vids = videos_by_cfg["fp32"]
    ref_s = results["fp32"]["median_s_per_video"]
    ref_scores = scores["fp32"]

    lines = [
        f"# Wan 2.2 Video VAE Decode Probe ({N_SAMPLES} videos, {HEIGHT}x{WIDTH}x{NUM_FRAMES})\n",
        "Zero policy log-prob drift by construction (VAE decode runs after denoising).\n",
        "| Config | Warmup (s) | Median s/video | Speedup | PSNR vs fp32 (dB) "
        "| MAE (/255) | HPSv3 mean | Max |ΔHPSv3| | Group adv corr r |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    summary = {}
    for name, *_ in configs:
        r = results[name]
        s_vid = r["median_s_per_video"]
        speedup = ref_s / s_vid
        psnr, mae = _psnr_mae(ref_vids, videos_by_cfg[name])
        sc = scores[name]
        max_d = float(np.max(np.abs(np.asarray(sc) - np.asarray(ref_scores))))
        corr = _adv_corr(ref_scores, sc)
        psnr_str = "ref" if name == "fp32" else f"{psnr:.2f}"
        mae_str = "0" if name == "fp32" else f"{mae:.3f}"
        lines.append(
            f"| `{name}` | {r['warmup_s']:.2f} | {s_vid:.3f} | **{speedup:.2f}x** | {psnr_str} | {mae_str} | "
            f"{np.mean(sc):.4f} | {max_d:.5f} | {corr:.6f} |"
        )
        summary[name] = {
            **r,
            "speedup": speedup,
            "psnr": psnr,
            "mae": mae,
            "scores": sc,
            "max_dhpsv3": max_d,
            "r": corr,
        }

    report = "\n".join(lines) + "\n"
    (out_dir / "wan22_vae_probe.md").write_text(report)
    (out_dir / "wan22_vae_probe.json").write_text(json.dumps(summary, indent=2))
    print(report, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--hpsv3", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    run_probe(args.model, args.hpsv3, args.out)


if __name__ == "__main__":
    main()
