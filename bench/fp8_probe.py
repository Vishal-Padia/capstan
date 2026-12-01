import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from capstan.drift import drift_stats, not_worse

TARGET_TEXT = "CAPSTAN"


def _to_pil(tensor):
    return Image.fromarray(tensor.permute(1, 2, 0).cpu().numpy())


def _save_grid(images_by_cfg, out_path, cols=4):
    names = list(images_by_cfg)
    tile, pad, label_w = 512, 8, 150
    w = label_w + cols * (tile + pad) + pad
    h = len(names) * (tile + pad) + pad
    canvas = Image.new("RGB", (w, h), (20, 20, 22))
    draw = ImageDraw.Draw(canvas)
    for r, name in enumerate(names):
        y = pad + r * (tile + pad)
        draw.text((14, y + tile // 2 - 8), name, fill=(240, 240, 240))
        for c, img in enumerate(images_by_cfg[name][:cols]):
            canvas.paste(img, (label_w + pad + c * (tile + pad), y))
    canvas.save(out_path)


def _psnr_mae(ref_u8, cand_u8):
    a = ref_u8.float()
    b = cand_u8.float()
    mae = float((a - b).abs().mean())
    mse = float(((a - b) ** 2).mean())
    psnr = float("inf") if mse == 0 else float(10.0 * np.log10((255.0**2) / mse))
    return psnr, mae


def ocr(reward_model, pairs, out_dir):
    from transformers import AutoProcessor
    from verl_omni.utils.reward_score.genrm_ocr import DEFAULT_GRM_PROMPT, _levenshtein_score
    from vllm import LLM, SamplingParams

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_tensors = {}
    pil_by_cfg = {}
    for item in pairs:
        name, path = item.split("=", 1)
        d = torch.load(path)
        imgs = d["responses"]
        raw_tensors[name] = imgs
        pil_by_cfg[name] = [_to_pil(imgs[i]) for i in range(imgs.shape[0])]

    _save_grid(pil_by_cfg, out_dir / "grid.png")

    processor = AutoProcessor.from_pretrained(reward_model)
    messages = [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": DEFAULT_GRM_PROMPT}]},
    ]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    llm = LLM(
        model=reward_model,
        max_model_len=4096,
        gpu_memory_utilization=0.75,
        enforce_eager=True,
        limit_mm_per_prompt={"image": 1},
    )
    sampling = SamplingParams(temperature=0.0, max_tokens=128)

    all_inputs = []
    index = []
    for name, imgs in pil_by_cfg.items():
        for i, img in enumerate(imgs):
            all_inputs.append({"prompt": prompt, "multi_modal_data": {"image": img}})
            index.append((name, i))

    outputs = llm.generate(all_inputs, sampling_params=sampling)
    texts_by_cfg = {name: [] for name in pil_by_cfg}
    for (name, _), out in zip(index, outputs, strict=True):
        texts_by_cfg[name].append(out.outputs[0].text.strip())

    ref_name = next(iter(raw_tensors))
    results = {}
    for name, texts in texts_by_cfg.items():
        scores = [_levenshtein_score(t, TARGET_TEXT) for t in texts]
        psnr, mae = _psnr_mae(raw_tensors[ref_name], raw_tensors[name])
        results[name] = {
            "ocr_mean": float(np.mean(scores)),
            "ocr_exact": int(sum(s == 1.0 for s in scores)),
            "n": len(scores),
            "psnr_vs_ref": psnr,
            "mae_vs_ref": mae,
            "texts": texts,
            "scores": scores,
        }
    (out_dir / "quality.json").write_text(json.dumps(results, indent=2))
    print("saved quality.json and grid.png")


def _denoise_timings(phases_dir):
    rows = [
        json.loads(line)
        for f in sorted(Path(phases_dir).glob("phases_*.jsonl"))
        for line in f.read_text().splitlines()
        if line.strip()
    ]
    # vllm-omni runs a 1-request warm-up before serving; drop everything through its decode if more encodes follow.
    decodes = [i for i, r in enumerate(rows) if r["phase"] == "rollout/decode"]
    if decodes and any(r["phase"] == "rollout/encode" for r in rows[decodes[0] + 1 :]):
        rows = rows[decodes[0] + 1 :]
    steps = [r["seconds"] for r in rows if r["phase"] in ("rollout/ode_step", "rollout/sde_step")]
    encode = [r["seconds"] for r in rows if r["phase"] == "rollout/encode"]
    decode = [r["seconds"] for r in rows if r["phase"] == "rollout/decode"]
    if not steps:
        return None
    return {
        "n_calls": len(steps),
        "step0_s": max(steps),
        "steady_mean_s": float(np.median(steps)),
        "total_denoise_s": float(sum(steps)),
        "encode_s": float(sum(encode)),
        "decode_s": float(sum(decode)),
    }


def _gpu_label(out_dir):
    host = out_dir / "host.txt"
    if host.exists():
        lines = host.read_text().splitlines()
        if len(lines) > 1 and lines[1].strip():
            return f"1x {lines[1].split(',')[0].strip()}"
    return "1x GPU"


def summary(out_dir, names):
    out_dir = Path(out_dir)
    quality = json.loads((out_dir / "quality.json").read_text())
    ref_name = names[0]
    ref_npz = np.load(out_dir / f"{ref_name}.npz")
    ref_all = drift_stats(ref_npz["rollout"], ref_npz["trainer"])

    lines = [f"# FP8 Rollout Probe ({_gpu_label(out_dir)}, 16 samples, batch 16, sde_window_size=5)\n"]
    lines.append("## Speed, drift, and OCR quality\n")
    lines.append(
        "| Config | Max step (s) | Median step (s) | Total denoise (s) | Mean abs drift "
        "| Over 1e-4 | Gate vs ref | OCR mean | Exact 'CAPSTAN' | PSNR vs ref (dB) | MAE (/255) |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")

    per_t_rows = []
    for name in names:
        tinfo = _denoise_timings(out_dir / f"{name}_phases")
        a = np.load(out_dir / f"{name}.npz")
        s = drift_stats(a["rollout"], a["trainer"])
        g = not_worse(ref_all, s)
        gate_str = "ref" if name == ref_name else f"{'pass' if g['passed'] else 'FAIL'} (p={g['p']:.2g})"
        q = quality[name]
        psnr_str = "ref" if name == ref_name else f"{q['psnr_vs_ref']:.2f}"
        mae_str = "0" if name == ref_name else f"{q['mae_vs_ref']:.2f}"
        if tinfo:
            s0 = f"{tinfo['step0_s']:.3f}"
            steady = f"{tinfo['steady_mean_s']:.3f}"
            tot = f"{tinfo['total_denoise_s']:.2f}"
        else:
            s0 = steady = tot = "n/a"
        lines.append(
            f"| {name} | {s0} | {steady} | {tot} | {s['mean_abs']:.3g} | {s['over_tol']}/{s['n']} | {gate_str} | "
            f"{q['ocr_mean']:.3f} | {q['ocr_exact']}/{q['n']} | {psnr_str} | {mae_str} |"
        )

        ts_arr = np.round(a["timesteps"].astype(np.float64), 2)
        for ts in sorted(set(ts_arr.ravel().tolist()), reverse=True):
            m = ts_arr == ts
            st = drift_stats(a["rollout"][m], a["trainer"][m])
            signed = float(np.mean(a["trainer"][m].astype(np.float64) - a["rollout"][m]))
            per_t_rows.append(f"| {name} | {ts:g} | {signed:.2g} | {st['max_abs']:.3g} | {st['over_tol']}/{st['n']} |")

    lines.append("\n## Drift by SDE timestep\n")
    lines.append("| Config | Timestep | Mean signed drift | Max abs drift | Over 1e-4 |")
    lines.append("| --- | --- | --- | --- | --- |")
    lines.extend(per_t_rows)

    report = "\n".join(lines) + "\n"
    (out_dir / "fp8_probe.md").write_text(report)
    print(report, end="")


def main():
    parser = argparse.ArgumentParser(description="FP8 rollout speed, drift, and OCR quality probe.")
    commands = parser.add_subparsers(dest="command", required=True)
    p_ocr = commands.add_parser("ocr")
    p_ocr.add_argument("--reward-model", required=True)
    p_ocr.add_argument("--out", required=True)
    p_ocr.add_argument("pairs", nargs="+", help="name=path.pt pairs")
    p_sum = commands.add_parser("summary")
    p_sum.add_argument("--out", required=True)
    p_sum.add_argument("names", nargs="+")
    args = parser.parse_args()
    if args.command == "ocr":
        ocr(args.reward_model, args.pairs, args.out)
    else:
        summary(args.out, args.names)


if __name__ == "__main__":
    main()
