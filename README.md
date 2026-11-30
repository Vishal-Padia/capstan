# capstan

Measure, verify, and speed up the rollout step of RL post-training for flow and diffusion models.

Capstan sits on top of the RL framework you already run. It does not own the algorithm. Today it owns three questions about one training step: where did the GPU time go, do rollout and trainer numerics still agree, and can rollout be made cheaper without breaking that agreement.

## The problem

RL post-training of a flow model is a loop: sample trajectories from the current policy (rollout), score them, recompute the per-step log-probabilities on the trainer, take a gradient step, push weights back to the sampler. Rollout is the expensive part: every image takes 10 denoising steps through the full model, two forward passes each with classifier-free guidance. How large a share of step time that is, the profiler measures.

Making rollout faster is only safe if the sampler and the trainer still compute the same log-probabilities for the same trajectory. They run different kernels, different fusions, sometimes different precisions. When they disagree, the samples come from a different policy than the one the trainer thinks it is updating, so training quietly goes off-policy. If the trainer skips its own recompute and uses the sampler's log-probs directly, the importance ratios themselves are wrong. Either way the policy can learn to exploit the gap instead of the reward. So a speedup number without a drift number is not a result.

Frameworks like verl-omni, verl, prime-rl, SkyRL and TRL own the algorithm. Capstan does not replace them.

## What is in this repo today

This is a proof of concept on one model, one framework, one GPU configuration.

| Deliverable | What it does | Output |
| --- | --- | --- |
| Profiler | Splits one MixGRPO step into rollout, reward, trainer recompute, trainer update, weight sync, and everything else, idle included. Inside rollout, splits text encoding, ODE steps, SDE-window steps and VAE decode. `capstan report` turns a recorded run into the tables. | [bench/profile.md](bench/profile.md) |
| Numerics check | Records rollout log-probs for the SDE-window steps, recomputes them on the trainer for the same trajectory, reports the drift. Also checks whether rollout log-probs change with batch size. Pass threshold, fixed before the first real run: \|ratio − 1\| ≤ 1e-4 (dimensionless, about 1e-4 nats of per-element log-prob drift) for at least 99% of (sample, SDE step) entries. 1e-4 is the recipe's own PPO clip window (`diffusion_loss.clip_ratio`): drift that large moves the ratio as far as one policy update is allowed to. The stock recipe already fails it, because rollout and trainer run two different bf16 transformer implementations ([bench/consistency.md](bench/consistency.md)), so an optimisation is also judged against a paired baseline run on the same host. The baseline gate, fixed on Nov 29, 2026 (after the batching and eager runs below, which it was checked against afterwards): the optimisation fails if it has significantly more entries over 1e-4 than its baseline (one-sided two-proportion z-test, p < 0.05). `capstan gate <before> <after>` checks it. | [bench/drift.md](bench/drift.md) |
| Optimisations | Chosen from the profile, not before it. Measured with the profiler, gated by the numerics check. Two so far: batched rollout and rollout without torch.compile. | [bench/before_after.md](bench/before_after.md) |

Baseline it builds on: verl-omni, Flow-GRPO / MixGRPO, Qwen-Image, OCR LoRA recipe, 10-step trajectory, 2-step SDE window, random window strategy.

Run it. The steps are manual because installing verl-omni and downloading the models depend on the machine.

1. Install verl-omni at commit `81f3b65` with its [installation guide](https://github.com/verl-project/verl-omni/blob/main/docs/start/install.md), plus `uv pip install -e ".[ocr]"`, and build the OCR dataset into `$WORKSPACE/data/ocr/qwen_image/` with its `examples/flowgrpo_trainer/data_process/qwenimage_ocr.py`.
2. Clone Capstan (the run script lives in `bench/`) and install it into the same environment (Python ≥ 3.11; `uv pip` needs an active venv): `git clone https://github.com/Vishal-Padia/capstan && uv pip install -e capstan`. For the CLI alone, `uv pip install git+https://github.com/Vishal-Padia/capstan` works too.
3. From the verl-omni repo root, run the MixGRPO recipe through Capstan. [`bench/run_mixgrpo.sh`](bench/run_mixgrpo.sh) is verl-omni's `examples/mixgrpo_trainer/qwen_image/run_qwen_image_ocr_lora_mixgrpo.sh` with three changes: it runs through `capstan run`, turns on sampler log-probs (`calculate_log_probs=True`) so the drift check has both sides, and stops after 12 steps (`STEPS=5` for the numbers below) with no checkpoints, validation or W&B.

```bash
STEPS=5 bash /path/to/capstan/bench/run_mixgrpo.sh
```

4. Turn the run into tables: `capstan report runs/mixgrpo`. It leaves the first 2 training steps out of the profile as warm-up (`--skip N` to change that) and writes `profile.md` and `drift.md` into the run directory, replacing any there (`--out DIR` to write elsewhere).
5. To judge an optimisation, record a baseline run and an optimised run on the same host, then: `capstan gate runs/before runs/after`.

Recordings land in `runs/mixgrpo/`: one `phases_<pid>.jsonl` per process, and one `logprobs_step<step>_pid<pid>.npz` per training step.

Or run it on [Modal](https://modal.com), without installing verl-omni or downloading models locally. You need the Modal CLI, logged in (`pip install modal && modal setup`), and a clone of this repo. [`bench/modal_app.py`](bench/modal_app.py) builds the same environment (verl-omni `81f3b65`, vllm 0.33) and keeps models, data and runs on a Modal volume named `capstan-models`, created on first use. Run `stage` once before any other job, `dry` included: every job reads the OCR dataset it builds. Both models are public, so no Hugging Face token is needed.

```bash
modal run bench/modal_app.py::stage                                  # download Qwen-Image, Qwen3-VL-8B, build the OCR dataset
modal run bench/modal_app.py::run --job dry                          # tiny random-weight models on one A10G or A10, 3 steps, ~8 min; checks recording only
modal run bench/modal_app.py::run --job batch-invariance             # real Qwen-Image on one H100, batch 1 vs 16
modal run bench/modal_app.py::run --job mixgrpo --name baseline      # the recipe on 4x H100
modal run bench/modal_app.py::run --job mixgrpo-pair --name paired  # request then step mode, same 4x H100 host
modal run bench/modal_app.py::run --job eager-pair --name eager     # step mode with and without torch.compile, same host
```

Each run is saved under `runs/<name>` on the volume and downloaded to `logs/<name>/` (full log, timings, log-probs, reports) when it finishes; `--name` defaults to the job and a timestamp. These reports are written in the container, so you don't need Capstan installed locally to read them. The `dry` job's reports average all 3 steps (`--skip 0`); to regenerate them locally, run `capstan report logs/<name> --skip 0 --out <dir>`. Every run also saves `host.txt` (GPUs, driver, clocks, CPU), since hosts behind the same GPU type differ, and a before/after is only fair on one host. For a run started with `--detach`, `modal run bench/modal_app.py::fetch --name <name>` downloads it afterwards. If the local client loses its connection, Modal cancels the job; for the hour-long 4x H100 jobs on a flaky connection, `modal deploy bench/modal_app.py`, start the function with `modal.Function.from_name("capstan", "mixgrpo_pair").spawn(name, 5, "eager")` (or the job you want), and `fetch` it when it finishes. `--step-mode` on `dry` and `mixgrpo` turns on batched rollout (`step_execution=True`, `max_num_seqs=16`).

## Results

First results, on Qwen-Image OCR LoRA with MixGRPO, verl-omni `81f3b65`:

- **Profile** (4x H100, stock recipe, request mode): rollout is 58% of a 758 s training step, then update 20%, reward 14%, recompute 5%, weight sync 3%. Inside rollout, transformer forwards are 97% of GPU time; text encoding and VAE decode are under 3% together. Details in [bench/profile.md](bench/profile.md).
- **Rollout vs trainer drift** (same run): **fails** the threshold. 7.2% of (sample, SDE step) entries have |ratio − 1| > 1e-4 against the 1% allowed. Drift grows as denoising proceeds: negligible at the high-noise steps, past the recipe's own PPO clip for 44% of samples at t = 673. This is the stock recipe before any optimisation. Details in [bench/drift.md](bench/drift.md).
- **Batched rollout, the first optimisation** (4x H100, request mode vs step mode with `max_num_seqs=16`, both in one container on one host): rollout 295 → 104 s per step (**2.83x**), the whole step 533 → 345 s (**1.54x**). Drift is unchanged: both fail the absolute threshold by the same amount, timestep by timestep, so batching adds no drift of its own (baseline gate: 321 → 304 of 5120 over, p = 0.76, passes). Hosts behind the same GPU type differ (the identical request-mode recipe ran at 758 s/step on another host), so before/after runs share one container. Details in [bench/before_after.md](bench/before_after.md).
- **No torch.compile in rollout** (4x H100, step mode with and without `enforce_eager=True`, one host): no speed cost (rollout 104.7 → 102.8 s, step 363.5 → 358.3 s), and 3.2x fewer entries over the drift threshold (6.6% → 2.05%; the baseline gate passes). It still fails the absolute 1% bar; the rest comes from running two different bf16 transformer implementations. **Recommended rollout config:** step mode with `max_num_seqs=16` and `enforce_eager=True`. Details in [bench/before_after.md](bench/before_after.md) and [bench/consistency.md](bench/consistency.md).
- **Batch invariance** (1x H100, step mode): the sampler's log-probs for the same trajectories differ by at most 1.19e-07 per element between batch size 1 and 16, one float32 rounding step. Details in [bench/drift.md](bench/drift.md#batch-invariance).

Every real run reports, in `bench/`:

- rollout share of step time, and rollout and step time before and after the optimisation
- log-prob drift between BF16 rollout and BF16 trainer, as mean and max per-element absolute difference
- the importance ratio exp(trainer minus rollout) at p50 and p99, and how many entries are over the threshold
- batch invariance: the largest drift for the same trajectory at two batch sizes
- mean training reward per step, before and after (a sanity check that training behaves alike, not a held-out evaluation)
- GPU, VRAM, card count, and the verl-omni commit

Two notes on reading the numbers:

- Drift is reported per latent element. verl-omni's per-step log-prob is already a mean over the latent, not a sum, so the drift of one sample at one SDE-window step is exactly what enters the importance ratio: exp(trainer minus rollout), trainer in the numerator. "Max" means the largest drift over all samples and SDE-window steps; the per-element differences inside one latent are never materialised.
- Weight sync looks negligible in the profile because this is a LoRA run. That is a LoRA artifact, not a claim that sync is cheap for full-parameter training.

## Scope and roadmap

Listing something here means roadmap, not working code.

- Today: flow and diffusion image models, one framework integration (verl-omni), one GPU configuration
- Next: diffusion and flow video models
- Next: streaming audio and TTS models
- Next: state-space models
- Next: FP8 and FP4 rollout paths gated by the same numerics check
- Next: a rollout engine and weight-sync path of its own; today both are verl-omni's and vllm-omni's
- Next: adapters for verl, prime-rl, SkyRL and TRL

## Non-goals

- Not a new RL algorithm
- Not a replacement for verl-omni, verl, prime-rl, SkyRL or TRL
- Not an inference server for autoregressive text LLMs; vLLM and SGLang already cover that, including their RL weight-sync and consistency work

## Status and limitations

Early proof of concept, single author. It has run end to end on real Qwen-Image OCR LoRA training on 4x H100 (Modal, verl-omni `81f3b65`, 5 steps) for the profile and drift above, on 1x H100 for batch invariance and the consistency and per-block checks, and on tiny random-weight models on one A10 or A10G to check the recording. Untested: any other model, framework or GPU, full-parameter training, multi-node, runs longer than 5 steps, and reward on a held-out prompt set. The run steps have only been followed by the author. Two changes have been measured, batched rollout and turning off torch.compile in rollout, each on one host pair; neither may transfer to other recipes or hardware.

## Why build this

RL post-training for image, video and audio models runs on hand-rolled sampling loops, and most of the GPU bill goes to generating samples. Nobody measures where that money goes, or checks that a faster sampler still trains the same policy. Capstan does both, so making rollout cheaper never costs training signal.

## Credits

A huge thank you to [Modal](https://modal.com) for giving us a generous amount of credits to experiment and build Capstan.

Built on [verl-omni](https://github.com/verl-project/verl-omni) and [vllm-omni](https://github.com/vllm-project/vllm-omni). Algorithms: [Flow-GRPO](https://arxiv.org/abs/2505.05470) and [MixGRPO](https://arxiv.org/abs/2507.21802). Two pieces of the numerics check are borrowed from the vLLM team's train-inference consistency work ([Nov 2025](https://vllm.ai/blog/2025-11-10-bitwise-consistent-train-inference), [Oct 2026](https://vllm.ai/blog/2026-10-14-train-inference-consistency)): the batch-invariance check, and reporting the rollout-vs-trainer log-prob difference directly. Their work makes the two bitwise identical; Capstan only measures how far apart they are.

## License

[Apache 2.0](LICENSE)
