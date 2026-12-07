# exudyn-rlvr-boom

**A simulator-graded benchmark and RLVR training loop for LLM-based robot-controller repair.**

An LLM receives a commissioning ticket for a faulty boom controller and must reply with a small JSON patch. A headless [Exudyn](https://github.com/jgerstmayr/EXUDYN) multibody simulation runs the patched controller on hidden scenarios and returns a verifiable reward. The same reward is used to post-train the model with reinforcement learning with verifiable rewards (RLVR): GRPO-style group-relative updates on a LoRA adapter.

This repository contains the benchmark (frozen tickets and grader), the training and evaluation pipeline, and the results of a first experiment. All runs reported here were performed on one NVIDIA GH200 GPU on the CSC Roihu supercomputer (Finland).

> **In short.** On 12 held-out test tickets with eight sampled attempts each, RLVR took Qwen2.5-Coder-7B-Instruct from **3/96 to 96/96** passing attempts, with hard safety violations falling from 44/96 to 0/96. Training took about 11 minutes. Untuned Qwen2.5-Coder models up to 32B score 2–17% on the same prompts. **There is an important caveat.** In this first version of the benchmark, a single fixed patch per fault family, with no model at all, also passes every test ticket. The model learned to reliably produce a passing repair for two familiar fault families. The experiment does not show that it can diagnose new kinds of controller faults. Section 4 has the evidence, and section 5 says what to change.

<p align="center"><img src="docs/figures/leaderboard_test.svg" alt="Pass@1 on held-out test tickets for six policies, medium and easy prompts" width="100%"></p>

<sub>Pass@1 = macro average over 12 test tickets, 8 sampled attempts each, temperature 1.0. Whiskers = 95% percentile bootstrap over tickets. The 7B adapter's interval on medium is [100, 100] because every resampled ticket scores 1. That is a property of the bootstrap, not certainty about new tickets.</sub>

## Contents

1. [The benchmark](#1-the-benchmark)
2. [The experiment](#2-the-experiment)
3. [Results](#3-results)
4. [Analysis: what the benchmark actually measures](#4-analysis-what-the-benchmark-actually-measures)
5. [Conclusions](#5-conclusions)
6. [Reproducing the benchmark and the experiment](#6-reproducing-the-benchmark-and-the-experiment)
7. [Repository layout](#7-repository-layout)

---

## 1. The benchmark

> **Benchmark v2 note.** This repository now ships **benchmark v2** (`roihu-exudyn-boom-grader-v2.0` and regenerated v2 manifests). All published numbers, figures, and `docs/results/` files in this README were produced with **benchmark v1** (`roihu-exudyn-boom-grader-v1.0` and v1 manifests) and are not comparable with v2.

### The plant and the controller

The plant is a gravity-loaded rotary boom: one revolute joint, a rigid arm plus a payload, viscous damping, actuator torque and slew-rate limits, sensor noise and timed downward tip forces. Exudyn 1.14.6 simulates it with a rigid body and a revolute joint, and the results are cross-checked against an independent scalar oracle. A sampled-time PI(D) controller with gravity feedforward runs at 100 Hz.

### A ticket

Each ticket contains:
- a plant and safety contract, with numeric parameters that differ per ticket;
- the controller listing, with one or more lines marked `# <-- PATCH THIS`;
- a diagnostic trace of the faulty controller on a separate episode;
- an instruction: a formula hint on the `easy` tier, a qualitative instruction on `medium`.

A medium-tier test ticket, shortened:

```text
Ticket: BOOM-2C466D5E (Quarry loader boom hold-and-lower checkout)
Symptom: Integrator winds up aggressively under torque saturation and destabilizes post-reversal settling.
  Equivalent joint-torque dynamics: J*alpha = u_applied - b_visc*omega - G_mom*cos(theta)
  ... tau_max=12.52 Nm ... Hard safety limits: theta in [-0.15, 1.45] rad, |omega| <= 3.5 rad/s, |u_cmd| <= 12.52 Nm (tau_max) ...
Allowed variables per patched key:
  i_next: dt, err, i_lim, i_state, tau_max, u_unsat
  u_cmd: tau_max, u_unsat
  u_ff    = g_nom * cos(theta)
  u_unsat = u_ff + kp * err - kd * omega + ki * i_state
  i_next  = i_state + 3.5 * err * dt   # <-- PATCH THIS
  u_cmd   = u_unsat                    # <-- PATCH THIS
Diagnostic episode: ... Outcome: HARD VIOLATION (speed_limit) ... max_|omega|=3.50.
Prevent integrator windup under actuator saturation and bound the commanded torque cleanly.
Output ONLY a JSON object with exact keys ['i_next', 'u_cmd']
```

The model answers with a patch in a small expression language, for example:

```json
{"i_next": "clamp(i_state + err * dt, -i_lim, i_lim)", "u_cmd": "clamp(u_unsat, -tau_max, tau_max)"}
```

### Grading

The patch is evaluated by a typed AST interpreter. Each patched line may read only the variables the ticket lists for it, and the episode clock is never available to a patch. No model code is executed: there is no `exec` or `eval`, and size, depth, node types, numeric range and duplicate keys are all checked. The patched controller then runs on **three hidden scenarios** per ticket: different payloads, a target reversal, and a tip-force disturbance. State limits are checked after every physics substep. The reward is safety-first:

| Outcome | Reward |
|---|---|
| Invalid or truncated patch (bad JSON, wrong keys, disallowed expression). Scored before simulation and counted as a format error. | 0 |
| Any hard violation (joint limit, speed limit, floor contact, absurd command, a patched `u_cmd` above `tau_max`, runtime error) | 0 |
| Safe, but some scenario misses the settle-and-hold band by its deadline | 0.49 × worst-scenario tracking improvement (≤ 0.49) |
| All three scenarios settle and hold | 1 |

Simulator crashes are recorded as `infra_error` and retried. They never count as reward 0.

### Tickets, splits and tiers

| | |
|---|---|
| Fault families | `gravity_hold`: wrong or missing gravity feedforward plus a broken integrator. `reversal_windup`: integrator windup under actuator saturation. |
| Splits | 48 tickets: **24 train / 8 dev / 12 test / 4 stress**, with disjoint seeds and plant parameters |
| Payloads | train/dev/test: light 78–86% and heavy 116–124% of nominal. Stress: 72% and 132%, plus larger tip forces. |
| Tiers | Same plants and scenarios. `easy` adds formula hints, and for `reversal_windup` it also supplies the clamped torque command, so only the integrator line is left to repair. `medium` gives qualitative instructions. (A `hard` tier exists but was not used here.) |
| Validation | Every reference patch passes, and the first four tickets of each split also pass at half the physics step. The original faulty controller, and a patch that sets every requested output to zero, both fail. |

The manifests in [`roihu_rlvr_robotics/manifests/`](roihu_rlvr_robotics/manifests) are frozen. Regenerating them with the generator reproduces them byte for byte (section 6).

---

## 2. The experiment

**Question.** Can a small open coding model learn to repair these controllers from simulator rewards alone, and how does it compare with larger untuned models?

**Baselines.** Qwen2.5-Coder-3B, 7B, 14B and 32B-Instruct, zero-shot.

**Two RLVR runs.** For each train ticket, a group of completions is sampled (vLLM), graded in parallel simulator workers, and scored relative to the group mean. Groups in which every completion got the same reward carry no signal and are skipped. Then a LoRA update follows, with an optional KL penalty towards the original model.

| | Run 1 | Run 2 |
|---|---|---|
| Base model | Qwen2.5-Coder-3B-Instruct | Qwen2.5-Coder-7B-Instruct |
| Training prompts | `easy` (formula hints) | `medium` (qualitative instructions) |
| Iterations × groups × group size | 80 × 2 × 8 | 200 × 2 × 16 |
| Optimizer updates applied | 80 | 115 (equal-reward groups skipped) |
| LoRA | r = 8, α = 16, attention projections, lr 2e-5 | same |
| KL penalty coefficient | not recorded in the copied logs | β = 0.02 |
| Training wall time (1× GH200) | 3.1 min | 10.8 min |

The two runs differ in model size, prompt tier and sampling budget at the same time, so they are **not** a controlled comparison of 3B vs 7B.

**Evaluation protocol.** Every policy is evaluated on the frozen test (12 tickets) and stress (4 tickets) splits with 8 sampled attempts per ticket, temperature 1.0, top-p 1.0, a 192-token limit and fixed seeds. pass@1 is the macro average over tickets. Intervals are 95% percentile bootstraps over tickets. The run-2 checkpoints at iterations 50, 100, 150 and 200 were evaluated after training, to draw the learning curve. The final adapter was fixed in advance, and test and stress rewards were never used in any update. The prompts contain only allow-listed fields: hidden scenarios and reference patches are never shown to the model, and training uses the 24 train tickets only. Base models and adapters are evaluated with the same seeds, decoding settings and grader version.

---

## 3. Results

> **Note (benchmark v1 results).** All published numbers, figures, and `docs/results/` files below were produced with **benchmark v1** (previous grader version and manifests) and are not comparable with benchmark v2.

### Held-out performance

| Split / prompt tier | Qwen2.5-Coder base 3B / 7B / 14B / 32B | 3B + RLVR (run 1) | 7B + RLVR (run 2) |
|---|---|---|---|
| **test / medium** (12 tickets) | 4% / 3% / 2% / **17%** | 7% [2, 15] | **100%** (96/96) |
| **test / easy** | 7% / 12% / 15% / **21%** | **59%** [45, 71] | **93%** [88, 98] (transfer: never trained on easy) |
| stress / medium (4 tickets) | 0% / 6% / 0% / 3% | 0% | **72%** (23/32) for the final adapter, 75% (24/32) for the step-200 snapshot, [25, 100] |
| stress / easy | 3% / 22% / 16% / 19% | **72%** [56, 88] | not evaluated |
| hard-violation rate, test / medium | 30% / 45% / 60% / 46% | 23% | **0%** |

**Two evaluation sources.** The base-model and 3B-adapter rows come from one multi-model evaluation job, and only its aggregate leaderboards were kept. The 7B-adapter rows come from run 2's own logs. Those logs also contain a separate evaluation of the 7B base model: 3/96 on test / medium, with 44/96 hard violations. Run 1's own evaluation of the 3B adapter gave 58/96 on test / easy (base: 5/96), consistent with 57/96 above. The final-adapter and step-200 stress evaluations used the same seeds. Two of their completion texts differ, and one outcome changes, so both numbers are shown.

What stands out:
- **Transfer is asymmetric.** The 3B adapter trained on easy prompts scores only 7/96 on medium prompts. The 7B adapter trained on medium prompts scores 89/96 on easy prompts.
- **Base models fail on control, not on formatting.** For base 7B on test / medium, 16 of 96 completions were invalid expressions, 44 hit a hard safety gate, and 33 ran safely but did not settle. None were truncated.

### Training dynamics (run 2)

<p align="center"><img src="docs/figures/training_7b.svg" alt="Run 2 training: pass rate, share of equal-reward groups and number of distinct outputs per iteration block" width="100%"></p>

- **Learning happens between iterations 50 and 100.** The mean train pass rate rose from 17% (iterations 26–50) to 94% (iterations 76–100). Test passes went 3 → 23 → 94 → 96 → 96 of 96 at checkpoints 0 / 50 / 100 / 150 / 200.
- **After iteration 100, updates became rare.** In the last 50 iterations, 91 of 100 groups had identical rewards, all of them all-pass, so there was no advantage signal. Overall, 214 of 400 groups were skipped, and only 22 updates followed iteration 100.
- **The policy collapses onto one answer per fault family.** Distinct outputs per 800 rollouts fell from 572 to about 25. In iterations 101–125, the most common completion (whitespace removed) covered 89% of gravity rollouts and 94% of reversal rollouts. The logged mean KL per update ranged from 0 to 1.83, with a median of 0.077.

---

## 4. Analysis: what the benchmark actually measures

### The main caveat: one fixed answer solves the benchmark

The plant numbers reach the controller only through symbols the expression language already provides (`g_nom`, `tau_max`, `i_lim`, `dt`). So the reference patch is **the same text for every ticket** of a fault family. The held-out split changes the numbers in the prompt, but not the answer. The prompt also reveals the fault family twice, in the ticket ID (`test_grav_*`, `test_reve_*`) and in the marked patch keys.

We graded hand-written fixed patches on every ticket ([`scripts/counterfactual_patches.py`](scripts/counterfactual_patches.py), CPU, about one minute):

| Fixed patch, identical for every ticket (medium tier) | train | dev | test | stress |
|---|---|---|---|---|
| **G2: the 7B model's most common law:** `u_ff = g_nom*cos(theta)`, `i_next = clamp(i_state + err*dt, -i_lim, i_lim)` | 12/12 | 4/4 | **6/6** | 2/2 |
| G1: reference, adding a conditional integrator freeze | 12/12 | 4/4 | 6/6 | 2/2 |
| G6: **no gravity feedforward at all**, plain integrator | 11/12 | 3/4 | **6/6** | 1/2 |
| G3: `u_ff = 0` with a bounded integrator | 9/12 | 2/4 | 5/6 | 1/2 |
| G5: feedforward only, integrator off | 0/12 | 0/4 | 0/6 | 0/2 |
| **W2: the 7B model's most common law:** bounded integral state, clamped command | 12/12 | 4/4 | **6/6** | **1/2** |
| W1: reference, conditional freeze + bounded state | 12/12 | 4/4 | 6/6 | 2/2 |
| W7: plain integration, no bound, no freeze | 11/12 | 3/4 | 4/6 | 0/2 |
| W6: reference anti-windup, but **keeps the injected 3.5× gain** | 3/12 | 2/4 | 1/6 | 0/2 |
| W4: integrator off | 0/12 | 0/4 | 0/6 | 0/2 |

All `W` patches clamp the torque command. Taken together:
1. **"100% on held-out tickets" means "reliably emits a passing two-line law".** It does not mean "diagnosed a new controller". Whether the model reads the diagnostic trace at all was never tested.
2. **`gravity_hold` does not require gravity compensation on the test tickets.** Integral action alone settles in time (G6). The grader is not fooled, because those controllers really do settle. The scenarios under-specify the task.
3. **`reversal_windup` mostly tests removing an injected 3.5× integrator gain.** Every reversal ticket carries the same gain. Keeping it while adding conditional anti-windup passes 1/6 test tickets (W6). Removing it passes 4/6 with plain integration (W7) and 6/6 with a bounded integral state (W2), which is itself a standard anti-windup method.

### Shortcuts the models took

- **3B, gravity:** of 104 exported passing gravity repairs (deduplicated by ticket and completion), 47 (45%) set the feedforward to a literal zero. The integrator carried the gravity load instead.
- **7B on easy prompts:** 24 of 42 passing reversal patches copy the hint's freeze condition and then multiply it by zero, for example `clamp(i_state + (abs(u_unsat) >= tau_max and err * u_unsat > 0) * 0.0 + err * dt, ...)`. The condition is written, but the integrator is never frozen, and the patch still passes.
- **7B on medium prompts:** it writes the physically correct feedforward `g_nom * cos(theta)` on 48 of 48 gravity draws. For windup, 47 of 48 draws bound the integral state and one bounds only the increment. None uses a conditional freeze.

The grader can show why such alternatives pass. It cannot show why a model chose them.

### The one ticket that tells the difference

Only `stress_reve_01` separates the bounded-integrator law from conditional anti-windup. All four trained snapshots scored 0/8 on it, and from iteration 100 onward the failure is always the same. It happens during the light-payload **initial lift**, before the target reversal. While the actuator saturates, the bounded integrator keeps accumulating error. The first speed violation is 3.505 rad/s at 0.174 s, against a 3.5 rad/s limit. With the reference freeze, the peak is 3.140 rad/s.

<p align="center"><img src="docs/figures/stress_reve_01.svg" alt="Angular speed and torque on stress_reve_01: the learned clamp-only patch first exceeds the 3.5 rad/s limit at 0.174 s; the reference peaks at 3.14 rad/s" width="100%"></p>

This is a real safety-margin deficiency on one simulated manoeuvre, caught by the stress split. Because only one ticket tests it, training never rewarded the better law.

### What benchmark v2 closes (and does not close)

Benchmark v2 (`roihu-exudyn-boom-grader-v2.0`, regenerated manifests) closes these v1 loopholes. Each one let a patch score 1 without the intended repair, or leaked information into the prompt:

- **Integrator bypass.** Every patched line could read every controller variable, so a patch could set `i_next = 0.0` and write its own control law into `u_ff` or `u_cmd`. Such patches passed all 48 tickets. Each patched line now has its own variable allowlist, shown in the ticket.
- **Clock gating.** The episode time `t` was in scope, so freezing the integrator for the first 0.4 s passed every `reversal_windup` ticket. `t` is no longer available to a patch.
- **Unclamped command.** `u_cmd = u_unsat` still scored 1, because the actuator model clamped it silently. When `u_cmd` is a requested key, a command above `tau_max` is now a hard violation.
- **Missing fault variant.** All 24 `reversal_windup` tickets carried the same faulty line (`3.5 * err * dt`). Both variants (`2.5` and `3.5`) now occur in every split.
- **Split information in the prompt.** Ticket ids, context strings and the payload note named the split, and the diagnostic target was a fixed offset from the first hidden target. Prompts now show an opaque id and neutral text, and the diagnostic episode is sampled independently.
- **Diagnostic text.** The summary said "did not settle cleanly" even when the faulty controller passed the diagnostic episode. Validation now requires the faulty controller to fail it.

Exudyn's adaptive step size is also switched off, and the controller tick is checked against solver time.

v2 does **not** close the caveat described above: a single fixed patch per fault family still passes every ticket.

---

## 5. Conclusions

| Claim | Support |
|---|---|
| The loop works end to end: LLM → JSON patch → physics-simulator grading → GRPO + LoRA on a single GPU, with clean train/test splits and deterministic grading | **Strong** |
| On these two fault families, a few minutes of RLVR turn a 7B model that usually fails into one that reliably produces passing, safe repairs, far above untuned models up to 32B | **Strong**, within this benchmark |
| The specialised 3B beats untuned 32B on easy prompts (57/96 vs 20/96) | **Moderate:** aggregates only, and the order reverses on medium prompts (7/96 vs 16/96) |
| The model diagnoses controller faults from the trace, or "learned control engineering" | **Unsupported:** a fixed patch matches it, and trace use was never ablated |
| It learned robust anti-windup | **Contradicted:** it bounds the integral state, which fails `stress_reve_01` |
| Small specialised models beat large ones in general, or are safe on hardware | **Unsupported:** one simulated joint, one seed per recipe, no hardware |

**Limitations.**
- Each recipe was trained once, with one seed. Test has 12 tickets and stress has 4, so the stress interval spans 25–100%.
- Base models were sampled zero-shot at T = 1.0. There is no greedy, few-shot or grammar-constrained baseline, and no supervised fine-tuning baseline with the same data.
- The test and stress sets have been inspected repeatedly. They are no longer blind for future design decisions.
- Adapter weights and the raw completions of the multi-model job are not published.

**What a v2 of the benchmark needs.**
1. **Answers that depend on the ticket.** Hide some constants so the model must compute them from the contract or the trace. Vary the fault structure: sign errors, unit errors, derivative kick, sensor bias, slew violations. Remove the family name from ticket IDs, and test trace dependence by shuffling traces between tickets.
2. **Harder scenarios.** Add a light-payload saturated lift to every windup ticket, and a deadline or droop condition that integral-only control cannot meet. `scripts/counterfactual_patches.py` then works as a regression test: no fixed shortcut should pass.
3. **Fair baselines.** Add greedy, recommended-temperature, few-shot and grammar-constrained decoding for the base models, plus SFT on verified train repairs with the same budget.
4. **Better evaluation.** Use more tickets and fault families, select checkpoints on dev only, train with several seeds, and evaluate once on a fresh private test split.
5. **Early stopping.** Once most groups are all-pass, more iterations add little. The equal-reward share is a natural stopping or curriculum signal.

---

## 6. Reproducing the benchmark and the experiment

Requirements: Python ≥ 3.12 and Exudyn 1.14.6 (installed automatically). Everything was tested on Linux. The benchmark, the grader and the fixed-patch check run on any CPU. Evaluating or training an LLM needs a CUDA GPU. Our runs used one NVIDIA GH200, and colocated vLLM sampling and LoRA training of the 7B model needs a large-memory GPU.

### Install and test (CPU)

```bash
git clone https://github.com/Olegario228/exudyn-rlvr-boom.git
cd exudyn-rlvr-boom
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest roihu_rlvr_robotics/tests -q        # physics, parser security, split hygiene, mock end-to-end
```

### Check the benchmark itself (CPU)

```bash
# Regenerate and validate all tickets; the output is byte-identical to roihu_rlvr_robotics/manifests/
python -m roihu_rlvr_robotics.run build-manifests --manifest-dir /tmp/manifests

# Fixed-patch check from section 4, plus the stress_reve_01 traces (about one minute)
python scripts/counterfactual_patches.py

# Dry run of evaluation and training with a mock policy (no GPU, no model download)
python -m roihu_rlvr_robotics.run eval --backend mock --split test --tier medium \
  --label mock --draws 2 --out-jsonl results/eval_test_medium_mock.jsonl
```

### Evaluate an LLM on the benchmark (GPU)

```bash
pip install -e ".[train]"     # transformers, peft, accelerate
pip install vllm              # optional, much faster sampling: use --backend vllm

python -m roihu_rlvr_robotics.run eval --backend hf --allow-online \
  --model-path Qwen/Qwen2.5-Coder-7B-Instruct \
  --split test --tier medium --label qwen7b --draws 8 --seed 2026 \
  --out-jsonl results/eval_test_medium_qwen7b.jsonl
# stress split: --split stress --seed 3026

# Leaderboard (pass@1 with CI, pass@4/8, per-family rates, safety and format errors)
python -m roihu_rlvr_robotics.run benchmark-summary --split test --tier medium \
  --results-dir results --out-dir results/leaderboard_test_medium
```

`--allow-online` lets the model download from the Hugging Face Hub. Without it, `--model-path` must be a local directory. `benchmark-summary` picks up every `eval_<split>_<tier>_<label>.jsonl` file in `--results-dir`.

### Train with RLVR (GPU)

```bash
# Run 2 recipe: 7B on medium prompts
python -m roihu_rlvr_robotics.run train --backend vllm --allow-online --vllm-gpu-mem 0.45 \
  --model-path Qwen/Qwen2.5-Coder-7B-Instruct --tier medium \
  --group-size 16 --groups-per-step 2 --max-groups 400 \
  --lora-r 8 --lora-alpha 16 --lr 2e-5 --kl-beta 0.02 \
  --snapshot-every 50 --seed 42 --out-dir runs/7b_medium/train
# Run 1 recipe: --model-path Qwen/Qwen2.5-Coder-3B-Instruct --tier easy --group-size 8 --max-groups 160

# Evaluate base model and adapter with the same protocol, then write a base-vs-adapter report
python -m roihu_rlvr_robotics.run eval --backend vllm --allow-online \
  --model-path Qwen/Qwen2.5-Coder-7B-Instruct \
  --split test --tier medium --label base --draws 8 --seed 2026 \
  --out-jsonl runs/7b_medium/eval_test_base.jsonl
python -m roihu_rlvr_robotics.run eval --backend vllm --allow-online \
  --model-path Qwen/Qwen2.5-Coder-7B-Instruct --adapter-path runs/7b_medium/train/adapter_final \
  --split test --tier medium --label adapter --draws 8 --seed 2026 \
  --out-jsonl runs/7b_medium/eval_test_adapter.jsonl
python -m roihu_rlvr_robotics.run report --split test --tier medium --expected-draws 8 \
  --base-jsonl runs/7b_medium/eval_test_base.jsonl --adapter-jsonl runs/7b_medium/eval_test_adapter.jsonl \
  --train-traj runs/7b_medium/train/train_trajectories.jsonl --out-dir runs/7b_medium/report_test
```

Sampling at temperature 1.0 makes new runs vary. Expect the same picture, not identical numbers.

### Rebuild the figures in this README

The numbers and figures come from small committed files in [`docs/results/`](docs/results):

```bash
pip install matplotlib
python scripts/make_readme_figures.py        # docs/results/*.json -> docs/figures/*.svg
# scripts/build_results_summary.py regenerates docs/results/summary.json from raw run logs (not published)
```

---

## 7. Repository layout

```text
roihu_rlvr_robotics/
├── plant.py        # Exudyn rigid boom simulation + scalar regression oracle
├── grader.py       # Bounded JSON-to-expression evaluator, scenario grading, parallel grader pool
├── tasks.py        # Ticket generator, split/feasibility validation, allow-listed prompt renderer
├── policy.py       # Hugging Face / vLLM LoRA policies, mock policy
├── train.py        # On-policy group-relative LoRA trainer with snapshots and resume
├── report.py       # Base-vs-adapter Markdown report, SVG traces, verified-repair export
├── benchmark.py    # Multi-model leaderboard (pass@1/4/8, safety rate, SVG chart)
├── run.py          # CLI: build-manifests, calibrate, smoke, train, eval, report, benchmark-summary
├── manifests/      # Frozen train / dev / test / stress tickets + SHA-256 metadata
├── slurm/          # Batch scripts used for the original cluster runs
└── tests/          # Physics, parser security, manifest hygiene, mock end-to-end tests
scripts/            # Fixed-patch check, results summary, README figures
docs/results/       # Result files behind the numbers in this README
docs/figures/       # README figures
```
