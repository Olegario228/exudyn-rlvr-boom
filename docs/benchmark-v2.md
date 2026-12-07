# Exudyn boom controller repair v2

The model diagnoses one or two faults on a simulated rotary boom and returns a small JSON repair. Each ticket presents the same design listing, a safety contract, telemetry from the deployed controller, and calibration measurements. The `medium` tier asks the model to infer the repair from that evidence. The `easy` tier adds a cookbook of candidate repairs.

```json
{"diagnosis":["sensor_bias"],"patch":{"theta_m":"theta_raw - (rest_reading - rest_true)"}}
```

The grader applies the submitted expressions to the deployed controller and simulates five or six hidden scenarios. It checks that the integrator freezes during the light lift when the controller requests torque beyond the limit and the tracking error drives it farther into saturation. A hard violation or malformed response earns zero reward. Safe responses earn credit for the fraction of scenarios that pass and for an exact diagnosis. A passing patch must satisfy every scenario and edit only lines affected by the injected faults. Passing patches also earn margin credit at the active safety limits. Training tightens the angle and speed limits by 10%. Evaluation uses the original limits and records the margin there.

The benchmark covers 11 fault families, including simulated sensor and actuator defects. A drive-disconnected replay provides firmware measurements when the dynamic diagnostic episode ends early. The shortcut gate measures both single and paired fixed repairs under the actual grading rules. Its physical-only columns for the original baselines quantify how often broad patches work in simulation without the requirement to edit only affected lines.

## Generate and check the benchmark

```bash
python -m pip install -e '.[dev]'
python -m pytest -q

RUN=(python -m roihu_rlvr_robotics.run)
MANIFEST=runs/v2/manifests

# Cheap command-line smoke test
"${RUN[@]}" build-manifests-v2 --manifest-dir runs/v2/smoke-data --scale 0.02
python scripts/shortcut_gate.py --manifest-dir runs/v2/smoke-data --report-only
"${RUN[@]}" train-v2 --backend mock --manifest-dir runs/v2/smoke-data \
  --out-dir runs/v2/smoke-train --batch-tickets 4 --group-size 4 \
  --hard-group-size 8 --max-steps 2 --dev-eval-every 1 --workers 2
```

For the full benchmark, run the generator on a CPU machine. Each public split can be built independently. Shards produce the same ordered manifest as an unsharded build. Keep generation parameters identical across shards.

```bash
seq 0 11 | xargs -P 12 -I '{}' python -m roihu_rlvr_robotics.run build-manifests-v2 \
  --manifest-dir "$MANIFEST" --n-shards 12 --shard '{}'
"${RUN[@]}" build-manifests-v2 --manifest-dir "$MANIFEST" --merge-shards 12
python scripts/shortcut_gate.py --manifest-dir "$MANIFEST" --workers 12 \
  --out runs/v2/shortcut-gate.json
```

The full design has 5,000 train, 300 dev, 100 dev unseen-combination, 400 test seen, 300 test unseen-combination, 200 test unseen-family, and 100 stress tickets. A fixed patch exceeding 10% on any full split fails the gate. The generator validates the reference at the original and tightened limits and at half the physics time step. A deterministic approximately 5% sample is checked against an independent scalar solver. Training excludes held-out combinations of repair categories and the two held-out fault families.

The optional 400-ticket private split requires a secret `BOOM_PRIVATE_SEED` supplied in the environment. Build it in a separate directory and evaluate the frozen models once, after choosing all settings. Keep the seed and the manifests in private storage.

## Calibrate the base models and train

Use a CUDA environment with enough memory for the rollout engine and learner. Install the training dependencies with `python -m pip install -e '.[train]'`. For vLLM decoding install a compatible vLLM build in that environment. [vLLM structured outputs](https://docs.vllm.ai/en/latest/features/structured_outputs/)

Evaluate the 3B and 7B instruct checkpoints on single-fault dev tickets, with 16 draws each. The standard dev split gives fewer than 20 single-fault tickets for some families. Build a larger dev-only calibration manifest if you need 20 per family.

```bash
CAL=runs/v2/calibration-data
"${RUN[@]}" build-manifests-v2 --manifest-dir "$CAL" --splits dev --scale 2.4
for size in 3B 7B; do
  "${RUN[@]}" eval --manifest-dir "$CAL" --split dev --tier medium --per-family 20 \
    --model-path "Qwen/Qwen2.5-Coder-${size}-Instruct" --allow-online \
    --label "base-${size}" --draws 16 --out-jsonl "runs/v2/calibration-${size}.jsonl"
done
```

Use the per-family calibration output to check pass@16, diagnosis accuracy, and format errors. Raise the easy-tier share for families with zero passes and weak diagnosis. If format errors exceed 20%, revise the output example and repeat calibration before running the main experiment. Train from the original instruct checkpoint using RL. Start 3B with `--easy-fraction 0.5 --lr 2e-5`. For 7B keep the default medium tier and use `--easy-floor-bins` with the family names that need a 20% easy share.

```bash
MODEL=Qwen/Qwen2.5-Coder-7B-Instruct
"${RUN[@]}" train-v2 --backend vllm --vllm-max-model-len 4096 \
  --manifest-dir "$MANIFEST" --model-path "$MODEL" --allow-online \
  --out-dir runs/v2/7b-seed42 --seed 42 --workers 12
```

The recipe samples 64 ticket groups per step and starts with 16 responses per group. It redraws groups when too many have equal rewards, with a bounded sampling budget, and increases the group size for repeatedly hard tickets. Each graded batch is reused for two clipped token-level updates. The trainer logs held-out dev performance, diagnosis, violations, entropy, and distinct normalized passing responses for single-fault families. Retain the best dev adapter. Repeat selected 3B and 7B recipes with two more training seeds before reading test results.

## Evaluate and report

For each fixed comparison, use the same split, tier, decoding settings, attempt seed, and draw count. Evaluate base models with greedy decoding (`--temperature 0 --draws 1`), sampling (`--temperature 0.7 --draws 8`), three train-only demonstrations (`--shots 3`), and grammar-constrained JSON (`--constrained-json --backend vllm`). Allow a context of at least 8,192 tokens for the three-shot condition. Include the 14B and 32B instruct checkpoints as larger baselines.

```bash
SPLIT=test_unseen_combo
for condition in none trace-shuffle raw-trace-shuffle features-removed calibration-hidden; do
  "${RUN[@]}" eval --manifest-dir "$MANIFEST" --split "$SPLIT" --tier medium \
    --model-path "$MODEL" --allow-online --adapter-path runs/v2/7b-seed42/adapter_best \
    --draws 8 --seed 3026 --ablation "$condition" --label "7b-seed42-${condition}" \
    --out-jsonl "runs/v2/7b-seed42-${SPLIT}-${condition}.jsonl"
done
"${RUN[@]}" benchmark-summary --manifest-dir "$MANIFEST" --split "$SPLIT" --tier medium \
  --model-jsonl original=runs/v2/7b-seed42-test_unseen_combo-none.jsonl \
  --model-jsonl shuffled=runs/v2/7b-seed42-test_unseen_combo-trace-shuffle.jsonl \
  --out-dir runs/v2/compare-unseen
```

`trace-shuffle` swaps the diagnostic episode, summary features, replay, and calibration measurements together while grading against the original ticket. `raw-trace-shuffle` swaps only the trace rows, so it can test whether the numeric summaries and replay already supply enough evidence. Run `--ablation hint-removed` on the easy tier to measure the effect of the cookbook.

The v2 leaderboard includes pass@1, the probability of four passes in four draws (pass^4), diagnosis accuracy, violations, and safety margins by family. Its fault-set bootstrap resamples whole families or combinations. To summarize training-seed spread, pass each run with `--model-jsonl` and name the group with `--seed-group 7B=seed42,seed43,seed44`.

The experiment tests whether the trained 7B improves on the strongest base-model decoding baseline on unseen combinations across three seeds, whether the hard-violation rate is at most 2%, and whether swapping the diagnostic evidence reduces pass@1 by at least 30 points. Compare stress margins with v1 and inspect the end-of-training counts for at least five distinct correct outputs per trained family. These are acceptance targets for the GPU experiment.
