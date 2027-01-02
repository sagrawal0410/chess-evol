# Benchmark report

Measured on 2026-12-30: Apple M5 Pro, 48 GB, macOS 27.2, torch 2.16.0 (MPS),
Qwen3-4B-Instruct-2507, Stockfish 19 at 1,000 nodes. One section covers an H100, and
nothing here shows learning: these runs check correctness and cost.

## Precision: use float32

PPO compares a message's log-probability before and after an update, so rounding noise must
be far smaller than the update. Two measurements on real prompts, with ~14-token messages:

| Backbone | Cached decode vs. full pass, mean / max nats | Change after 1, 2, 4, 8 learning-rate-sized weight steps |
| --- | --- | --- |
| float32 | 0.0001 / 0.0001 | -0.003, -0.006, -0.011, -0.023 |
| float16 | 0.019 / 0.044 | -0.067, -0.071, -0.059, -0.099 |
| bfloat16 | 0.134 / 0.314 | -0.679, -0.091, -1.034, -0.916 |

All rows compute the output head in float32. With a bf16 head too, drift was 0.21 / 0.58 on
the same prompts and reached 1.11 in a two-decision rollout.

In float32 the response is linear, as it should be for a tiny step. In bf16 the first step
appears about 200 times too large and the sequence is erratic. That exceeds the PPO clip
range (0.2), and squared noise of that size alone reaches the 0.03 KL limit. The spec's
default was bf16; the experiment configs use **float32** instead. bf16 still runs with
`model.dtype=bfloat16 model.logp_mode=exact`, but re-measure on CUDA before trusting it.

This is one prompt and one weight direction per dtype, with small message samples (4 to 16).
The gap is large enough to act on, but the exact ratios are rough.

## The untrained model mostly picks the first option

I asked for 21 proposals (two positions, every piece with a choice), once with moves in
sorted order and once reversed:

- The same move was chosen both times in **2 of 21** cases.
- The first-listed option was chosen 71% (sorted) and 81% (reversed) of the time; uniform
  choice would give 44%. In the starting position it was 10 of 10 in both orders.
- Mean entropy was 0.07 nats in sorted order. In the training iteration below it was 0.001
  for proposals and 0.004 for votes.

So zero-shot proposals say more about label order than chess. The spec fixes a sorted order;
the configs now **shuffle options for every agent, proposal and vote** instead
(`environment.shuffle_options`). The displayed order is stored with each sample, so PPO
ratios stay exact.

Shuffling removes the systematic advantage of early moves, not the model's habit. Two
positions, four orders each, full board, empty messages (84 proposals, 128 votes):

| Choice temperature | Proposal entropy | Proposal: P(first option) | Vote entropy |
| --- | --- | --- | --- |
| 1 | 0.09 | 0.80 | 0.14 |
| 2 | 0.17 | 0.81 | 0.29 |
| 4 (configured) | 0.35 | 0.78 | 0.64 |
| 8 | 0.60 | 0.71 | 1.56 |
| Uniform choice | 0.89 | 0.43 | 2.43 |

Rows above 1 are rescaled from the recorded log-probabilities, not separate runs. Votes show
no preference for the first option (0.04 against 0.09 by chance).
`decision_metrics` reports `first_option` for every evaluation.

## Untrained agents vote for themselves

In the same probe, agents with a proposal of their own voted for it in **89 of 92** cases. In
the one real training decision, with messages, it was 10 of 10, and the winning move had 3 of
16 votes. So the untrained vote is close to a lottery decided by the few pieces that cannot
move. Self-votes stay allowed, by choice; training metrics track them.

## Check with the current prompt

The probes above predate the list of visible pieces. One repeat in the heterogeneous
condition with the list and temperature 4 (21 proposals, 32 votes, empty messages) gave
entropy 0.31 for proposals and 0.35 for votes, P(first proposal option) 0.72, and self-votes
in 22 of 23 cases. Both winning moves had 3 votes.

## Cost on this machine

| | float32 (configured) | bf16, `exact` mode |
| --- | --- | --- |
| Seconds per team decision, 16 agents | 93.6 | 61.6 |
| PPO seconds per agent step (forward + backward) | 21.6 | 7.0 |
| Peak memory, rollout | 16.9 GB | 9.7 GB |
| Peak memory, PPO with checkpointing | 20.2 GB | 10.8 GB |
| Largest old/new log-prob gap before updating | 8e-5 | 0 |

The float32 column is one opening decision and two PPO agent steps. The bf16 column is two
decisions, was taken before the float32 head was added, and shared the CPU with other jobs.

**Extrapolated** cost of one 128-decision update with two epochs in float32: about 3.3 hours
of rollout plus 24.6 hours of PPO. It assumes all 16 pieces stay alive (too high) and
opening-length prompts (too low). This laptop is suitable for checks, not for training.

- The longest prompt seen was 1,276 tokens in the second turn, so the spec's 1,024 limit
  would have cut memory. A later token count over random games with ~16-token messages and
  the list of visible pieces reached 1,901, so the configs now cap at 2,048. The list adds
  about 10% to the mean global prompt and 2% to the heterogeneous one. The timings in
  this section predate it.
- Batching different adapters together gave no speedup here (96.4 vs. 93.6 s per decision).
- Stockfish took 14 ms per position while sharing the CPU, which is negligible.

## Cost on one H100 80 GB

Measured on 2026-12-31, torch 2.16.0+cu132, `configs/global.yaml` prompts, 8 parallel games.

| | float32 | float32 with TF32 (configured) |
| --- | --- | --- |
| Rollout, seconds per team decision, `batched` scoring | 7.8 | 2.9 |
| PPO, seconds per agent step | 1.26 | 0.48 |
| Peak memory | 43.5 GB | 43.5 GB (18.7 with checkpointing, 0.62 s) |
| Batched vs. unpadded score gap, mean / max nats | 0.00002 / 0.0001 | 0.006 / 0.036 |
| Effect of one optimizer step on one message, nats | 0.399 | 0.390 |

TF32's gap is why the configs use `exact` scoring, which costs 3.8 s per decision and makes
the pre-update gap 0. Extrapolated: about 0.75 hours per 128-decision update on one card.

One Adam step at 2e-5 moved scores by 0.13 nats on average, on the 8 rows it was fitted to.
The precision table above used an arbitrary weight direction, which moves scores far less, so
it should not be read as "training steps are tiny".

## Correctness runs

- **Random agents, 400 games** (200 per observation mode, 300-ply cap): about 50,000 team
  decisions, no illegal move and no identity mismatch. Checkmate, stalemate, repetition,
  insufficient material and the fifty-move rule all occurred. Both modes gave identical
  results, as they must when agents ignore their view, so the conditions share random streams.
- **Real 4B integration test:** all three phases in both observation modes, then separate
  optimizer steps for two adapters. Only the selected adapter changed; the base did not.
- **One real training iteration** in the heterogeneous condition, through `scripts.train`: one
  team decision (101 s), then one optimizer step for each of the 16 adapters (299 s). The
  largest log-prob gap before updating was 1.2e-4. The checkpoint is 569 MB.

## Not measured

Zero-shot playing strength, any trained-policy strength, and full
games with the 4B model. The zero-shot baseline should be the first GPU job.

## Reproduce

```bash
python -m scripts.benchmark --config configs/qwen_local.yaml --decisions 1 --ppo-rows 2
RUN_QWEN=1 pytest -q tests/test_qwen.py
python -m scripts.evaluate --config configs/global.yaml --set model.backend=random \
  --set environment.max_game_plies=300 --opponent random_team --games 100 --eval-seed 1
```

The precision table came from a one-off script. The benchmark's `comm_logp_drift_*` fields
report the drift column in `exact` mode.
