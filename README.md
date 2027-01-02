# chess-evolution

Sixteen chess pieces, each its own agent, play one side of a standard chess game. Every
piece has a persistent identity, private memory and its own LoRA adapter on one shared
frozen language model. Each turn they send messages, propose moves and vote.

The method is **MAPPO-style multi-agent PPO with a frozen centralized Stockfish critic**.
It is not standard MAPPO, which learns its value network. No run here shows training
convergence yet; see [BENCHMARK.md](BENCHMARK.md) for what was measured.

## How a turn works

1. **Communicate.** Every living piece writes one message (up to 16 tokens). All messages
   are delivered at once, to its own team only.
2. **Propose.** Every piece that can move picks one of its own legal moves.
3. **Vote.** Every living piece casts one equal vote among the proposals. The plurality
   winner is played; ties are broken by a seeded uniform draw.

Stockfish only scores positions for training. It never suggests a move, breaks a tie or
appears in a prompt.

| Condition | What agents see |
| --- | --- |
| `global` | The full board |
| `heterogeneous` | Pawn, knight and slider sight by movement shape; the king sees everything |

## Setup

Needs Python 3.11+ and Stockfish with WDL output (developed on Stockfish 19).

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
brew install stockfish        # or put any `stockfish` binary on PATH
source .venv/bin/activate
```

The Qwen3-4B checkpoint (about 8 GB) downloads on first use. The smoke config and the
default tests do not need it.

## Commands

```bash
scripts/test_parallel.sh                  # all tests, one process per file
pytest -q                                 # the same tests, serially
RUN_QWEN=1 pytest -q tests/test_qwen.py   # real 4B checkpoint

python -m scripts.train --config configs/smoke.yaml              # tiny model, CPU
python -m scripts.benchmark --config configs/qwen_local.yaml     # measure this machine
python -m scripts.train --config configs/global.yaml --seed 0         # expensive: GPU
python -m scripts.train --config configs/heterogeneous.yaml --seed 0  # expensive: GPU
python -m scripts.train --config configs/global.yaml --seed 0 --resume runs/global_s0

python -m scripts.evaluate --config configs/global.yaml --games 20     # zero-shot baseline
python -m scripts.evaluate --checkpoint runs/global_s0 --opponent random --games 20 --out results/a
python -m scripts.evaluate --checkpoint runs/global_s0 --messages shuffle   # or erase
python -m scripts.evaluate --checkpoint runs/global_s0 --swap N_b:N_g
python -m scripts.evaluate --checkpoint runs/global_s0 --influence 10 --regret --out results/b
python -m scripts.replay runs/global_s0/replays/iter_00001.jsonl --agent N_g --trainer
```

Any setting can be overridden with `--set section.key=value`. Unknown keys are errors.

## Dashboard

```bash
python -m dashboard.server --runs runs --port 8050          # where the training runs
ssh -N -L 8050:localhost:8050 -p PORT root@POD_ADDRESS      # on your own machine
```

Open http://localhost:8050. It listens on localhost only. The menu has four pages: training
overview (compute, losses, move quality, behaviour), messages between pieces, consensus step
by step, and game videos. It only reads what the trainer writes, so it can be restarted at any
time. Its move scores come from its own Stockfish process and never reach the pieces.

- "Who mentions whom" shows what messages refer to, not what they caused. The measured
  influence view needs an evaluation run made with `--influence N`.
- Training writes `status.json`, `decisions.jsonl` and `ppo.jsonl` live. Runs appear once
  `status.json` exists. Capture console output in `runs/NAME/console.log` to show it.

## Configurations

All experiments inherit from `configs/global.yaml`, so they differ only where stated. A
test checks that A and B differ in nothing but `environment.observation`.

| File | Purpose |
| --- | --- |
| `global`, `heterogeneous` | The two matched conditions |
| `global_nocomm`, `heterogeneous_nocomm` | No message channel; proposals and votes stay public |
| `heterogeneous_kinglocal` | The king sees only adjacent squares |
| `global_lambda1` | Monte Carlo returns minus the frozen baseline, complete games |
| `global_selfplay` | Historical snapshots join the opponents |
| `pilot_lr2e5`, `pilot_lr1e4` | 10-update learning-rate pilot; run before the full experiments |
| `qwen_local`, `smoke` | Laptop timing check; tiny-model end-to-end check |

Opponents: `random_legal`, `greedy_material`, `weak_stockfish` (tiny node budget mixed with
seeded random moves), `random_team`, and snapshots through `self_play`.

## Layout

```
chess_consciousness/
  env/         rules, piece identities, sanitized views, consensus, messages
  agents/      actor protocol, LM actor, adapter bank, prompts, labels, memory
  critic/      Stockfish value, GAE
  marl/        team decision, collector, opponents, PPO, trainer
  evaluation/  arena, metrics, causal message interventions
scripts/       train, evaluate, benchmark, replay
dashboard/     live dashboard and video renderer
configs/  tests/
```

Each Qwen checkpoint is about 570 MB; raise `checkpoint_interval` for long runs. A run
directory holds `run.json` (config, versions, commit, engine), `metrics.jsonl`,
`replays/` and atomic `checkpoints/`. In replays, engine values and FENs sit under
`trainer_only`, apart from what agents saw.

## Decisions worth knowing

- **The backbone runs in float32, not bf16.** In bf16, rounding changes a message's
  log-probability far more than a PPO step does, which swamps the clipped ratio and the KL
  guard ([measurements](BENCHMARK.md#precision-use-float32)). To use bf16 anyway, set
  `model.dtype=bfloat16` and `model.logp_mode=exact`. In exact mode the sampling policy
  re-scores each finished message through the same unpadded pass PPO uses. That makes old and
  new agree before an update, but the noise after an update remains.
- **On CUDA, float32 products use TF32** (`model.allow_tf32`), which needs
  `logp_mode: exact`. Third-party Hugging Face kernels are disabled, because they load when
  training starts and change the numerics between sampling and PPO.
- **Training stops on a log-probability mismatch.** If old and new values differ by more than
  `ppo.logratio_tolerance` before an adapter's first update, the run aborts.
- **Context is capped at 2048 tokens, not 1024.** With long messages and full memory, prompts
  reached about 1,900 tokens. Over budget, the oldest remembered messages go first, then the
  oldest turns. Rules, the board, current messages and options are never cut; if those alone
  do not fit, the run stops with an error.
- **Visible pieces are also listed in words.** Below the grid, each agent reads the side, type
  and square of every piece in its sight. The list is derived from its own grid, in both
  conditions, so it reveals nothing hidden.
- **Proposals and votes use temperature 4, messages 1** (`model.choice_temperature`,
  `communication.temperature`). At 1 the untrained choices are almost deterministic. PPO
  recomputes with the same temperatures.
- **Self-votes are allowed,** as in the spec. `behaviour.self_vote_when_possible` in
  `metrics.jsonl` tracks whether training changes them.
- **Option order is shuffled, not sorted.** Each agent sees its own seeded order for every
  proposal and vote; logs and vote counts keep the stable candidate order. Set
  `environment.shuffle_options: false` for the spec's sorted order.
- **Resume mode by default.** 128 decisions over 8 parallel games means games span several
  updates. Each segment bootstraps from Stockfish and every row records its policy version.
  Set `rollout.segment_mode: complete` to finish every game instead (it overshoots the budget).
- **Resuming a run drops unfinished games.** With `complete` mode a resumed run is
  bit-identical to an uninterrupted one on CPU (tested); with `resume` mode it is not.
- **Draws are claimed automatically,** including when a repetition is available on the next
  move. The ply cap is truncation: it bootstraps, and it is reported separately from draws.
- **Shared channels in the local condition.** Legal-move lists come from the full rules, so
  an agent can infer pins or checks. Proposals, the chosen move and the list of living allies
  are public to the team in both conditions. This is partial observability, not fog of war.

## Reading results carefully

- **Untrained proposals follow label order more than chess,** with near-zero entropy, and
  untrained agents nearly always vote for their own move. Option order is shuffled to keep the
  first from favouring particular moves. See
  [the measurements](BENCHMARK.md#the-untrained-model-mostly-picks-the-first-option).
- Stockfish's win/draw/loss estimate describes engine play, not these policies. With
  lambda < 1 the advantages inherit that bias; `global_lambda1` is the check.
- The king's full sight in `heterogeneous` creates an information hierarchy by design. Vote
  share is not evidence of leadership: use `--influence` and `heterogeneous_kinglocal`.
- The backbone already knows chess and military language. Compare against the zero-shot
  baseline before crediting training.
- Twenty games is a smoke test. Use 100+ games and at least three seeds for comparisons.

## Not implemented

- Two independently trained 16-adapter civilizations
- Learned artificial symbols, multiple message rounds, credit weighting
- The optional centralized single-model baseline and the optional Modal launcher
- An inference server with per-request LoRA routing. `model.mixed_adapter_inference` batches
  adapters through PEFT and passes an equivalence test on the tiny model, with no speedup on MPS.
- 4-bit QLoRA has not been run.
