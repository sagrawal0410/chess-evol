"""Typed configuration with strict keys. YAML files may set `base: other.yaml`."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    backend: str = "hf"  # hf | tiny | random
    id: str = "Qwen/Qwen3-4B-Instruct-2507"
    revision: str | None = None
    device: str = "auto"
    dtype: str = "float32"
    frozen: bool = True
    max_context_tokens: int = 1536
    lora_rank: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.0
    lora_targets: list[str] = field(default_factory=lambda: ["q_proj", "v_proj"])
    gradient_checkpointing: bool = True
    max_batch: int = 8
    # CUDA only: faster float32 matrix products with a shorter mantissa.
    allow_tf32: bool = False
    float32_logits: bool = True  # evaluate the frozen output head in float32
    # exact: score samples through the unpadded full pass PPO recomputes (half precision).
    # batched: keep cached/padded sampling-time values (fine for float32).
    logp_mode: str = "exact"
    # Proposals and votes. Messages use communication.temperature.
    choice_temperature: float = 1.0
    proposal_temperature: float | None = None  # None = choice_temperature
    vote_temperature: float | None = None  # None = choice_temperature
    prompt_style: str = "original"  # original | objective | grounded (prompt_builder.py)
    # Inference only: serve several adapters in one batch (see tests for equivalence).
    mixed_adapter_inference: bool = False


@dataclass
class EnvironmentConfig:
    observation: str = "global"  # global | heterogeneous
    king_sight: str = "global"  # global | adjacent (ablation; heterogeneous mode only)
    expose_rule_metadata: bool = False  # castling/en-passant line, both modes alike
    auto_claim_draw: bool = True
    # Say which moves would draw by repetition or the 50-move rule, or repeat a position.
    # Agents cannot otherwise know: their memory is shorter than a repetition.
    draw_notes: bool = False
    # Plain rule facts beside the shown moves, when proposing and when judging proposals:
    # none | checks (checkmate, stalemate, check) | facts (also captures). No engine advice.
    # With heterogeneous sight a note can reveal what the reader could not see itself.
    move_notes: str = "none"
    max_game_plies: int = 128
    memory_turns: int = 2
    memory_include_messages: bool = True
    # Show each agent its proposal and vote options in a fresh seeded order.
    shuffle_options: bool = True
    opening_plies: int = 0  # uniformly random legal prefix, seeded per game


@dataclass
class CommunicationConfig:
    enabled: bool = True
    rounds: int = 1
    max_new_tokens: int = 16
    temperature: float = 1.0


@dataclass
class DeliberationConfig:
    """Optional phases after proposals. 0 tokens = phase off."""

    public_tokens: int = 0  # every piece assesses the proposals, heard by all
    public_temperature: float = 1.0
    private_tokens: int = 0  # every piece writes a note to itself before voting
    private_temperature: float = 1.0


@dataclass
class ConsensusConfig:
    rule: str = "plurality"  # plurality | ranked_borda
    top_k: int = 3  # ranked_borda: moves ranked per ballot
    anonymous: bool = False  # hide who proposed each candidate
    tie_break: str = "seeded_uniform"
    equal_votes: bool = True


@dataclass
class CriticConfig:
    kind: str = "stockfish_frozen"  # stockfish_frozen | material (tests only)
    # wdl_win_minus_loss, or win_expectancy: centipawns on a gentler curve, with nearer
    # mates worth slightly more, so progress in a won position still registers.
    # near_mate: a won position without a forced mate in sight is worth at most 0.5, and a
    # seen mate 0.5 to 1, steeply more when nearer. Letting a mate slip costs at once.
    value: str = "wdl_win_minus_loss"
    path: str = "stockfish"
    nodes: int = 1000
    threads: int = 1
    hash_mb: int = 32
    cache_size: int = 200_000


@dataclass
class PPOConfig:
    beta_terminal_reward: float = 1.0
    # Reaching the ply cap is worth 0, as a draw. Otherwise it keeps the critic's value, so
    # a won game that never ends costs nothing. Applies to training rewards only.
    cap_as_draw: bool = False
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    epochs: int = 2
    lr: float = 2e-5
    max_grad_norm: float = 1.0
    target_kl: float = 0.03
    normalize_advantages: bool = True
    min_normalize_batch: int = 4
    microbatch: int = 1
    minibatch: int = 0  # agent steps per optimizer step; 0 = the adapter's whole rollout
    weight_decay: float = 0.0
    ratio_mode: str = "joint"  # joint | phasewise (one clipped ratio per phase)
    # phasewise only. sequence: one ratio per message; token: one per sampled token.
    language_objective: str = "sequence"
    # Phases that produce gradients; the others keep acting with the current adapter.
    train_phases: list[str] = field(
        default_factory=lambda: ["communication", "proposal", "deliberation", "evaluation", "vote"]
    )
    # Largest |new-old| joint logprob tolerated before the first update.
    logratio_tolerance: float = 1e-3


@dataclass
class RolloutConfig:
    parallel_games: int = 8
    learner_decisions_per_update: int = 128
    # str, or list of {kind: ..., weight: ...}
    opponent: Any = "random_legal"
    randomize_learner_color: bool = True
    # complete: finish every started game (may overshoot the budget).
    # resume: stop exactly at the budget, bootstrap, continue games next iteration.
    segment_mode: str = "resume"


@dataclass
class CurriculumConfig:
    """Share of new games by starting point. Others replay a legal history first."""

    enabled: bool = False
    path: str = ""  # positions file from scripts/build_curriculum.py
    standard: float = 0.20
    middlegame: float = 0.25
    winning_endgame: float = 0.20
    defensive_endgame: float = 0.15
    near_checkmate: float = 0.20
    # By the last update the standard start has at least this share.
    final_standard: float = 0.20

    def weights(self, progress: float = 0.0) -> dict[str, float]:
        kinds = ("middlegame", "winning_endgame", "defensive_endgame", "near_checkmate")
        raw = {"standard": self.standard} | {k: getattr(self, k) for k in kinds}
        total = sum(raw.values())
        out = {k: v / total for k, v in raw.items()}
        target = max(out["standard"], self.final_standard)
        start = out["standard"] + (target - out["standard"]) * min(1.0, max(0.0, progress))
        rest = 1 - out["standard"]
        return {
            k: start if k == "standard" else (v * (1 - start) / rest if rest else 0.0)
            for k, v in out.items()
        }


@dataclass
class SelfPlayConfig:
    enabled: bool = False
    snapshot_interval: int = 5
    pool_size: int = 3
    snapshot_weight: float = 0.5  # chance a game uses a snapshot once one exists
    latest_prob: float = 0.5  # within snapshots: newest vs. uniform over older


@dataclass
class EvaluationConfig:
    interval: int = 0  # iterations between evaluations; 0 = off
    games: int = 20
    opponent: str = "random_legal"
    opening_plies: int = 4
    sampling: str = "sample"  # sample | greedy
    seed: int = 10_000


@dataclass
class Config:
    name: str = "run"
    seed: int = 0
    num_iterations: int = 1
    output_dir: str = "runs"
    checkpoint_interval: int = 1
    save_token_records: bool = False
    model: ModelConfig = field(default_factory=ModelConfig)
    environment: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    communication: CommunicationConfig = field(default_factory=CommunicationConfig)
    deliberation: DeliberationConfig = field(default_factory=DeliberationConfig)
    consensus: ConsensusConfig = field(default_factory=ConsensusConfig)
    critic: CriticConfig = field(default_factory=CriticConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    rollout: RolloutConfig = field(default_factory=RolloutConfig)
    curriculum: CurriculumConfig = field(default_factory=CurriculumConfig)
    self_play: SelfPlayConfig = field(default_factory=SelfPlayConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    def validate(self) -> "Config":
        def need(ok, msg):
            if not ok:
                raise ValueError(f"config: {msg}")

        e, c, p, r = self.environment, self.communication, self.ppo, self.rollout
        need(self.model.backend in ("hf", "tiny", "random"), "unknown model.backend")
        need(self.model.frozen, "the backbone must stay frozen")
        need(self.model.lora_dropout == 0.0, "lora_dropout must be 0 (exact PPO ratios)")
        need(self.model.logp_mode in ("exact", "batched"), "unknown model.logp_mode")
        need(
            self.model.dtype == "float32" or self.model.logp_mode == "exact",
            "half precision requires model.logp_mode=exact",
        )
        need(
            not self.model.allow_tf32 or self.model.logp_mode == "exact",
            "allow_tf32 requires model.logp_mode=exact",
        )
        need(e.observation in ("global", "heterogeneous"), "unknown environment.observation")
        need(e.king_sight in ("global", "adjacent"), "unknown environment.king_sight")
        need(e.auto_claim_draw, "auto_claim_draw is a fixed convention")
        need(c.rounds == 1, "only one communication round is implemented")
        need(c.temperature > 0, "temperature must be positive")
        need(self.model.choice_temperature > 0, "choice_temperature must be positive")
        for t in (self.model.proposal_temperature, self.model.vote_temperature):
            need(t is None or t > 0, "temperatures must be positive")
        need(
            self.model.prompt_style in ("original", "objective", "grounded"),
            "unknown model.prompt_style",
        )
        d, k = self.deliberation, self.consensus
        need(min(d.public_tokens, d.private_tokens) >= 0, "token budgets cannot be negative")
        need(min(d.public_temperature, d.private_temperature) > 0, "temperature must be positive")
        need(k.rule in ("plurality", "ranked_borda"), "unknown consensus.rule")
        need(k.top_k >= 1, "consensus.top_k must be >= 1")
        need(k.tie_break == "seeded_uniform", "ties are broken by the seeded RNG")
        need(k.equal_votes, "every living agent has equal voting power")
        need(
            self.critic.value in ("wdl_win_minus_loss", "win_expectancy", "near_mate"),
            "unknown critic.value"
        )
        need(self.critic.kind in ("stockfish_frozen", "material"), "unknown critic.kind")
        need(p.ratio_mode in ("joint", "phasewise"), "unknown ppo.ratio_mode")
        need(p.language_objective in ("sequence", "token"), "unknown ppo.language_objective")
        need(
            p.ratio_mode == "phasewise"
            or (p.language_objective == "sequence" and len(p.train_phases) == 5),
            "token-level or partial training needs ppo.ratio_mode=phasewise",
        )
        phases = {"communication", "proposal", "deliberation", "evaluation", "vote"}
        need(p.train_phases and set(p.train_phases) <= phases, "unknown ppo.train_phases")
        cur = self.curriculum
        need(not cur.enabled or cur.path, "curriculum.path is required")
        need(min(cur.weights().values()) >= 0, "curriculum shares cannot be negative")
        need(p.microbatch >= 1 and p.epochs >= 1, "ppo.microbatch/epochs must be >= 1")
        need(r.segment_mode in ("complete", "resume"), "unknown rollout.segment_mode")
        need(
            p.gae_lambda < 1.0 or r.segment_mode == "complete",
            "gae_lambda=1 (Monte Carlo ablation) requires rollout.segment_mode=complete",
        )
        need(self.evaluation.sampling in ("sample", "greedy"), "unknown evaluation.sampling")
        return self


def _build(cls, data: dict, where: str):
    fields = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(data) - set(fields)
    if unknown:
        raise ValueError(f"unknown config keys in {where or 'root'}: {sorted(unknown)}")
    defaults = cls()
    out = {}
    for key, value in data.items():
        current = getattr(defaults, key)
        if dataclasses.is_dataclass(current):
            out[key] = _build(type(current), value or {}, f"{where}{key}.")
        else:
            # YAML 1.1 reads "2e-5" as a string; coerce plain numbers.
            if isinstance(current, float) and value is not None:
                value = float(value)
            out[key] = value
    return cls(**out)


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _read(path: Path) -> dict:
    data = yaml.safe_load(path.read_text()) or {}
    base = data.pop("base", None)
    return _merge(_read(path.parent / base), data) if base else data


def config_from_dict(data: dict) -> Config:
    return _build(Config, data, "").validate()


def load_config(path, overrides: list[str] = ()) -> Config:
    """`overrides` are `section.key=value` strings; values are parsed as YAML."""
    data = _read(Path(path))
    for item in overrides or ():
        key, sep, raw = item.partition("=")
        if not sep:
            raise ValueError(f"override must look like key=value: {item!r}")
        node: Any = yaml.safe_load(raw)
        for part in reversed(key.split(".")):
            node = {part: node}
        data = _merge(data, node)
    return config_from_dict(data)
