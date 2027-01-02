"""On-policy rollout collection with same-team decision transitions."""
from __future__ import annotations

import hashlib
import time
from collections import defaultdict
from dataclasses import dataclass, field, replace

import chess
import numpy as np

from ..critic.gae import compute_gae, normalize_advantages
from ..critic.stockfish import FrozenCritic, history_key
from ..seeding import derive_rng
from .curriculum import Curriculum
from .opponents import OpponentPool
from .records import TeamStep
from .session import GameSession, make_opening, opponents_reply
from .team import Protocol, decide


@dataclass
class Rollout:
    policy_version: int
    steps: list[TeamStep]
    finished_games: list[dict] = field(default_factory=list)
    stats: dict = field(default_factory=dict)


def game_summary(s: GameSession, truncated: bool) -> dict:
    out = s.env.outcome()
    return {
        "game_id": s.game_id,
        "learner": "white" if s.learner_color else "black",
        "opponent": s.opponent.version,
        "opening": list(s.opening),
        "start_kind": s.start_kind,
        "result": None if truncated else s.env.result_for(s.learner_color),
        "termination": "ply_cap" if truncated else out.termination.name.lower(),
        "truncated": truncated,
        "plies": s.env.ply,
        "decisions": s.decision_index,
        "survivors": [p.id.slot for p in s.env.registry.living(s.learner_color)],
        "moves": [m.uci() for m in s.env.board.move_stack],
    }


def _key_digest(board: chess.Board) -> str:
    return hashlib.sha256(repr(history_key(board)).encode()).hexdigest()[:16]


class Collector:
    def __init__(self, config, actor, critic: FrozenCritic, pool: OpponentPool):
        self.config, self.actor, self.critic, self.pool = config, actor, critic, pool
        self.curriculum = Curriculum(config.curriculum, config.num_iterations)
        self.games_started = 0
        self.on_step = None  # observer: called with (TeamStep, decisions so far)
        self.active: list[GameSession] = []  # carried across updates in resume mode

    def _new_game(self) -> GameSession:
        cfg, seed = self.config, self.config.seed
        while True:
            game_id = f"g{self.games_started}"
            self.games_started += 1
            start = self.curriculum.pick(seed, game_id, self.actor.policy_version)
            color = chess.WHITE
            if cfg.rollout.randomize_learner_color:
                color = bool(derive_rng(seed, "color", game_id).integers(2))
            opening = make_opening(seed, game_id, cfg.environment.opening_plies)
            if start is not None:
                color, opening = start["learner_white"], start["history"]
            session = GameSession(
                cfg.environment,
                cfg.communication.enabled,
                game_id,
                seed,
                color,
                self.pool.sample(seed, game_id),
                opening,
                protocol=Protocol.from_config(cfg),
                start_kind=start["kind"] if start else "standard",
            )
            opponents_reply([session])  # the opponent opens when the learner is second
            if not session.env.terminated:
                return session

    def collect(self) -> Rollout:
        cfg = self.config
        budget = cfg.rollout.learner_decisions_per_update
        resume = cfg.rollout.segment_mode == "resume"
        version = self.actor.policy_version
        rollout = Rollout(version, [])
        by_game: dict[str, list[TeamStep]] = defaultdict(list)
        started = time.perf_counter()
        critic_before = self.critic.seconds
        count = 0
        while True:
            if count < budget:
                while len(self.active) < cfg.rollout.parallel_games:
                    self.active.append(self._new_game())
            elif resume or not self.active:
                break
            games = self.active[: budget - count] if resume else list(self.active)
            before = [
                (
                    s.env.board.fen(),
                    _key_digest(s.env.board),
                    self.critic.value(s.env.board, s.learner_color),
                )
                for s in games
            ]
            decisions = decide(self.actor, [(s.env, s.learner_team) for s in games])
            for s, d in zip(games, decisions):
                s.push(chess.Move.from_uci(d.chosen_move))
            replies = opponents_reply(games)
            done = set()
            for s, d, (fen, key, value) in zip(games, decisions, before):
                terminated, truncated = s.env.terminated, s.env.horizon_reached
                z = s.env.result_for(s.learner_color) if terminated else 0
                by_game[s.game_id].append(
                    TeamStep(
                        game_id=s.game_id,
                        side="white" if s.learner_color else "black",
                        decision_index=s.decision_index,
                        policy_version=version,
                        opponent_version=s.opponent.version,
                        decision=d,
                        fen_before=fen,
                        fen_after=s.env.board.fen(),
                        history_key=key,
                        value_before=value,
                        value_next=0.0
                        if terminated or (truncated and cfg.ppo.cap_as_draw)
                        else self.critic.value(s.env.board, s.learner_color),
                        terminal_reward=cfg.ppo.beta_terminal_reward * z,
                        terminated=terminated,
                        truncated=truncated,
                        segment_end=terminated or truncated,
                        opponent_move=replies.get(s.game_id),
                        start_kind=s.start_kind,
                    )
                )
                s.decision_index += 1
                count += 1
                if self.on_step:
                    self.on_step(by_game[s.game_id][-1], count)
                if terminated or truncated:
                    done.add(s.game_id)
                    rollout.finished_games.append(game_summary(s, truncated))
            # Unserved games go first next time, so a small budget stays fair.
            rest = self.active[len(games) :]
            self.active = rest + [s for s in games if s.game_id not in done]
        if self.actor.policy_version != version:
            raise RuntimeError("policy changed during a rollout")
        rollout.steps = attach_advantages(by_game, cfg.ppo)
        raw = np.array([s.advantage_raw for s in rollout.steps])
        rollout.stats = {
            "learner_decisions": count,
            # Decisions followed, in this rollout, by the true end of their game.
            "terminal_reach": terminal_reach(by_game),
            "terminal_weight": terminal_weight(by_game, cfg.ppo.gamma * cfg.ppo.gae_lambda),
            "agent_steps": sum(len(s.decision.agent_steps) for s in rollout.steps),
            "advantage_mean": float(raw.mean()),
            "advantage_std": float(raw.std()),
            "seconds": time.perf_counter() - started,
            "critic_seconds": self.critic.seconds - critic_before,
            "critic_hit_rate": self.critic.hit_rate,
        }
        return rollout


def terminal_reach(by_game) -> float:
    n = sum(map(len, by_game.values()))
    return sum(len(x) for x in by_game.values() if x[-1].terminated) / n


def terminal_weight(by_game, decay: float) -> float:
    """Mean factor with which a game's true result enters a decision's advantage."""
    n = sum(map(len, by_game.values()))
    total = sum(
        decay ** (len(x) - 1 - i)
        for x in by_game.values()
        if x[-1].terminated
        for i in range(len(x))
    )
    return total / n


def attach_advantages(by_game: dict[str, list[TeamStep]], ppo) -> list[TeamStep]:
    """GAE per game segment, then one normalization over unique team decisions."""
    flat: list[TeamStep] = []
    for steps in by_game.values():
        steps[-1] = replace(steps[-1], segment_end=True)
        adv, _ = compute_gae(
            [s.value_before for s in steps],
            [s.value_next for s in steps],
            [s.terminal_reward for s in steps],
            [s.terminated for s in steps],
            [s.segment_end for s in steps],
            ppo.gamma,
            ppo.gae_lambda,
        )
        flat += [replace(s, advantage_raw=float(a)) for s, a in zip(steps, adv)]
    raw = [s.advantage_raw for s in flat]
    norm = (
        normalize_advantages(raw, ppo.min_normalize_batch)[0] if ppo.normalize_advantages else raw
    )
    return [replace(s, advantage_normalized=float(a)) for s, a in zip(flat, norm)]
