"""One game: environment, learner team, and an opponent frozen for its duration."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable

import chess

from ..env.chess_env import ChessEnv, random_opening
from ..env.observations import Observer
from ..seeding import derive_rng
from .opponents import Opponent
from .team import Protocol, TeamRuntime


class GameSession:
    def __init__(
        self,
        env_cfg,
        comm_enabled: bool,
        game_id: str,
        seed: int,
        learner_color: chess.Color,
        opponent: Opponent,
        opening: Iterable[str] = (),
        adapter_map=None,
        protocol: Protocol = Protocol(),
        start_kind: str = "standard",
    ):
        self.start_kind = start_kind
        # The cap counts plies played here, not the history that led to the start.
        extra = len(tuple(opening)) if start_kind != "standard" else 0
        self.env = ChessEnv(game_id, env_cfg.max_game_plies + extra, opening)
        self.game_id, self.seed = game_id, seed
        self.learner_color, self.opponent = learner_color, opponent
        self.opening = tuple(opening)
        observer = Observer(env_cfg.observation, env_cfg.king_sight, env_cfg.expose_rule_metadata)

        def team(color, role, mapping=None):
            return TeamRuntime(
                observer, color, game_id, seed, role, env_cfg.memory_turns, comm_enabled, mapping,
                env_cfg.shuffle_options, protocol, env_cfg.draw_notes,
                env_cfg.move_notes,
            )

        self.learner_team = team(learner_color, "learner", adapter_map)
        self.opponent_team = team(not learner_color, "opponent") if opponent.is_team else None
        self.decision_index = 0

    def opponent_rng(self):
        return derive_rng(self.seed, "opponent_move", self.game_id, self.env.ply)

    def push(self, move: chess.Move) -> None:
        """Play a move and let the other side's agents perceive it."""
        learner_moved = self.env.side_to_move == self.learner_color
        watcher = self.opponent_team if learner_moved else self.learner_team
        if watcher is None:
            self.env.step(move)
            return
        before = watcher.sight(self.env)
        parts = self.env.displacements(move)
        self.env.step(move)
        watcher.on_opponent_move(before, parts, self.env)

    @property
    def opponent_to_move(self) -> bool:
        return not self.env.terminated and self.env.side_to_move != self.learner_color


def opponents_reply(sessions: Iterable[GameSession]) -> dict[str, str]:
    """Play one opponent ply wherever it is due; batches per opponent."""
    groups: dict[int, list[GameSession]] = defaultdict(list)
    for s in sessions:
        if s.opponent_to_move:
            groups[id(s.opponent)].append(s)
    played = {}
    for group in groups.values():
        for s, move in zip(group, group[0].opponent.choose(group)):
            s.push(move)
            played[s.game_id] = move.uci()
    return played


def make_opening(seed: int, game_id, plies: int) -> list[str]:
    return random_opening(derive_rng(seed, "opening", game_id), plies) if plies else []
