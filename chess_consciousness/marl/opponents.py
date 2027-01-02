"""Opponents that stay frozen for a whole game."""
from __future__ import annotations

from collections.abc import Sequence

import chess
import chess.engine
import numpy as np

from ..critic.stockfish import open_engine
from ..seeding import derive_rng
from .team import decide

_VALUE = {
    chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0,
}  # fmt: skip


def _legal(board: chess.Board) -> list[chess.Move]:
    return sorted(board.legal_moves, key=lambda m: m.uci())


class Opponent:
    version = "opponent"
    is_team = False  # True: the side needs its own TeamRuntime

    def choose(self, sessions: Sequence) -> list[chess.Move]:
        return [self.move(s.env.board, s.opponent_rng()) for s in sessions]

    def move(self, board: chess.Board, rng: np.random.Generator) -> chess.Move:
        raise NotImplementedError

    def close(self) -> None:
        pass


class RandomLegal(Opponent):
    version = "random_legal"

    def move(self, board, rng):
        moves = _legal(board)
        return moves[int(rng.integers(len(moves)))]


class GreedyMaterial(Opponent):
    """Mate in one, else best immediate material balance, seeded uniform ties.

    With `epsilon`, each move is instead uniformly random with that probability."""

    def __init__(self, epsilon: float = 0.0):
        self.epsilon = epsilon
        self.version = f"weak_greedy(eps={epsilon})" if epsilon else "greedy_material"

    def move(self, board, rng):
        if self.epsilon and rng.random() < self.epsilon:
            moves = _legal(board)
            return moves[int(rng.integers(len(moves)))]
        scored = []
        for m in _legal(board):
            gain = 0.0
            if board.is_en_passant(m):
                gain = 1.0
            elif board.is_capture(m):
                gain = _VALUE[board.piece_type_at(m.to_square)]
            if m.promotion:
                gain += _VALUE[m.promotion] - 1
            mover = _VALUE[m.promotion or board.piece_type_at(m.from_square)]
            board.push(m)
            if board.is_checkmate():
                gain = 1000.0
            elif board.is_attacked_by(board.turn, m.to_square):
                gain -= mover
            board.pop()
            scored.append((gain, m))
        best = max(g for g, _ in scored)
        ties = [m for g, m in scored if g == best]
        return ties[int(rng.integers(len(ties)))]


class WeakStockfish(Opponent):
    """Tiny fixed node budget mixed with seeded uniform random moves.

    Avoids Stockfish's own skill levels, whose randomness cannot be seeded. Uses an
    engine process separate from the critic's.
    """

    def __init__(self, path="stockfish", nodes=50, epsilon=0.3):
        self.nodes, self.epsilon = nodes, epsilon
        self.version = f"weak_stockfish(nodes={nodes},eps={epsilon})"
        self.engine = open_engine(path)

    def move(self, board, rng):
        if rng.random() < self.epsilon:
            moves = _legal(board)
            return moves[int(rng.integers(len(moves)))]
        limit = chess.engine.Limit(nodes=self.nodes)
        return self.engine.play(board, limit, game=object()).move

    def close(self):
        self.engine.quit()


class TeamOpponent(Opponent):
    """A frozen 16-adapter team (or the random actor) using the same consensus law."""

    is_team = True

    def __init__(self, actor, version: str, greedy: bool = False):
        self.actor, self.version, self.greedy = actor, version, greedy

    def choose(self, sessions):
        pairs = [(s.env, s.opponent_team) for s in sessions]
        return [
            chess.Move.from_uci(d.chosen_move) for d in decide(self.actor, pairs, self.greedy)
        ]


def make_opponent(kind: str, stockfish_path: str = "stockfish") -> Opponent:
    if kind == "random_legal":
        return RandomLegal()
    if kind == "greedy_material":
        return GreedyMaterial()
    if kind == "weak_greedy":
        return GreedyMaterial(epsilon=0.3)
    if kind == "weak_stockfish":
        return WeakStockfish(stockfish_path)
    if kind == "random_team":
        from ..agents.base import RandomPolicy

        return TeamOpponent(RandomPolicy(), "random_team")
    raise ValueError(f"unknown opponent {kind!r}")


class OpponentPool:
    """Seeded choice among fixed opponents and, optionally, historical snapshots."""

    def __init__(self, spec, stockfish_path="stockfish", self_play=None):
        spec = [{"kind": spec, "weight": 1.0}] if isinstance(spec, str) else spec
        self.fixed = [
            (make_opponent(s["kind"], stockfish_path), float(s.get("weight", 1))) for s in spec
        ]
        self.self_play = self_play
        self.snapshots: list[TeamOpponent] = []  # oldest first

    def sample(self, seed: int, game_id: str) -> Opponent:
        rng = derive_rng(seed, "opponent_choice", game_id)
        use_snapshot = rng.random()
        if self.snapshots and use_snapshot < self.self_play.snapshot_weight:
            if len(self.snapshots) == 1 or rng.random() < self.self_play.latest_prob:
                return self.snapshots[-1]
            return self.snapshots[int(rng.integers(len(self.snapshots) - 1))]
        weights = np.array([w for _, w in self.fixed])
        return self.fixed[int(rng.choice(len(self.fixed), p=weights / weights.sum()))][0]

    def close(self):
        for o, _ in self.fixed:
            o.close()
