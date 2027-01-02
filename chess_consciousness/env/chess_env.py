"""Non-strategic chess environment: rules, identities, termination."""
from __future__ import annotations

from dataclasses import dataclass

import chess
import numpy as np

from .piece_registry import PieceID, PieceRegistry


MOVE_NOTES = ("none", "checks", "facts")


@dataclass(frozen=True)
class Displacement:
    """One physical piece movement; castling produces two per ply."""

    type_before: chess.PieceType
    type_after: chess.PieceType
    src: chess.Square
    dst: chess.Square


class ChessEnv:
    def __init__(self, game_id: str = "game", max_plies: int = 128, opening=()):
        self.board = chess.Board()
        self.registry = PieceRegistry()
        self.game_id = game_id
        self.max_plies = max_plies
        self._outcome: tuple[int, chess.Outcome | None] | None = None
        for uci in opening:
            self.step(chess.Move.from_uci(uci))

    def copy(self) -> "ChessEnv":
        new = object.__new__(ChessEnv)
        new.board = self.board.copy(stack=True)
        new.registry = self.registry.copy()
        new.game_id, new.max_plies, new._outcome = self.game_id, self.max_plies, self._outcome
        return new

    @property
    def side_to_move(self) -> chess.Color:
        return self.board.turn

    @property
    def ply(self) -> int:
        return len(self.board.move_stack)

    def outcome(self) -> chess.Outcome | None:
        """Fixed convention: claimable draws are claimed automatically."""
        if self._outcome is None or self._outcome[0] != self.ply:
            self._outcome = (self.ply, self.board.outcome(claim_draw=True))
        return self._outcome[1]

    @property
    def terminated(self) -> bool:
        return self.outcome() is not None

    @property
    def horizon_reached(self) -> bool:
        """Ply cap hit in a live position. This is truncation, never a draw."""
        return not self.terminated and self.ply >= self.max_plies

    def result_for(self, color: chess.Color) -> int:
        """z: +1 win, -1 loss, 0 draw or unfinished."""
        out = self.outcome()
        if out is None or out.winner is None:
            return 0
        return 1 if out.winner == color else -1

    def legal_by_slot(self) -> dict[str, list[chess.Move]]:
        """Own legal moves of the side to move, keyed by the moving piece's slot."""
        moves: dict[str, list[chess.Move]] = {}
        if not self.terminated:
            for move in self.board.legal_moves:
                moves.setdefault(self.registry.at(move.from_square).id.slot, []).append(move)
        return moves

    def draw_notes(self) -> dict[chess.Move, str]:
        """Legal moves that would end the game under the claimed-draw convention ("draw")
        or bring back an earlier position ("repeat"). Rule facts, not an evaluation."""
        board, notes = self.board, {}
        if self.terminated or board.halfmove_clock < 3:
            return notes  # nothing to return to since the last capture or pawn move
        probe, seen = board.copy(stack=True), {}
        for _ in range(board.halfmove_clock + 1):
            key = probe._transposition_key()
            seen[key] = seen.get(key, 0) + 1
            if not probe.move_stack:
                break
            probe.pop()
        claimable = max(seen.values()) > 1 or board.halfmove_clock >= 97
        for move in list(board.legal_moves):
            if board.is_irreversible(move):
                continue
            board.push(move)
            try:
                if claimable and board.can_claim_draw() and not board.is_checkmate():
                    notes[move] = "draw"
                elif board._transposition_key() in seen:
                    notes[move] = "repeat"
            finally:
                board.pop()
        return notes

    def move_notes(self, level: str) -> dict[chess.Move, tuple[str, ...]]:
        """What the rules say each legal move does: "mate", "stalemate", "check" and, at
        level "facts", "takes a <piece>". Immediate consequences only, never a judgement."""
        if level not in MOVE_NOTES:
            raise ValueError(f"move notes must be one of {MOVE_NOTES}, not {level!r}")
        board, notes = self.board, {}
        if level == "none" or self.terminated:
            return notes
        for move in list(board.legal_moves):
            kinds = []
            if level == "facts" and board.is_capture(move):
                taken = board.piece_type_at(move.to_square) or chess.PAWN  # en passant
                kinds.append(f"takes a {chess.piece_name(taken)}")
            board.push(move)
            try:
                if board.is_checkmate():
                    kinds.append("mate")
                elif board.is_check():
                    kinds.append("check")
                elif board.is_stalemate():
                    kinds.append("stalemate")
            finally:
                board.pop()
            if kinds:
                notes[move] = tuple(kinds)
        return notes

    def displacements(self, move: chess.Move) -> list[Displacement]:
        kind = self.board.piece_type_at(move.from_square)
        out = [Displacement(kind, move.promotion or kind, move.from_square, move.to_square)]
        if self.board.is_castling(move):
            rank = chess.square_rank(move.from_square)
            src, dst = (7, 5) if self.board.is_kingside_castling(move) else (0, 3)
            out.append(
                Displacement(
                    chess.ROOK, chess.ROOK, chess.square(src, rank), chess.square(dst, rank)
                )
            )
        return out

    def step(self, move: chess.Move) -> PieceID | None:
        if self.terminated:
            raise RuntimeError("game is over")
        if move not in self.board.legal_moves:
            raise ValueError(f"illegal move {move} in {self.board.fen()}")
        captured = self.registry.apply(self.board, move)
        self.board.push(move)
        self.registry.verify(self.board)
        return captured


def random_opening(rng: np.random.Generator, plies: int) -> list[str]:
    """Uniformly random legal prefix that does not end the game."""
    while True:
        env = ChessEnv()
        for _ in range(plies):
            moves = sorted(env.board.legal_moves, key=lambda m: m.uci())
            env.step(moves[int(rng.integers(len(moves)))])
            if env.terminated:
                break
        else:
            return [m.uci() for m in env.board.move_stack]
