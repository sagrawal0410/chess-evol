"""Persistent piece identities layered on top of python-chess.

A slot is the piece's original home square identity. Captures kill a slot,
promotion changes only `current_type`, castling moves two slots.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import chess

SLOTS: tuple[str, ...] = (
    "P_a", "P_b", "P_c", "P_d", "P_e", "P_f", "P_g", "P_h",
    "N_b", "N_g", "B_c", "B_f", "R_a", "R_h", "Q_d", "K_e",
)  # fmt: skip
SLOT_INDEX = {s: i for i, s in enumerate(SLOTS)}


def slot_home(slot: str, color: chess.Color) -> chess.Square:
    rank = (1 if color else 6) if slot[0] == "P" else (0 if color else 7)
    return chess.square("abcdefgh".index(slot[2]), rank)


@dataclass(frozen=True)
class PieceID:
    color: chess.Color
    slot: str


@dataclass(frozen=True)
class PieceState:
    id: PieceID
    square: chess.Square | None
    current_type: chess.PieceType
    original_type: chess.PieceType
    alive: bool

    @property
    def adapter_id(self) -> str:
        return self.id.slot


class PieceRegistry:
    def __init__(self):
        """Ordinary starting position only; reach others by replaying legal moves."""
        self._states: dict[PieceID, PieceState] = {}
        self._by_square: dict[chess.Square, PieceID] = {}
        for color in chess.COLORS:
            for slot in SLOTS:
                pid = PieceID(color, slot)
                kind = chess.Piece.from_symbol(slot[0]).piece_type
                sq = slot_home(slot, color)
                self._states[pid] = PieceState(pid, sq, kind, kind, True)
                self._by_square[sq] = pid

    def copy(self) -> "PieceRegistry":
        new = object.__new__(PieceRegistry)
        new._states = dict(self._states)
        new._by_square = dict(self._by_square)
        return new

    def at(self, square: chess.Square) -> PieceState | None:
        pid = self._by_square.get(square)
        return self._states[pid] if pid else None

    def get(self, color: chess.Color, slot: str) -> PieceState:
        return self._states[PieceID(color, slot)]

    def living(self, color: chess.Color) -> list[PieceState]:
        """Living pieces of one side, in stable slot order."""
        states = (self._states[PieceID(color, s)] for s in SLOTS)
        return [s for s in states if s.alive]

    def _relocate(self, src: chess.Square, dst: chess.Square, new_type=None) -> None:
        pid = self._by_square.pop(src)
        state = self._states[pid]
        self._states[pid] = replace(
            state, square=dst, current_type=new_type or state.current_type
        )
        self._by_square[dst] = pid

    def apply(self, board_before: chess.Board, move: chess.Move) -> PieceID | None:
        """Update for a legal `move` about to be played on `board_before`.

        Returns the captured piece's ID, if any.
        """
        captured = None
        if board_before.is_capture(move):
            sq = move.to_square
            if board_before.is_en_passant(move):
                sq = chess.square(chess.square_file(sq), chess.square_rank(move.from_square))
            captured = self._by_square.pop(sq)
            self._states[captured] = replace(self._states[captured], square=None, alive=False)
        castling = board_before.is_castling(move)
        kingside = board_before.is_kingside_castling(move)
        self._relocate(move.from_square, move.to_square, move.promotion)
        if castling:
            rank = chess.square_rank(move.from_square)
            self._relocate(
                chess.square(7 if kingside else 0, rank), chess.square(5 if kingside else 3, rank)
            )
        return captured

    def verify(self, board: chess.Board) -> None:
        """Raise if identities and the authoritative board disagree."""
        ours = {
            sq: chess.Piece(self._states[pid].current_type, pid.color)
            for sq, pid in self._by_square.items()
        }
        if ours != board.piece_map():
            raise AssertionError(f"registry out of sync with board {board.fen()}")
