"""Sanitized, immutable actor views.

Only this module (and the environment) reads the true board. Actors receive an
`ActorView`: plain strings in canonical coordinates, no Board, FEN or evaluation.

Canonical coordinates: friendly pawns always advance toward higher ranks. For
Black, ranks are mirrored; files never are. The mapping is its own inverse.
"""
from __future__ import annotations

from dataclasses import dataclass

import chess

from .chess_env import ChessEnv, Displacement

UNKNOWN, EMPTY = "?", "."
ALL_SQUARES = frozenset(chess.SQUARES)
_DIAGONAL = ((1, 1), (1, -1), (-1, 1), (-1, -1))
_STRAIGHT = ((1, 0), (-1, 0), (0, 1), (0, -1))
_JUMPS = ((1, 2), (2, 1), (-1, 2), (-2, 1), (1, -2), (2, -1), (-1, -2), (-2, -1))
_RAYS = {
    chess.BISHOP: _DIAGONAL,
    chess.ROOK: _STRAIGHT,
    chess.QUEEN: _DIAGONAL + _STRAIGHT,
}


def canonical_square(square: chess.Square, color: chess.Color) -> chess.Square:
    return square if color else chess.square_mirror(square)


def canonical_name(square: chess.Square, color: chess.Color) -> str:
    return chess.square_name(canonical_square(square, color))


def canonical_move(move: chess.Move, color: chess.Color) -> chess.Move:
    """Absolute -> canonical, and (being an involution) canonical -> absolute."""
    return chess.Move(
        canonical_square(move.from_square, color),
        canonical_square(move.to_square, color),
        move.promotion,
    )


def canonical_uci(move: chess.Move, color: chess.Color) -> str:
    return canonical_move(move, color).uci()


def _offset(square: int, df: int, dr: int) -> int | None:
    f, r = chess.square_file(square) + df, chess.square_rank(square) + dr
    return chess.square(f, r) if 0 <= f < 8 and 0 <= r < 8 else None


def geometric_sight(
    board: chess.Board,
    square: chess.Square,
    kind: chess.PieceType,
    color: chess.Color,
    king_sight: str = "global",
) -> frozenset[int]:
    """Visible squares, independent of legality (pins, checks) of any move."""
    if kind == chess.KING and king_sight == "global":
        return ALL_SQUARES
    seen = {square}
    if kind == chess.KING:
        seen |= {_offset(square, df, dr) for df, dr in _DIAGONAL + _STRAIGHT}
    elif kind == chess.KNIGHT:
        seen |= {_offset(square, df, dr) for df, dr in _JUMPS}
    elif kind == chess.PAWN:
        up = 1 if color else -1
        seen |= {_offset(square, df, up) for df in (-1, 0, 1)}
        first = _offset(square, 0, up)
        on_initial = chess.square_rank(square) == (1 if color else 6)
        if on_initial and board.piece_at(first) is None:
            seen.add(_offset(square, 0, 2 * up))
    else:
        for df, dr in _RAYS[kind]:
            sq = _offset(square, df, dr)
            while sq is not None:
                seen.add(sq)
                if board.piece_at(sq) is not None:
                    break
                sq = _offset(sq, df, dr)
    seen.discard(None)
    return frozenset(seen)


@dataclass(frozen=True)
class ActorView:
    slot: str
    current_type: str  # "knight"
    square: str  # canonical
    side_name: str  # "White" / "Black"
    turn_index: int
    sensor: str
    grid: tuple[tuple[str, ...], ...]  # canonical ranks 8..1, files a..h
    living_allies: tuple[str, ...]
    rule_metadata: str | None = None

    def board_text(self) -> str:
        return "\n".join(" ".join(row) for row in self.grid)

    def pieces_text(self) -> str:
        """The visible pieces in words: side, type, square. Derived from the grid alone,
        so it cannot disclose more than the grid does."""
        seen: dict[bool, dict[str, list[str]]] = {True: {}, False: {}}
        for r, row in enumerate(self.grid):
            for f, cell in enumerate(row):
                square = f"{'abcdefgh'[f]}{8 - r}"
                if cell in (UNKNOWN, EMPTY) or square == self.square:
                    continue
                enemy = cell.startswith("e")
                letter = cell[1] if enemy else cell.partition("=")[2] or cell[0]
                kind = chess.piece_name(chess.PIECE_SYMBOLS.index(letter.lower()))
                name = square if enemy else f"{cell.partition('=')[0]} {square}"
                seen[enemy].setdefault(kind, []).append(name)

        def side(groups):
            return "; ".join(f"{k} {', '.join(v)}" for k, v in groups.items()) or "none"

        return f"Enemies you see: {side(seen[True])}.\nAllies you see: {side(seen[False])}."


_SENSORS = {
    chess.PAWN: "the square(s) directly ahead and the two forward diagonals",
    chess.KNIGHT: "knight jump destinations",
    chess.BISHOP: "diagonal lines up to the first piece",
    chess.ROOK: "straight lines up to the first piece",
    chess.QUEEN: "straight and diagonal lines up to the first piece",
}


class Observer:
    def __init__(self, mode: str, king_sight: str = "global", rule_metadata: bool = False):
        if mode not in ("global", "heterogeneous"):
            raise ValueError(mode)
        self.mode, self.king_sight, self.rule_metadata = mode, king_sight, rule_metadata

    def sight(self, env: ChessEnv, color: chess.Color, slot: str) -> frozenset[int]:
        piece = env.registry.get(color, slot)
        if self.mode == "global":
            return ALL_SQUARES
        return geometric_sight(env.board, piece.square, piece.current_type, color, self.king_sight)

    def _sensor_text(self, kind: chess.PieceType) -> str:
        if self.mode == "global" or (kind == chess.KING and self.king_sight == "global"):
            return "full board"
        return "adjacent squares" if kind == chess.KING else _SENSORS[kind]

    def view(self, env: ChessEnv, color: chess.Color, slot: str, turn_index: int) -> ActorView:
        piece = env.registry.get(color, slot)
        if not piece.alive:
            raise ValueError(f"{slot} is captured and observes nothing")
        seen = self.sight(env, color, slot)

        def cell(sq: chess.Square) -> str:
            if sq not in seen:
                return UNKNOWN
            other = env.registry.at(sq)
            if other is None:
                return EMPTY
            letter = chess.piece_symbol(other.current_type).upper()
            if other.id.color != color:
                return "e" + letter
            promoted = other.current_type != other.original_type
            return other.id.slot + (f"={letter}" if promoted else "")

        grid = tuple(
            tuple(cell(canonical_square(chess.square(f, r), color)) for f in range(8))
            for r in range(7, -1, -1)
        )
        meta = None
        if self.rule_metadata:
            b = env.board
            meta = (
                f"castling kingside={b.has_kingside_castling_rights(color)} "
                f"queenside={b.has_queenside_castling_rights(color)}; en passant="
                + (canonical_name(b.ep_square, color) if b.ep_square is not None else "none")
            )
        return ActorView(
            slot=slot,
            current_type=chess.piece_name(piece.current_type),
            square=canonical_name(piece.square, color),
            side_name="White" if color else "Black",
            turn_index=turn_index,
            sensor=self._sensor_text(piece.current_type),
            grid=grid,
            living_allies=tuple(p.id.slot for p in env.registry.living(color)),
            rule_metadata=meta,
        )


def describe_enemy_move(
    parts: list[Displacement],
    seen_before: frozenset[int],
    seen_after: frozenset[int],
    color: chess.Color,
) -> str:
    """What one agent may know about the opponent's ply.

    Departure needs sight of the origin before the ply, arrival needs sight of the
    destination after it; an unseen half is never disclosed.
    """
    notes = []
    for d in parts:
        src, dst = canonical_name(d.src, color), canonical_name(d.dst, color)
        before = chess.piece_symbol(d.type_before).upper()
        after = chess.piece_symbol(d.type_after).upper()
        left, arrived = d.src in seen_before, d.dst in seen_after
        if left and arrived:
            promoted = f" becoming e{after}" if before != after else ""
            notes.append(f"e{before} moved {src} to {dst}{promoted}")
        elif left:
            notes.append(f"e{before} left {src}")
        elif arrived:
            notes.append(f"e{after} arrived at {dst}")
    return "; ".join(notes) if notes else "opponent acted"
