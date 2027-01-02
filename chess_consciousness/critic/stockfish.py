"""Frozen state-value critic: V(s, c) = P(win | s, c) - P(loss | s, c)."""
from __future__ import annotations

import math
import shutil
import time
from collections import OrderedDict

import chess
import chess.engine


class CriticError(RuntimeError):
    pass


def wdl_to_value(wdl: chess.engine.Wdl) -> float:
    total = wdl.wins + wdl.draws + wdl.losses
    if total <= 0:
        raise CriticError(f"invalid WDL {wdl}")
    value = (wdl.wins - wdl.losses) / total
    if not -1.0 <= value <= 1.0:
        raise CriticError(f"value {value} out of range")
    return value


def white_value_from_info(info: dict) -> float:
    """White-perspective value. WDL is required, except that mate scores have a sign."""
    if info.get("wdl") is not None:
        return wdl_to_value(info["wdl"].pov(chess.WHITE))
    score = info.get("score")
    if score is not None and score.is_mate():
        return 1.0 if score.pov(chess.WHITE) > chess.engine.Cp(0) else -1.0
    raise CriticError("engine returned no WDL; refusing to substitute centipawns")


def win_expectancy(cp: float) -> float:
    """Centipawns to [-1, 1] on the scale fitted to human games."""
    return 2 / (1 + math.exp(-0.00368208 * cp)) - 1


def white_expectancy_from_info(info: dict) -> float:
    """Below 0.94 without a forced mate; a mate is worth 0.949 to 0.999, more when nearer."""
    score = info["score"].pov(chess.WHITE)
    mate = score.mate()
    if mate is not None:
        return (1 if mate > 0 else -1) * (0.999 - 0.001 * min(abs(mate), 50))
    return 0.94 * win_expectancy(score.score())


def white_near_mate_from_info(info: dict) -> float:
    """Half the WDL value without a forced mate; 1, 0.85, 0.745, ... for mate in 1, 2, 3."""
    mate = info["score"].pov(chess.WHITE).mate()
    if mate:
        return (1 if mate > 0 else -1) * (0.5 + 0.5 * 0.7 ** (abs(mate) - 1))
    return 0.5 * white_value_from_info(info)


def history_key(board: chess.Board) -> tuple:
    """Everything engine evaluation may depend on: full FEN plus the reversible
    history that decides repetitions."""
    past = []
    b = board.copy(stack=True)
    for _ in range(min(board.halfmove_clock, len(b.move_stack))):
        b.pop()
        past.append(b._transposition_key())
    return (board.fen(), tuple(past))


class FrozenCritic:
    """Terminal handling, colour symmetry and a bounded LRU cache."""

    def __init__(self, cache_size: int = 200_000):
        self.cache_size = cache_size
        self._cache: OrderedDict = OrderedDict()
        self.hits = self.misses = 0
        self.seconds = 0.0

    def _white_value(self, board: chess.Board) -> float:
        raise NotImplementedError

    def describe(self) -> dict:
        raise NotImplementedError

    def value(self, board: chess.Board, color: chess.Color) -> float:
        if board.outcome(claim_draw=True) is not None:
            return 0.0  # the terminal reward carries the outcome
        key = history_key(board)
        if key in self._cache:
            self.hits += 1
            self._cache.move_to_end(key)
            white = self._cache[key]
        else:
            self.misses += 1
            start = time.perf_counter()
            white = self._white_value(board)
            self.seconds += time.perf_counter() - start
            self._cache[key] = white
            if len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return white if color == chess.WHITE else -white

    @property
    def hit_rate(self) -> float:
        n = self.hits + self.misses
        return self.hits / n if n else 0.0

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def open_engine(path: str, threads: int = 1, hash_mb: int = 32, wdl: bool = False):
    found = shutil.which(path)
    if not found:
        raise CriticError(f"Stockfish binary not found: {path!r} (brew install stockfish)")
    engine = chess.engine.SimpleEngine.popen_uci(found, timeout=30)
    options = {"Threads": threads, "Hash": hash_mb}
    if wdl:
        if "UCI_ShowWDL" not in engine.options:
            engine.quit()
            raise CriticError("this engine does not support UCI_ShowWDL")
        options["UCI_ShowWDL"] = True
    engine.configure(options)
    return engine


class StockfishCritic(FrozenCritic):
    def __init__(self, path="stockfish", nodes=1000, threads=1, hash_mb=32, cache_size=200_000,
                 value="wdl_win_minus_loss"):  # fmt: skip
        super().__init__(cache_size)
        self.value_kind = value
        self.nodes, self.threads, self.hash_mb = nodes, threads, hash_mb
        self.engine = open_engine(path, threads, hash_mb, wdl=True)
        self.version = self.engine.id.get("name", "unknown")

    def describe(self) -> dict:
        return {
            "engine": self.version,
            "nodes": self.nodes,
            "threads": self.threads,
            "hash_mb": self.hash_mb,
        } | ({"value": self.value_kind} if self.value_kind != "wdl_win_minus_loss" else {})

    def _white_value(self, board: chess.Board) -> float:
        # A fresh `game` token sends ucinewgame, clearing the hash table, so the value
        # depends only on the position and history, not on evaluation order.
        exact = last = None
        with self.engine.analysis(
            board, chess.engine.Limit(nodes=self.nodes), game=object()
        ) as analysis:
            for info in analysis:
                if "score" in info:
                    last = dict(info)
                    # A node limit can stop inside an aspiration search, leaving only a
                    # bound; prefer the last completed (exact) score.
                    if not info.get("lowerbound") and not info.get("upperbound"):
                        exact = last
        if last is None:
            raise CriticError(f"no evaluation for {board.fen()}")
        if self.value_kind == "win_expectancy":
            return white_expectancy_from_info(exact or last)
        if self.value_kind == "near_mate":
            return white_near_mate_from_info(exact or last)
        return white_value_from_info(exact or last)

    def close(self) -> None:
        self.engine.quit()


class MaterialCritic(FrozenCritic):
    """Engine-free stand-in for tests and smoke runs. Not for experiments."""

    WEIGHTS = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}

    def describe(self) -> dict:
        return {"engine": "material-test-critic"}

    def _white_value(self, board: chess.Board) -> float:
        diff = sum(
            w * (len(board.pieces(k, True)) - len(board.pieces(k, False)))
            for k, w in self.WEIGHTS.items()
        )
        # A small mobility term, so quiet test games still give non-zero advantages.
        reach = sum(
            len(board.attacks(sq)) * (1 if piece.color else -1)
            for sq, piece in board.piece_map().items()
        )
        return max(-1.0, min(1.0, diff / 39 + reach / 1000))


def make_critic(cfg) -> FrozenCritic:
    if cfg.kind == "material":
        return MaterialCritic(cfg.cache_size)
    return StockfishCritic(cfg.path, cfg.nodes, cfg.threads, cfg.hash_mb, cfg.cache_size, cfg.value)
