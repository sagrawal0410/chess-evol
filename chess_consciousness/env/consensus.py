"""Fixed consensus rules (plurality, Borda over ranked ballots). Pure: no engine, no learned part, no privileged voter."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import chess
import numpy as np

from .piece_registry import SLOT_INDEX


@dataclass(frozen=True)
class Candidate:
    proposer: str
    move: chess.Move  # absolute; never shown to actors
    uci: str  # canonical


@dataclass(frozen=True)
class ConsensusResult:
    winner: Candidate
    counts: tuple[int, ...]
    tied: tuple[int, ...]  # indices sharing the top count

    @property
    def tie_broken(self) -> bool:
        return len(self.tied) > 1


def order_candidates(proposals: Sequence[Candidate]) -> list[Candidate]:
    return sorted(proposals, key=lambda c: (SLOT_INDEX[c.proposer], c.uci))


def resolve(
    candidates: Sequence[Candidate], votes: Mapping[str, int], rng: np.random.Generator
) -> ConsensusResult:
    """`votes` maps every living voter to one index into `candidates`."""
    if not candidates:
        raise ValueError("no proposals on a nonterminal board: implementation bug")
    if not votes:
        raise ValueError("no votes")
    counts = [0] * len(candidates)
    for voter, index in votes.items():
        if not 0 <= index < len(candidates):
            raise ValueError(f"{voter} voted for unknown candidate {index}")
        counts[index] += 1
    return _pick(candidates, counts, rng)


def resolve_ranked(
    candidates: Sequence[Candidate],
    ballots: Mapping[str, Sequence[int]],
    top_k: int,
    rng: np.random.Generator,
) -> ConsensusResult:
    """Borda: a voter's first choice earns `top_k` points, the next one fewer, and so on."""
    if not candidates or not ballots:
        raise ValueError("ranked voting needs candidates and ballots")
    counts = [0] * len(candidates)
    for voter, ranking in ballots.items():
        if len(set(ranking)) != len(ranking) or len(ranking) != min(top_k, len(candidates)):
            raise ValueError(f"{voter} returned a malformed ranking {ranking}")
        for place, index in enumerate(ranking):
            if not 0 <= index < len(candidates):
                raise ValueError(f"{voter} ranked unknown candidate {index}")
            counts[index] += top_k - place
    return _pick(candidates, counts, rng)


def _pick(candidates, counts, rng) -> ConsensusResult:
    top = max(counts)
    tied = tuple(i for i, c in enumerate(counts) if c == top)
    pick = tied[int(rng.integers(len(tied)))] if len(tied) > 1 else tied[0]
    return ConsensusResult(candidates[pick], tuple(counts), tied)
