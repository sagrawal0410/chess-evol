"""Descriptive arena metrics. Vote centrality here is not evidence of causal leadership."""
from __future__ import annotations

import math
from collections import Counter, defaultdict

import chess
import numpy as np

from ..env.piece_registry import SLOTS, PieceRegistry
from ..marl.records import TeamDecision
from ..seeding import derive_rng


def wilson_interval(wins: int, n: int, z: float = 1.96) -> list[float] | None:
    if n == 0:
        return None
    p = wins / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z / (1 + z * z / n) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [max(0.0, mid - half), min(1.0, mid + half)]


def bootstrap_mean(clusters: list[list[float]], seed: int = 0, draws: int = 2000):
    """95% interval resampling whole clusters (opening pairs share an opening)."""
    clusters = [c for c in clusters if c]
    if len(clusters) < 2:
        return None
    rng = derive_rng(seed, "bootstrap")
    sums = np.array([sum(c) for c in clusters])
    sizes = np.array([len(c) for c in clusters])
    pick = rng.integers(len(clusters), size=(draws, len(clusters)))
    means = sums[pick].sum(1) / sizes[pick].sum(1)
    return [float(x) for x in np.percentile(means, [2.5, 97.5])]


def outcome_metrics(games: list[dict], seed: int = 0) -> dict:
    """Capped games are reported separately and never counted as draws."""
    done = [g for g in games if not g["truncated"]]
    w, d, l = (sum(g["result"] == r for g in done) for r in (1, 0, -1))
    points = {1: 1.0, 0: 0.5, -1: 0.0}
    pairs = defaultdict(list)
    for g in done:
        pairs[g["pair"]].append(points[g["result"]])
    n = len(done)
    return {
        "games": len(games),
        "finished": n,
        "wins": w,
        "draws": d,
        "losses": l,
        "capped": len(games) - n,
        "capped_fraction": (len(games) - n) / len(games) if games else 0.0,
        "score_finished_games": (w + 0.5 * d) / n if n else None,
        "score_ci95_bootstrap": bootstrap_mean(list(pairs.values()), seed),
        "win_rate_ci95_wilson": wilson_interval(w, n),
        "mean_plies": float(np.mean([g["plies"] for g in games])) if games else None,
        "terminations": dict(Counter(g["termination"] for g in games)),
        "score_by_color": {
            c: float(np.mean([points[g["result"]] for g in done if g["learner"] == c]))
            for c in ("white", "black")
            if any(g["learner"] == c for g in done)
        },
    }


def _entropy(counts) -> float:
    p = np.array([c for c in counts if c], dtype=float)
    p /= p.sum()
    return float(-(p * np.log(p)).sum())


def decision_metrics(decisions: list[TeamDecision]) -> dict:
    chosen, available, received = Counter(), Counter(), Counter()
    agree, together = Counter(), Counter()
    top_share, vote_entropy, n_candidates, ties, self_votes, votes = [], [], [], 0, 0, 0
    could_self_vote = 0
    texts = defaultdict(list)
    entropy, first, chance = defaultdict(list), defaultdict(list), defaultdict(list)
    tokens = 0
    for d in decisions:
        proposers = [p for p, _ in d.candidates]
        chosen[d.chosen_proposer] += 1
        available.update(proposers)
        n_candidates.append(len(proposers))
        top_share.append(max(d.counts) / sum(d.counts))
        vote_entropy.append(_entropy(d.counts))
        ties += d.tie_broken
        ballots = dict(d.votes)
        for voter, i in ballots.items():
            received[proposers[i]] += 1
            self_votes += proposers[i] == voter
            could_self_vote += voter in proposers
            votes += 1
        voters = sorted(ballots, key=SLOTS.index)
        for x in range(len(voters)):
            for y in range(x + 1, len(voters)):
                pair = f"{voters[x]}|{voters[y]}"
                together[pair] += 1
                agree[pair] += ballots[voters[x]] == ballots[voters[y]]
        for a in d.agent_steps:
            for s in a.samples:
                if not s.forced:
                    entropy[s.phase].append(s.entropy)
                    if s.choice_table is not None:
                        first[s.phase].append(s.choice_index == 0)
                        chance[s.phase].append(1 / len(s.choice_table))
            if a.comm_sample is not None:
                texts[a.agent_id].append(a.comm_sample.text.strip())
                tokens += len(a.comm_sample.output_ids)
    n = len(decisions)
    if not n:
        return {}
    all_texts = [t for v in texts.values() for t in v]
    out = {
        "decisions": n,
        "illegal_decisions": 0,  # any illegal decision raises instead of being counted
        "mean_candidates": float(np.mean(n_candidates)),
        "tie_fraction": ties / n,
        "vote_top_share": float(np.mean(top_share)),
        "vote_entropy": float(np.mean(vote_entropy)),
        "self_vote_fraction": self_votes / votes,
        "self_vote_when_possible": self_votes / could_self_vote,
        "chosen_fraction_by_slot": {s: chosen[s] / n for s in SLOTS},
        "chosen_when_proposing": {s: chosen[s] / available[s] for s in SLOTS if available[s]},
        "votes_received_fraction": {s: received[s] / votes for s in SLOTS},
        "pairwise_vote_agreement": {p: agree[p] / c for p, c in sorted(together.items())},
        "entropy": {p: float(np.mean(v)) for p, v in entropy.items()},
        # Label bias: how often the first displayed option wins, against uniform choice.
        "first_option": {
            p: {"chosen": float(np.mean(v)), "uniform": float(np.mean(chance[p]))}
            for p, v in first.items()
        },
    }
    if all_texts:
        out["communication"] = {
            "messages": len(all_texts),
            "tokens_total": tokens,
            "tokens_mean": tokens / len(all_texts),
            "empty_fraction": sum(not t for t in all_texts) / len(all_texts),
            "distinct_fraction": len(set(all_texts)) / len(all_texts),
            # 1.0 = a new text every time across that agent's board states
            "distinct_fraction_by_slot": {s: len(set(v)) / len(v) for s, v in texts.items()},
        }
    return out


def capture_metrics(games: list[dict]) -> dict:
    """Captures made and survival per learner piece, replayed from the move list."""
    captures, survived = Counter(), Counter()
    for g in games:
        board, registry = chess.Board(), PieceRegistry()
        learner = g["learner"] == "white"
        for uci in g["moves"]:
            move = chess.Move.from_uci(uci)
            mover = registry.at(move.from_square).id
            if registry.apply(board, move) is not None and mover.color == learner:
                captures[mover.slot] += 1
            board.push(move)
        survived.update(p.id.slot for p in registry.living(learner))
    n = max(1, len(games))
    return {
        "captures_per_game": {s: captures[s] / n for s in SLOTS},
        "survival_fraction": {s: survived[s] / n for s in SLOTS},
    }
