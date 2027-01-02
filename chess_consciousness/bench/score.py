"""Offline scoring. Votes are recorded as full distributions at temperature 1, so every
voting temperature and every rule that reads a single ballot is scored without a model."""
from __future__ import annotations

import numpy as np

from .cases import NEAR

DRAWS = 256
RULES = ("plurality", "borda", "pairwise", "logit_sum")
# Rules that need recorded follow-up ballots: (rule, field). `first_ballot` is their control:
# plain plurality over the very same sampled first ballots.
FOLLOW_UPS = (("first_ballot", "first_votes"), ("runoff", "runoff"), ("elicited_borda", "elicited"))
CONFIDENCE_LEVELS = np.array([0.1, 0.3, 0.5, 0.7, 0.9])


def _tempered(logp: np.ndarray, t: float) -> np.ndarray:
    x = logp / t
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def sampled_rankings(logp: np.ndarray, rng, draws: int) -> np.ndarray:
    """[draws, voters, candidates]: candidate at each place, drawn without replacement
    (Gumbel perturbation is exactly the sequential masked categorical)."""
    noise = rng.gumbel(size=(draws,) + logp.shape)
    return np.argsort(-(logp + noise), axis=-1)


def tally(rankings: np.ndarray, rule: str, top_k: int = 3) -> np.ndarray:
    """[draws, candidates] points."""
    draws, voters, n = rankings.shape
    points = np.zeros((draws, n))
    if rule == "plurality":
        weights = [1.0]
    elif rule == "borda":
        weights = [float(top_k - k) for k in range(min(top_k, n))]
    elif rule == "pairwise":  # Copeland over complete sampled rankings
        place = np.argsort(rankings, axis=-1)
        ahead = (place[:, :, :, None] < place[:, :, None, :]).sum(1)
        return np.sign(ahead - ahead.transpose(0, 2, 1)).sum(-1).astype(float)
    else:
        raise ValueError(rule)
    d = np.arange(draws)[:, None]
    for k, w in enumerate(weights):
        np.add.at(points, (d, rankings[:, :, k]), w)
    return points


def winners(points: np.ndarray, rng) -> tuple[np.ndarray, np.ndarray]:
    """Seeded uniform tie-break. Returns (winner, tied?) per draw."""
    top = points >= points.max(-1, keepdims=True) - 1e-9
    noise = rng.random(points.shape) * top
    return noise.argmax(-1), top.sum(-1) > 1


def score_case(row: dict, values: dict, rule: str, temperature: float, rng) -> dict:
    """`row`: candidates [[proposer, uci]], voters {slot: logp per candidate}."""
    q = np.array([values[u]["v"] for _, u in row["candidates"]])
    w = np.array([values[u]["w"] for _, u in row["candidates"]])
    legal = np.array([x["v"] for x in values.values()])
    slots = list(row["voters"])
    raw = np.array([row["voters"][s] for s in slots])
    logp = _tempered(raw, temperature)
    n = len(q)
    eliminated = np.nan
    if rule in dict(FOLLOW_UPS):
        first = np.tile([row["first_votes"][x] for x in slots], (DRAWS, 1))
        if rule == "runoff":
            finals = np.array(row["finalists"])
            second = _tempered(np.array([row["runoff"][x] for x in slots]), temperature)
            points = np.zeros((DRAWS, n))
            points[:, finals] = tally(sampled_rankings(second, rng, DRAWS), "plurality")
            points[:, [k for k in range(n) if k not in finals]] = -1
            eliminated = float(not (q[finals] >= q.max() - NEAR).any())
        else:
            places = 1 if rule == "first_ballot" else 3
            points = np.zeros((DRAWS, n))
            for x in slots:
                ranked = [row["first_votes"][x]] if places == 1 else row["elicited"][x]
                for place, k in enumerate(ranked):
                    points[:, k] += places - place
        pick, tie = winners(points, rng)
    elif rule == "logit_sum":  # deterministic diagnostic, not a votable rule
        pick, tie = np.full(DRAWS, int(logp.sum(0).argmax())), np.zeros(DRAWS, bool)
        first = sampled_rankings(logp, rng, DRAWS)[:, :, 0]
    else:
        rankings = sampled_rankings(logp, rng, DRAWS)
        first = rankings[:, :, 0]
        pick, tie = winners(tally(rankings, rule), rng)
    p = np.exp(logp)
    near, best = q >= q.max() - NEAR, q >= q.max() - 1e-9
    own = {p_: k for k, (p_, _) in enumerate(row["candidates"])}
    others = np.array([[own.get(s) != k for k in range(n)] for s in slots])
    share = np.stack([(first == k).mean(1) for k in range(n)], -1)
    concentration = share.max(-1).mean()
    ent = -(np.where(share > 0, share * np.log(np.where(share > 0, share, 1)), 0)).sum(-1).mean()
    mates = [k for k, (_, u) in enumerate(row["candidates"]) if values[u]["m"] == 0]
    out = {
        "candidates": n,
        "p_best": best[pick].mean(),
        "p_near": near[pick].mean(),
        "regret": (q.max() - q[pick]).mean(),
        "regret_w": (w.max() - w[pick]).mean(),
        "proposal_regret": float(legal.max() - q.max()),
        "chance_near": near.mean(),
        "chance_regret": float((q.max() - q).mean()),
        "tie": tie.mean(),
        "vote_entropy": float(ent),
        "vote_top_share": float(concentration),
        "voter_near": float((p * near).sum(-1).mean()),
        # Expected number of votes the near-best moves get from pieces that did not propose them.
        "outside_support": float((p * near * others).sum()),
        "policy_entropy": float(-(p * logp).sum(-1).mean()),
    }
    mine = [p[i, own[s]] for i, s in enumerate(slots) if s in own]
    out["best_eliminated"] = eliminated
    out["self_vote"] = float(np.mean(mine)) if mine else np.nan
    out["mate_taken"] = float(np.isin(pick, mates).mean()) if mates else np.nan
    # Turns with a mate in one on the board, whether or not anyone proposed it.
    available = any(x["m"] == 0 for x in values.values())
    out["mate_proposed"] = float(bool(mates)) if available else np.nan
    out["mate_played"] = (out["mate_taken"] if mates else 0.0) if available else np.nan
    return out


def adaptive_case(quiet: dict, talk: dict, values: dict, temperature: float, rng, margin=1) -> dict:
    """Vote without discussion; discuss and vote again only when the lead is at most `margin`."""
    assert quiet["candidates"] == talk["candidates"]
    q = np.array([values[u]["v"] for _, u in quiet["candidates"]])
    picks = []
    for row in (quiet, talk):
        logp = _tempered(np.array(list(row["voters"].values())), temperature)
        points = tally(sampled_rankings(logp, rng, DRAWS), "plurality")
        picks.append(winners(points, rng)[0])
        if row is quiet:
            top = np.sort(points, -1)
            close = top[:, -1] - top[:, -2] <= margin
    pick = np.where(close, picks[1], picks[0])
    return {
        "regret": (q.max() - q[pick]).mean(),
        "p_near": (q[pick] >= q.max() - NEAR).mean(),
        "discussed": close.mean(),
    }


def auc(score: np.ndarray, hit: np.ndarray) -> float | None:
    """Chance that a good vote scores above a bad one (ties count half)."""
    good, bad = score[hit], np.sort(score[~hit])
    if not len(good) or not len(bad):
        return None
    below = np.searchsorted(bad, good, "left")
    upto = np.searchsorted(bad, good, "right")
    return float((below + upto).mean() / 2 / len(bad))


def confidence_report(rows: list[dict], cases: dict) -> dict:
    """Does stated confidence predict that the voter's own first vote was near-best?"""
    said, hit, signals = [], [], {k: [] for k in ("max_prob", "selected_prob", "neg_entropy", "margin")}
    for r in rows:
        q = np.array([cases[r["id"]]["values"][u]["v"] for _, u in r["candidates"]])
        near = q >= q.max() - NEAR
        if near.all():  # every vote is right: says nothing about judgement
            continue
        for slot, logp in r["voters"].items():
            pick = r["first_votes"][slot]
            c = np.exp(_tempered(np.array(r["confidence"][slot])[None], 1.0)[0])
            logp = np.array(logp)
            p, top = np.exp(logp), np.sort(np.exp(logp))
            said.append(float(c @ CONFIDENCE_LEVELS))
            hit.append(bool(near[pick]))
            signals["max_prob"].append(top[-1])
            signals["selected_prob"].append(p[pick])
            signals["neg_entropy"].append(float((p * logp).sum()))
            signals["margin"].append(top[-1] - top[-2])
    if not said:
        return {"votes": 0}
    said, hit = np.array(said), np.array(hit)
    base = hit.mean()
    bins = []
    for lo in np.arange(0, 1, 0.2):
        inside = (said >= lo) & (said < lo + 0.2)
        if inside.any():
            bins.append({"said": float(said[inside].mean()), "right": float(hit[inside].mean()),
                         "votes": int(inside.sum())})  # fmt: skip
    return {
        "votes": len(said),
        "said": float(said.mean()),
        "right": float(base),
        "brier": float(((said - hit) ** 2).mean()),
        "brier_constant": float(base * (1 - base)),  # always stating the average hit rate
        "auc": {"stated": auc(said, hit)} | {k: auc(np.array(v), hit) for k, v in signals.items()},
        "bins": bins,
    }


def bootstrap(values: np.ndarray, games: list[str], rng, draws: int = 1000) -> list[float]:
    """95% interval over whole games, because positions from one game are related."""
    names = sorted(set(games))
    index = np.array([names.index(g) for g in games])
    ok = ~np.isnan(values)
    sums = np.bincount(index[ok], values[ok], len(names))
    sizes = np.bincount(index[ok], minlength=len(names))
    pick = rng.integers(len(names), size=(draws, len(names)))
    total = sizes[pick].sum(1)
    means = sums[pick].sum(1)[total > 0] / total[total > 0]
    return [float(x) for x in np.percentile(means, [2.5, 97.5])]


def score_condition(rows: list[dict], cases: dict, rule="plurality", temperature=1.0) -> list[dict]:
    from ..seeding import derive_rng

    return [
        score_case(r, cases[r["id"]]["values"], rule, temperature, derive_rng(0, "score", r["id"]))
        for r in rows
        if len(r["candidates"]) > 1
    ]
