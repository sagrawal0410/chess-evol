"""The collective decision: simultaneous messages -> proposals -> votes -> fixed rule.

Optionally, between proposals and votes: public assessments, then private notes."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import chess
import numpy as np

from ..agents.base import (
    COMM, DISCUSS, EVALUATE, PROPOSAL, VOTE, Actor, PhaseRequest, PhaseSample,
)  # fmt: skip
from ..agents.memory import AgentMemory, MemoryEntry
from ..env.chess_env import ChessEnv, Displacement
from ..env.communication import Inbox, MessageTransform, deliver
from ..env.consensus import Candidate, ConsensusResult, order_candidates, resolve, resolve_ranked
from ..env.observations import ActorView, Observer, canonical_uci, describe_enemy_move
from ..env.piece_registry import SLOTS
from ..seeding import derive_rng
from .records import AgentStep, TeamDecision


@dataclass(frozen=True)
class Protocol:
    """How one decision is made. Defaults reproduce the original three-phase protocol."""

    public: bool = False  # teammates assess the proposals aloud
    private: bool = False  # each piece writes itself a note before voting
    ranks: int = 1  # 1 = plurality; k = Borda over each ballot's top k
    anonymous: bool = False  # candidates shown without their proposer

    @classmethod
    def from_config(cls, config) -> "Protocol":
        k = config.consensus
        return cls(
            public=config.deliberation.public_tokens > 0,
            private=config.deliberation.private_tokens > 0,
            ranks=k.top_k if k.rule == "ranked_borda" else 1,
            anonymous=k.anonymous,
        )


class TeamRuntime:
    """Per-game state of one side's agents: private memories and RNG namespace."""

    def __init__(
        self,
        observer: Observer,
        color: chess.Color,
        game_id: str,
        seed: int,
        role: str,
        memory_turns: int = 2,
        comm_enabled: bool = True,
        adapter_map: Mapping[str, str] | None = None,
        shuffle_options: bool = True,
        protocol: Protocol = Protocol(),
        draw_notes: bool = False,
        move_notes: str = "none",
    ):
        self.draw_notes, self.move_notes = draw_notes, move_notes
        self.protocol = protocol
        self.observer, self.color, self.game_id = observer, color, game_id
        self.seed, self.role, self.comm_enabled = seed, role, comm_enabled
        self.shuffle_options = shuffle_options
        self.adapter_map = {s: s for s in SLOTS} | dict(adapter_map or {})
        self.memories = {s: AgentMemory(memory_turns) for s in SLOTS}
        self.turn_index = 0

    def copy(self) -> "TeamRuntime":
        new = object.__new__(TeamRuntime)
        new.__dict__.update(self.__dict__)
        new.memories = {s: m.copy() for s, m in self.memories.items()}
        return new

    def rng(self, *keys) -> np.random.Generator:
        return derive_rng(self.seed, self.role, self.game_id, self.turn_index, *keys)

    # Opponent plies: capture sight before the ply, report through sight after it.
    def sight(self, env: ChessEnv) -> dict[str, frozenset[int]]:
        return {
            p.id.slot: self.observer.sight(env, self.color, p.id.slot)
            for p in env.registry.living(self.color)
        }

    def on_opponent_move(
        self, before: Mapping[str, frozenset[int]], parts: list[Displacement], env: ChessEnv
    ) -> None:
        for slot, after in self.sight(env).items():
            self.memories[slot].add_event(
                describe_enemy_move(parts, before[slot], after, self.color)
            )


@dataclass
class Turn:
    """Immutable inputs of one decision; all phases read the same board."""

    env: ChessEnv
    team: TeamRuntime
    views: dict[str, ActorView]
    legal: dict[str, list[chess.Move]]
    draws: dict[str, str] = field(default_factory=dict)  # canonical move -> draw | repeat
    facts: dict[str, tuple[str, ...]] = field(default_factory=dict)  # ChessEnv.move_notes


FACT_WORDS = {
    "mate": "is checkmate and wins the game at once",
    "stalemate": "is stalemate and ends the game as a draw at once",
    "check": "gives check",
}


def rule_text(turn: Turn, moves) -> str:
    """One line of rule facts about the shown moves; the same for every reader."""
    out = []
    kinds = {k for m in moves for k in turn.facts.get(m, ())}
    for kind in [k for k in FACT_WORDS if k in kinds] + sorted(kinds - set(FACT_WORDS)):
        hit = sorted({m for m in moves if kind in turn.facts.get(m, ())})
        out.append(f"{', '.join(hit)} {FACT_WORDS.get(kind, kind)}")
    for kind, words in (
        ("draw", "would end the game as a draw at once (repetition or 50-move rule)"),
        ("repeat", "would bring back an earlier position; a third time is a draw"),
    ):
        hit = sorted({m for m in moves if turn.draws.get(m) == kind})
        if hit:
            out.append(f"{', '.join(hit)} {words}")
    return "Rule note: " + ". ".join(out) + "." if out else ""


def begin_turn(env: ChessEnv, team: TeamRuntime) -> Turn:
    if env.side_to_move != team.color or env.terminated:
        raise RuntimeError("no decision phase here")
    team.turn_index += 1
    views = {
        p.id.slot: team.observer.view(env, team.color, p.id.slot, team.turn_index)
        for p in env.registry.living(team.color)
    }
    legal = {
        slot: sorted(moves, key=lambda m: canonical_uci(m, team.color))
        for slot, moves in env.legal_by_slot().items()
    }
    notes = env.draw_notes() if team.draw_notes else {}
    facts = env.move_notes(team.move_notes)
    return Turn(
        env, team, views, legal,
        {canonical_uci(m, team.color): k for m, k in notes.items()},
        {canonical_uci(m, team.color): k for m, k in facts.items()},
    )  # fmt: skip


def _request(turn: Turn, slot: str, phase: str, greedy: bool, salt=(), **kw) -> PhaseRequest:
    team = turn.team
    return PhaseRequest(
        phase=phase,
        view=turn.views[slot],
        memory=team.memories[slot],
        adapter_id=team.adapter_map[slot],
        rng=team.rng(slot, phase, *salt),
        comm_enabled=team.comm_enabled,
        greedy=greedy,
        **kw,
    )


def _displayed(turn: Turn, slot: str, phase: str, options: tuple[str, ...], salt) -> tuple:
    """This agent's option order. Untrained models favour early labels, so a fixed order
    would favour particular moves. The stream is separate from the agent's own sampling.
    Option texts are unique, so a choice maps back through its text."""
    if not turn.team.shuffle_options:
        return options
    order = turn.team.rng(slot, phase, "option_order", *salt).permutation(len(options))
    return tuple(options[int(j)] for j in order)


def _scatter(actor: Actor, keyed: list[tuple[tuple[int, str], PhaseRequest]], n: int):
    """Sample all requests in one go; return one {slot: sample} dict per turn."""
    out: list[dict[str, PhaseSample]] = [{} for _ in range(n)]
    for ((i, slot), _), sample in zip(keyed, actor.sample([q for _, q in keyed])):
        out[i][slot] = sample
    return out


def sample_messages(actor: Actor, turns: Sequence[Turn], greedy=False, salt=()):
    keyed = [
        ((i, s), _request(t, s, COMM, greedy, salt))
        for i, t in enumerate(turns)
        if t.team.comm_enabled
        for s in t.views
    ]
    return _scatter(actor, keyed, len(turns))


@dataclass
class Downstream:
    proposals: dict[str, PhaseSample]
    candidates: list[Candidate]
    votes: dict[str, PhaseSample]
    ballots: dict[str, int]  # voter -> index into `candidates` (not the displayed index)
    result: ConsensusResult
    rankings: dict[str, tuple[int, ...]]  # same indices, best first; empty for plurality
    discuss: dict[str, PhaseSample]
    notes: dict[str, PhaseSample]
    discussion: Inbox


def sample_proposals(actor: Actor, turns: Sequence[Turn], inboxes, greedy=False, salt=()):
    keyed = []
    for i, t in enumerate(turns):
        for slot in t.views:
            if slot in t.legal:
                options = tuple(canonical_uci(m, t.team.color) for m in t.legal[slot])
                note = rule_text(t, options)
                options = _displayed(t, slot, PROPOSAL, options, salt)
                q = _request(
                    t, slot, PROPOSAL, greedy, salt, inbox=inboxes[i], options=options, context=note
                )
                keyed.append(((i, slot), q))
    return _scatter(actor, keyed, len(turns))


def candidate_table(turn: Turn, texts: Mapping[str, str]) -> list[Candidate]:
    """`texts` maps proposer -> canonical move."""
    color = turn.team.color
    moves = {s: {canonical_uci(m, color): m for m in legal} for s, legal in turn.legal.items()}
    cands = order_candidates([Candidate(s, moves[s][uci], uci) for s, uci in texts.items()])
    if not cands:
        raise RuntimeError(f"no proposals on a live board: {turn.env.board.fen()}")
    return cands


def candidate_text(turn: Turn, c: Candidate) -> str:
    return c.uci if turn.team.protocol.anonymous else f"{c.proposer} {c.uci}"


def sample_language(
    actor: Actor, turns, inboxes, tables, phase, discussions=None, greedy=False, salt=()
):
    """Free text about the candidates, for the turns whose protocol has this phase."""
    keyed = []
    for i, t in enumerate(turns):
        on = t.team.protocol.public if phase == DISCUSS else t.team.protocol.private
        for slot in t.views if on and len(tables[i]) > 1 else ():
            table = tuple(candidate_text(t, c) for c in tables[i])
            table = _displayed(t, slot, phase, table, salt)
            extra = {"discussion": discussions[i]} if discussions else {}
            extra["context"] = rule_text(t, [c.uci for c in tables[i]])
            q = _request(t, slot, phase, greedy, salt, inbox=inboxes[i], table=table, **extra)
            keyed.append(((i, slot), q))
    return _scatter(actor, keyed, len(turns))


def sample_votes(
    actor: Actor, turns, inboxes, tables, discussions, notes, greedy=False, salt=(), follow_up=None
):
    """`follow_up(i, slot)` may return request fields for a second ballot: narrower
    `options`, a `context` line or another question (`ask`)."""
    keyed = []
    for i, t in enumerate(turns):
        table = tuple(candidate_text(t, c) for c in tables[i])
        for slot in t.views:
            extra = follow_up(i, slot) if follow_up else {}
            options = _displayed(t, slot, VOTE, extra.pop("options", table), salt)
            note = notes[i].get(slot)
            context = [rule_text(t, [c.uci for c in tables[i]]), extra.pop("context", "")]
            extra["context"] = "\n".join(c for c in context if c)
            q = _request(
                t, slot, VOTE, greedy, salt, inbox=inboxes[i], options=options,
                discussion=discussions[i], notes=note.text if note else None,
                ranks=1 if follow_up else t.team.protocol.ranks, **extra,
            )  # fmt: skip
            keyed.append(((i, slot), q))
    return _scatter(actor, keyed, len(turns))


def propose_and_vote(
    actor: Actor, turns: Sequence[Turn], inboxes: Sequence, greedy=False, salt=()
) -> list[Downstream]:
    """Everything after message delivery. Re-run by interventions with other inboxes."""
    how = {"greedy": greedy, "salt": salt}
    proposals = sample_proposals(actor, turns, inboxes, **how)
    tables = [
        candidate_table(t, {slot: s.text for slot, s in p.items()})
        for t, p in zip(turns, proposals)
    ]
    discuss = sample_language(actor, turns, inboxes, tables, DISCUSS, **how)
    discussions = [deliver({slot: s.text for slot, s in d.items()}) for d in discuss]
    notes = sample_language(actor, turns, inboxes, tables, EVALUATE, discussions, **how)
    votes = sample_votes(actor, turns, inboxes, tables, discussions, notes, **how)
    out = []
    for i, t in enumerate(turns):
        index = {candidate_text(t, c): k for k, c in enumerate(tables[i])}
        ballots = {slot: index[s.text] for slot, s in votes[i].items()}
        if set(ballots) != set(t.views):
            raise RuntimeError("every living agent must cast exactly one vote")
        # The tie-break stream belongs to the environment, not to any actor.
        tie, ranks, rankings = t.team.rng("tie", *salt), t.team.protocol.ranks, {}
        if ranks > 1:
            rankings = {
                slot: tuple(index[s.choice_table[k]] for k in s.choice_ranking or (0,))
                for slot, s in votes[i].items()
            }
            result = resolve_ranked(tables[i], rankings, ranks, tie)
        else:
            result = resolve(tables[i], ballots, tie)
        if result.winner.move not in t.env.board.legal_moves:
            raise RuntimeError(f"illegal consensus move {result.winner}")
        out.append(
            Downstream(
                proposals[i], tables[i], votes[i], ballots, result, rankings,
                discuss[i], notes[i], discussions[i],
            )  # fmt: skip
        )
    return out


def decide(
    actor: Actor,
    pairs: Sequence[tuple[ChessEnv, TeamRuntime]],
    greedy: bool = False,
    message_transform: MessageTransform | None = None,
) -> list[TeamDecision]:
    """One full decision for each (env, team). Does not move pieces."""
    turns = [begin_turn(env, team) for env, team in pairs]
    comms = sample_messages(actor, turns, greedy)
    inboxes = []
    for t, c in zip(turns, comms):
        texts = {slot: s.text for slot, s in c.items()}
        if message_transform is not None and texts:
            texts = message_transform(texts, t.team.rng("message_transform"))
        inboxes.append(deliver(texts))
    decisions = []
    for t, comm, inbox, d in zip(
        turns, comms, inboxes, propose_and_vote(actor, turns, inboxes, greedy)
    ):
        won = d.result.winner
        steps = []
        for slot, view in t.views.items():
            proposal, vote, message = d.proposals.get(slot), d.votes[slot], comm.get(slot)
            steps.append(
                AgentStep(
                    agent_id=slot,
                    adapter_id=t.team.adapter_map[slot],
                    view_text=view.board_text(),
                    square=view.square,
                    comm_sample=message,
                    proposal_sample=proposal,
                    vote_sample=vote,
                    discuss_sample=d.discuss.get(slot),
                    evaluate_sample=d.notes.get(slot),
                )
            )
            t.team.memories[slot].add(
                MemoryEntry(
                    turn_index=t.team.turn_index,
                    square=view.square,
                    own_message=message.text if message else None,
                    inbox=inbox,
                    own_proposal=proposal.text if proposal else None,
                    own_vote=vote.text,
                    team_move=f"{won.proposer} {won.uci}",
                )
            )
        decisions.append(
            TeamDecision(
                turn_index=t.team.turn_index,
                agent_steps=tuple(steps),
                messages=inbox,
                candidates=tuple((c.proposer, c.uci) for c in d.candidates),
                votes=tuple(d.ballots.items()),
                counts=d.result.counts,
                chosen_proposer=won.proposer,
                chosen_move=won.move.uci(),
                chosen_canonical=won.uci,
                tie_broken=d.result.tie_broken,
                discussion=d.discussion,
                rankings=tuple(d.rankings.items()),
            )
        )
    return decisions
