"""Rollout records. Actor inputs and trainer-only data live in separate fields."""
from __future__ import annotations

from dataclasses import dataclass

from ..agents.base import PhaseSample


@dataclass(frozen=True)
class AgentStep:
    agent_id: str  # persistent piece slot
    adapter_id: str  # usually the slot; differs only in adapter-swap evaluation
    view_text: str  # sanitized board the agent saw (diagnostics)
    square: str
    comm_sample: PhaseSample | None  # None when communication is disabled
    proposal_sample: PhaseSample | None  # None = NO_PROPOSAL
    vote_sample: PhaseSample
    discuss_sample: PhaseSample | None = None
    evaluate_sample: PhaseSample | None = None

    @property
    def samples(self) -> tuple[PhaseSample, ...]:
        s = (
            self.comm_sample, self.proposal_sample,
            self.discuss_sample, self.evaluate_sample, self.vote_sample,
        )  # fmt: skip
        return tuple(x for x in s if x is not None)

    @property
    def joint_old_logp(self) -> float:
        return sum(s.old_logp for s in self.samples)

    @property
    def has_gradient(self) -> bool:
        return any(not s.forced for s in self.samples)


@dataclass(frozen=True)
class TeamDecision:
    """Outcome of one collective decision. No engine information."""

    turn_index: int
    agent_steps: tuple[AgentStep, ...]
    messages: tuple[tuple[str, str], ...]  # as delivered
    candidates: tuple[tuple[str, str], ...]  # (proposer, canonical uci)
    votes: tuple[tuple[str, int], ...]
    counts: tuple[int, ...]
    chosen_proposer: str
    chosen_move: str  # absolute uci
    chosen_canonical: str
    tie_broken: bool
    discussion: tuple[tuple[str, str], ...] = ()  # public assessments, as delivered
    rankings: tuple[tuple[str, tuple[int, ...]], ...] = ()  # ranked ballots, best first


@dataclass(frozen=True)
class TeamStep:
    game_id: str
    side: str
    decision_index: int
    policy_version: int
    opponent_version: str
    decision: TeamDecision
    # ---- trainer-only from here on: never shown to actors ----
    fen_before: str
    fen_after: str
    history_key: str
    value_before: float
    value_next: float  # 0 when terminated
    terminal_reward: float
    terminated: bool
    truncated: bool  # ply horizon reached; not a draw
    segment_end: bool
    opponent_move: str | None = None
    advantage_raw: float | None = None
    advantage_normalized: float | None = None
    start_kind: str = "standard"


def phase_to_dict(s: PhaseSample | None, tokens: bool = False) -> dict | None:
    if s is None:
        return None
    d = {
        "text": s.text,
        "logp": s.old_logp,
        "entropy": s.entropy,
        "forced": s.forced,
        "output_ids": list(s.output_ids),
        "prompt_tokens": len(s.prompt_input_ids),
        "memory_dropped": s.truncated_memory,
    }
    if s.choice_table is not None:
        d["options"] = list(s.choice_table)
        d["index"] = s.choice_index
        d["option_logps"] = list(s.choice_logps)
        if s.choice_ranking is not None:
            d["ranking"] = list(s.choice_ranking)
    if tokens:
        d["prompt_input_ids"] = list(s.prompt_input_ids)
        d["valid_token_ids"] = None if s.valid_token_ids is None else list(s.valid_token_ids)
    return d


def decision_to_dict(dec: TeamDecision, tokens: bool = False) -> dict:
    """What the agents saw and did. Contains nothing from the engine."""
    return {
        "turn_index": dec.turn_index,
        "agents": [
            {
                "agent_id": a.agent_id,
                "adapter_id": a.adapter_id,
                "square": a.square,
                "board_seen": a.view_text,
                "communication": phase_to_dict(a.comm_sample, tokens),
                "proposal": phase_to_dict(a.proposal_sample, tokens),
                "vote": phase_to_dict(a.vote_sample, tokens),
                **{
                    name: phase_to_dict(s, tokens)
                    for name, s in (
                        ("deliberation", a.discuss_sample),
                        ("evaluation", a.evaluate_sample),
                    )
                    if s is not None
                },
            }
            for a in dec.agent_steps
        ],
        "discussion": [list(m) for m in dec.discussion],
        "rankings": {s: list(r) for s, r in dec.rankings},
        "messages": [list(m) for m in dec.messages],
        "candidates": [list(c) for c in dec.candidates],
        "votes": dict(dec.votes),
        "vote_counts": list(dec.counts),
        "chosen": {
            "proposer": dec.chosen_proposer,
            "uci": dec.chosen_move,
            "canonical": dec.chosen_canonical,
            "tie_broken": dec.tie_broken,
        },
    }


def step_to_dict(step: TeamStep, tokens: bool = False) -> dict:
    """Replay row: agent-visible data and trainer-only data are kept apart."""
    return {
        "game_id": step.game_id,
        "side": step.side,
        "decision_index": step.decision_index,
        "policy_version": step.policy_version,
        "opponent_version": step.opponent_version,
        **decision_to_dict(step.decision, tokens),
        "opponent_move": step.opponent_move,
        "start_kind": step.start_kind,
        "trainer_only": {
            "fen_before": step.fen_before,
            "fen_after": step.fen_after,
            "history_key": step.history_key,
            "value_before": step.value_before,
            "value_next": step.value_next,
            "terminal_reward": step.terminal_reward,
            "terminated": step.terminated,
            "truncated": step.truncated,
            "segment_end": step.segment_end,
            "advantage_raw": step.advantage_raw,
            "advantage_normalized": step.advantage_normalized,
        },
    }
