"""Actor protocol, exact per-phase samples, and a model-free random actor."""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from ..env.communication import Inbox
from ..env.observations import ActorView
from .memory import AgentMemory

COMM, PROPOSAL, VOTE = "communication", "proposal", "vote"
# Optional phases between proposals and votes: one public assessment, one private note.
DISCUSS, EVALUATE = "deliberation", "evaluation"
PHASES = (COMM, PROPOSAL, DISCUSS, EVALUATE, VOTE)
LANGUAGE = (COMM, DISCUSS, EVALUATE)  # free text; the other phases pick one option


@dataclass(frozen=True)
class PhaseSample:
    """Everything needed to recompute this sample's log-probability exactly.

    `output_ids` holds sampled tokens only: a sampled EOS is included, forced stops
    and padding never are. Raw IDs are authoritative; `text` is for logs.
    """

    phase: str
    prompt_input_ids: tuple[int, ...]
    output_ids: tuple[int, ...]
    old_logp: float
    # Choice phases: allowed label IDs. Communication: None = the actor's fixed mask.
    valid_token_ids: tuple[int, ...] | None = None
    choice_table: tuple[str, ...] | None = None
    choice_index: int | None = None
    choice_logps: tuple[float, ...] | None = None
    # Ranked ballots: options in order of preference, drawn without replacement from the
    # same distribution. `choice_index` is the first; `old_logp` covers the whole ranking.
    choice_ranking: tuple[int, ...] | None = None
    token_logps: tuple[float, ...] = ()
    entropy: float = 0.0
    text: str = ""
    forced: bool = False  # single option: p = 1, no gradient
    truncated_memory: int = 0  # memory pieces dropped to respect the prompt budget

    @property
    def attention_mask(self) -> tuple[int, ...]:
        return (1,) * len(self.prompt_input_ids)  # stored unpadded

    @property
    def sampled_token_mask(self) -> tuple[bool, ...]:
        return (True,) * len(self.output_ids)


@dataclass(frozen=True)
class PhaseRequest:
    """One agent's decision. Contains sanitized, agent-visible inputs only."""

    phase: str
    view: ActorView
    memory: AgentMemory
    adapter_id: str
    rng: np.random.Generator
    inbox: Inbox = ()
    options: tuple[str, ...] = ()  # displayed option texts (choice phases)
    comm_enabled: bool = True
    greedy: bool = False
    table: tuple[str, ...] = ()  # all candidate moves, for the free-text phases
    discussion: Inbox = ()  # teammates' assessments of the candidates
    notes: str | None = None  # this agent's own private evaluation
    ranks: int = 1  # options to rank on a ballot
    context: str = ""  # extra line before the question (follow-up ballots)
    ask: tuple[str, str] | None = None  # replaces a choice phase's heading and question


def forced_choice(request: PhaseRequest) -> PhaseSample:
    return PhaseSample(
        phase=request.phase,
        prompt_input_ids=(),
        output_ids=(),
        old_logp=0.0,
        choice_table=request.options,
        choice_index=0,
        choice_logps=(0.0,),
        text=request.options[0],
        forced=True,
    )


class Actor(Protocol):
    policy_version: int

    def sample(self, requests: Sequence[PhaseRequest]) -> list[PhaseSample]: ...

    def recompute_logp(self, samples: Sequence[PhaseSample], *, adapter_id: str) -> Any: ...


class ActorBase:
    """Per-agent convenience methods on top of batched `sample`."""

    policy_version = 0

    def sample(self, requests):
        raise NotImplementedError

    def sample_communication(self, view, memory, *, adapter_id, rng) -> PhaseSample:
        return self.sample([PhaseRequest(COMM, view, memory, adapter_id, rng)])[0]

    def sample_proposal(self, view, inbox, options, *, memory, adapter_id, rng):
        if not options:
            return None
        return self.sample(
            [PhaseRequest(PROPOSAL, view, memory, adapter_id, rng, inbox, tuple(options))]
        )[0]

    def sample_vote(self, view, inbox, candidates, *, memory, adapter_id, rng):
        return self.sample(
            [PhaseRequest(VOTE, view, memory, adapter_id, rng, inbox, tuple(candidates))]
        )[0]


class RandomPolicy(ActorBase):
    """Uniform messages, proposals and votes. No model, exact logprobs."""

    WORDS = ("", "attack", "defend", "hold", "help", "forward", "careful", "ready")

    def sample(self, requests):
        out = []
        for q in requests:
            if q.phase not in LANGUAGE and len(q.options) == 1:
                out.append(forced_choice(q))
                continue
            table = self.WORDS if q.phase in LANGUAGE else q.options
            n = len(table)
            i = 0 if q.greedy else int(q.rng.integers(n))
            logp = -math.log(n)
            comm = q.phase in LANGUAGE
            ranking = None
            if not comm and q.ranks > 1:
                order = range(n) if q.greedy else q.rng.permutation(n)
                ranking = tuple(int(j) for j in order)[: min(q.ranks, n)]
                i, logp = ranking[0], -sum(math.log(n - k) for k in range(len(ranking)))
            out.append(
                PhaseSample(
                    phase=q.phase,
                    prompt_input_ids=(),
                    output_ids=(i,),
                    old_logp=logp,
                    valid_token_ids=tuple(range(n)),
                    choice_table=None if comm else q.options,
                    choice_index=None if comm else i,
                    choice_logps=None if comm else (-math.log(n),) * n,
                    choice_ranking=ranking,
                    token_logps=(logp,),
                    entropy=math.log(n),
                    text=table[i],
                )
            )
        return out

    def recompute_logp(self, samples, *, adapter_id):
        return np.array([s.old_logp for s in samples])
