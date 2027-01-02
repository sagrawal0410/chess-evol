"""Private, bounded, per-agent and per-game memory. Holds only text the agent saw."""
from __future__ import annotations

from dataclasses import dataclass, field

from ..env.communication import Inbox, quote_message


@dataclass
class MemoryEntry:
    turn_index: int
    square: str | None = None  # where the agent stood when deciding
    own_message: str | None = None
    inbox: Inbox = ()
    own_proposal: str | None = None
    own_vote: str | None = None
    team_move: str | None = None
    events: list[str] = field(default_factory=list)

    def render(self, include_messages: bool) -> str:
        if self.square is None:
            parts = ["Before your first turn"]
        else:
            parts = [f"Turn {self.turn_index}: you stood on {self.square}"]
        if self.own_message is not None:
            parts.append(f"you said {quote_message(self.own_message)}")
        if include_messages:
            heard = [f"{s} {quote_message(t)}" for s, t in self.inbox if t.strip()]
            if heard:
                parts.append("heard " + ", ".join(heard))
        if self.square is not None:
            parts.append(f"you proposed {self.own_proposal or 'nothing'}")
            parts.append(f"you voted {self.own_vote}")
            parts.append(f"team played {self.team_move}")
        parts += [f"then {e}" if self.square else e for e in self.events]
        return "; ".join(parts) + "."


class AgentMemory:
    def __init__(self, max_turns: int = 2):
        self.max_turns = max_turns
        self.entries: list[MemoryEntry] = []

    def add(self, entry: MemoryEntry) -> None:
        self.entries.append(entry)
        del self.entries[: max(0, len(self.entries) - self.max_turns)]

    def add_event(self, text: str) -> None:
        """Attach an opponent event to the latest own turn."""
        if not self.entries:
            self.add(MemoryEntry(turn_index=0))
        if self.entries:  # max_turns may be 0
            self.entries[-1].events.append(text)

    def copy(self) -> "AgentMemory":
        new = AgentMemory(self.max_turns)
        new.entries = [
            MemoryEntry(**{**e.__dict__, "events": list(e.events)}) for e in self.entries
        ]
        return new
