"""Simultaneous one-round broadcast and prompt-safe rendering of message text."""
from __future__ import annotations

import json
from collections.abc import Callable, Mapping

import numpy as np

from .piece_registry import SLOT_INDEX

Inbox = tuple[tuple[str, str], ...]  # ((sender slot, text), ...) in slot order


def quote_message(text: str) -> str:
    """Render untrusted text as one quoted line.

    Angle brackets are replaced so literal text such as "<|im_start|>" cannot be
    re-tokenized as a chat control token; JSON quoting escapes newlines and quotes.
    """
    text = text.replace("<", "\u2039").replace(">", "\u203a").replace("\ufffd", "")
    return json.dumps(text.strip(), ensure_ascii=False)


def deliver(messages: Mapping[str, str]) -> Inbox:
    """Everyone on the team receives the same complete set, after all were written."""
    return tuple(sorted(messages.items(), key=lambda kv: SLOT_INDEX[kv[0]]))


# Evaluation-time interventions on delivered messages.
MessageTransform = Callable[[dict[str, str], np.random.Generator], dict[str, str]]


def erase_messages(messages, rng):
    return {s: "" for s in messages}


def shuffle_messages(messages, rng):
    """Keep the set of texts, permute who appears to have sent them."""
    senders = list(messages)
    order = rng.permutation(len(senders))
    return {s: messages[senders[int(j)]] for s, j in zip(senders, order)}


TRANSFORMS: dict[str, MessageTransform | None] = {
    "normal": None,
    "erase": erase_messages,
    "shuffle": shuffle_messages,
}
