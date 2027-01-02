"""Single-token labels for constrained proposal and vote choices."""
from __future__ import annotations

from string import ascii_lowercase, ascii_uppercase, digits

MIN_LABELS = 64


def _pool():
    yield from ascii_uppercase
    for a in ascii_uppercase:
        for b in ascii_uppercase:
            yield a + b
    yield from ascii_lowercase
    yield from digits
    yield from "!#$%&*+-/=@^~|;:,.?_()[]{}"


class ActionCodec:
    """Label i always means "option i of the displayed table"; it has no fixed meaning."""

    def __init__(self, tokenizer, prompt_tail: str, count: int = MIN_LABELS):
        """`prompt_tail` is a real rendered prompt: labels must tokenize to exactly one
        extra token at that boundary."""
        self.labels: list[str] = []
        self.token_ids: list[int] = []
        prefix = tokenizer.encode(prompt_tail, add_special_tokens=False)
        special = set(tokenizer.all_special_ids)
        for label in _pool():
            ids = tokenizer.encode(label, add_special_tokens=False)
            if len(ids) != 1 or ids[0] in special or ids[0] in self.token_ids:
                continue
            if tokenizer.decode(ids) != label:
                continue
            joined = tokenizer.encode(prompt_tail + label, add_special_tokens=False)
            if joined != prefix + ids:
                continue
            self.labels.append(label)
            self.token_ids.append(ids[0])
            if len(self.labels) == count:
                return
        raise ValueError(f"only {len(self.labels)} reliable one-token labels; need {count}")

    def allowed(self, n: int) -> tuple[int, ...]:
        if not 1 <= n <= len(self.token_ids):
            raise ValueError(f"cannot label {n} options")
        return tuple(self.token_ids[:n])
