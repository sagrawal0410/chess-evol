"""Causal-LM actor: exact sampling log-probabilities and matching recomputation.

Works for any Hugging Face causal LM with a chat template (Qwen3 by default).
Sampling and recomputation share one mask, temperature and log-softmax.

`exact` mode exists because half-precision kernels are not batch- or cache-invariant:
with a bf16 backbone, a KV-cached 16-token message was measured to differ from the
full forward pass by up to ~1 nat, enough to trip the PPO clip before any update.
In exact mode choices run unpadded, and each finished message is scored once through
the same unpadded full pass that PPO uses, still by the frozen sampling policy. The
sampling-time values stay in `token_logps`, and the drift is reported. It makes old and
new agree before an update; it cannot remove rounding noise after one. Prefer float32.
"""
from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import replace

import numpy as np
import torch

from .action_codec import ActionCodec
from .adapter_bank import AdapterBank
from .base import (
    COMM, DISCUSS, EVALUATE, LANGUAGE, PROPOSAL, VOTE,
    ActorBase, PhaseRequest, PhaseSample, forced_choice,
)  # fmt: skip
from .prompt_builder import PromptBuilder


def phase_is_text(request: PhaseRequest) -> bool:
    return request.phase in LANGUAGE


class ActorStats:
    def __init__(self):
        self.seconds: dict[str, float] = defaultdict(float)
        self.prompt_tokens: dict[str, int] = defaultdict(int)
        self.sampled_tokens: dict[str, int] = defaultdict(int)
        self.prefill_seconds = self.decode_seconds = self.rescore_seconds = 0.0
        self.drift_sum = self.drift_max = 0.0
        self.drift_n = 0

    def to_dict(self) -> dict:
        return {
            "phase_seconds": dict(self.seconds),
            "prompt_tokens": dict(self.prompt_tokens),
            "sampled_tokens": dict(self.sampled_tokens),
            "comm_prefill_seconds": self.prefill_seconds,
            "comm_decode_seconds": self.decode_seconds,
            "comm_rescore_seconds": self.rescore_seconds,
            "comm_logp_drift_mean": self.drift_sum / max(1, self.drift_n),
            "comm_logp_drift_max": self.drift_max,
        }


class LMActor(ActorBase):
    def __init__(
        self,
        bank: AdapterBank,
        tokenizer,
        *,
        max_context_tokens: int,
        max_new_tokens: int = 16,
        temperature: float = 1.0,
        choice_temperature: float = 1.0,
        max_batch: int = 8,
        mixed_adapters: bool = False,
        memory_messages: bool = True,
        exact: bool = True,
        prefix: str = "",
        phase_temperature: dict | None = None,
        phase_tokens: dict | None = None,
        prompt_style: str = "original",
        share: "LMActor | None" = None,
    ):
        """`prefix` selects an adapter bank ("" = learner). `share` reuses the prompt
        builder, codec and token mask of an actor on the same backbone."""
        self.bank, self.tokenizer, self.prefix = bank, tokenizer, prefix
        self.max_new_tokens, self.temperature = max_new_tokens, temperature
        self.choice_temperature = choice_temperature
        # Per-phase overrides; anything absent falls back to the two values above.
        self.phase_temperature = dict(phase_temperature or {})
        self.phase_tokens = dict(phase_tokens or {})
        self.max_batch, self.mixed_adapters = max_batch, mixed_adapters
        self.exact = exact
        self.policy_version = 0
        self.stats = ActorStats()
        self.device = next(iter(bank.base_params.values())).device
        self.eos_id = tokenizer.eos_token_id
        if share is not None:
            self.prompts, self.codec = share.prompts, share.codec
            self.comm_mask = share.comm_mask
            return
        self.prompts = PromptBuilder(
            tokenizer, max_context_tokens, max_new_tokens, memory_messages, prompt_style,
            self.phase_tokens.get(DISCUSS, 0), self.phase_tokens.get(EVALUATE, 0),
        )
        tail = tokenizer.apply_chat_template(
            [{"role": "user", "content": "Reply with one label only."}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        self.codec = ActionCodec(tokenizer, tail)
        self.prompts.labels = self.codec.labels
        # Natural-language mask: ordinary vocabulary plus EOS, no other control tokens
        # and no embedding rows beyond the tokenizer.
        size = bank.model.config.vocab_size
        mask = torch.zeros(size, dtype=torch.bool)
        mask[: len(tokenizer)] = True
        mask[list(tokenizer.added_tokens_decoder)] = False
        mask[self.eos_id] = True
        self.comm_mask = mask.to(self.device)

    def for_bank(self, prefix: str) -> "LMActor":
        return LMActor(
            self.bank,
            self.tokenizer,
            max_context_tokens=self.prompts.max_tokens,
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
            choice_temperature=self.choice_temperature,
            max_batch=self.max_batch,
            mixed_adapters=self.mixed_adapters,
            exact=self.exact,
            prefix=prefix,
            phase_temperature=self.phase_temperature,
            phase_tokens=self.phase_tokens,
            share=self,
        )

    # ---- shared numerics -------------------------------------------------------

    def temperature_of(self, phase: str) -> float:
        default = self.temperature if phase in LANGUAGE else self.choice_temperature
        return self.phase_temperature.get(phase) or default

    def _comm_logp(self, logits: torch.Tensor, phase: str = COMM) -> torch.Tensor:
        logits = logits.float().masked_fill(~self.comm_mask, float("-inf"))
        return torch.log_softmax(logits / self.temperature_of(phase), dim=-1)

    def _choice_logp(self, logits: torch.Tensor, allowed: Sequence[int], phase: str = VOTE):
        """Categorical over the allowed labels only (never the full vocabulary)."""
        index = torch.as_tensor(allowed, device=logits.device)
        scores = logits.index_select(-1, index).float()
        return torch.log_softmax(scores / self.temperature_of(phase), -1)

    @staticmethod
    def _ranking_logp(logp: torch.Tensor, ranking: Sequence[int]) -> torch.Tensor:
        """log P of drawing `ranking` in order, without replacement."""
        total, taken = 0.0, torch.zeros_like(logp, dtype=torch.bool)
        for k in ranking:
            rest = logp.masked_fill(taken, float("-inf"))
            total = total + rest[k] - torch.logsumexp(rest, -1)
            taken = taken.clone()
            taken[k] = True
        return total

    def _left_pad(self, rows: Sequence[Sequence[int]]):
        width = max(len(r) for r in rows)
        ids = torch.full((len(rows), width), self.eos_id, dtype=torch.long)
        mask = torch.zeros((len(rows), width), dtype=torch.long)
        for i, r in enumerate(rows):
            ids[i, width - len(r) :] = torch.as_tensor(r)
            mask[i, width - len(r) :] = 1
        positions = (mask.cumsum(-1) - 1).clamp(min=0)
        return ids.to(self.device), mask.to(self.device), positions.to(self.device)

    def _forward(self, ids, mask, positions, keep: int, cache=None, use_cache=False, names=None):
        extra = {"adapter_names": names} if names else {}
        out = self.bank.model(
            input_ids=ids,
            # Without padding let the backend use its plain causal path.
            attention_mask=None if bool(mask.all()) else mask,
            position_ids=positions,
            cache=cache,
            use_cache=use_cache,
            logits_to_keep=keep,
            **extra,
        )
        return out.logits, out.cache

    # ---- sampling --------------------------------------------------------------

    @torch.no_grad()
    def sample(self, requests: Sequence[PhaseRequest]) -> list[PhaseSample]:
        """Batches by phase kind and adapter; results do not depend on batch order
        because each request carries its own RNG."""
        results: list[PhaseSample | None] = [None] * len(requests)
        groups: dict[tuple, list[int]] = defaultdict(list)
        for i, q in enumerate(requests):
            if q.phase not in LANGUAGE and len(q.options) == 1:
                results[i] = forced_choice(q)
            else:
                # Exact mode may still write text in mixed batches, because every text is
                # rescored alone under its own adapter. Choices are not, so they stay apart.
                mixed = self.mixed_adapters and (phase_is_text(q) or not self.exact)
                adapter = "*" if mixed else self.prefix + q.adapter_id
                groups[(q.phase, adapter)].append(i)
        for (phase, adapter), members in groups.items():
            start = time.perf_counter()
            prompts = {i: self.prompts.build(requests[i]) for i in members}
            # Similar lengths together means less padding.
            members.sort(key=lambda i: len(prompts[i].input_ids))
            if adapter != "*":
                self.bank.activate(adapter)
            else:
                self.bank.model.eval()
            size = 1 if self.exact and phase not in LANGUAGE else self.max_batch
            for lo in range(0, len(members), size):
                chunk = members[lo : lo + size]
                qs = [requests[i] for i in chunk]
                built = [prompts[i] for i in chunk]
                names = [self.prefix + q.adapter_id for q in qs] if adapter == "*" else None
                run = self._sample_messages if phase in LANGUAGE else self._sample_choices
                samples = run(qs, built, names)
                if self.exact and phase in LANGUAGE:
                    samples = self._rescore(samples, [q.adapter_id for q in qs])
                for i, s in zip(chunk, samples):
                    results[i] = s
                    self.stats.prompt_tokens[phase] += len(s.prompt_input_ids)
                    self.stats.sampled_tokens[phase] += len(s.output_ids)
            self.stats.seconds[phase] += time.perf_counter() - start
        return results

    @staticmethod
    def _draw(logp: np.ndarray, rng: np.random.Generator, greedy: bool) -> int:
        if greedy:
            return int(np.argmax(logp))
        cum = np.cumsum(np.exp(logp.astype(np.float64)))
        return int(np.searchsorted(cum, rng.random() * cum[-1], side="right"))

    def _sample_choices(self, qs, built, names) -> list[PhaseSample]:
        ids, mask, pos = self._left_pad([b.input_ids for b in built])
        logits, _ = self._forward(ids, mask, pos, keep=1, names=names)
        out = []
        for row, (q, b) in enumerate(zip(qs, built)):
            allowed = self.codec.allowed(len(q.options))
            logp = self._choice_logp(logits[row, -1], allowed, q.phase).cpu().numpy()
            if not np.isfinite(logp).all():
                raise FloatingPointError(f"non-finite {q.phase} logits")
            k = self._draw(logp, q.rng, q.greedy)
            old, ranking = float(logp[k]), None
            if q.ranks > 1:
                picks, rest = [k], logp.copy()
                while len(picks) < min(q.ranks, len(logp)):
                    rest[picks[-1]] = -np.inf
                    shifted = rest - rest.max()  # keep the remaining mass representable
                    picks.append(self._draw(shifted, q.rng, q.greedy))
                ranking = tuple(picks)
                old = float(self._ranking_logp(torch.as_tensor(logp), ranking))
            out.append(
                PhaseSample(
                    phase=q.phase,
                    prompt_input_ids=b.input_ids,
                    output_ids=(allowed[k],),
                    old_logp=old,
                    choice_ranking=ranking,
                    valid_token_ids=allowed,
                    choice_table=q.options,
                    choice_index=k,
                    choice_logps=tuple(float(x) for x in logp),
                    token_logps=(float(logp[k]),),
                    entropy=float(-(np.exp(logp) * logp).sum()),
                    text=q.options[k],
                    truncated_memory=b.dropped,
                )
            )
        return out

    def _sample_messages(self, qs, built, names) -> list[PhaseSample]:
        ids, mask, pos = self._left_pad([b.input_ids for b in built])
        n, phase = len(qs), qs[0].phase
        limit = self.phase_tokens.get(phase) or self.max_new_tokens
        tokens: list[list[int]] = [[] for _ in range(n)]
        logps: list[list[float]] = [[] for _ in range(n)]
        entropy = [0.0] * n
        done = [False] * n
        cache = None
        for step in range(limit):
            start = time.perf_counter()
            logits, cache = self._forward(
                ids, mask, pos, keep=1, cache=cache, use_cache=True, names=names
            )
            # Draw on the device: moving the whole vocabulary to the host dominates otherwise.
            # MPS has no float64, so it keeps the host path.
            table = self._comm_logp(logits[:, -1], phase)
            table = (table if table.device.type == "cuda" else table.cpu()).double()
            if not torch.isfinite(table.max(-1).values).all():
                raise FloatingPointError("non-finite communication logits")
            p = table.exp()
            surprise = -torch.special.xlogy(p, p).sum(-1)
            uniform = [0.0 if done[i] or qs[i].greedy else qs[i].rng.random() for i in range(n)]
            cum = p.cumsum(-1)
            goal = torch.as_tensor(uniform, dtype=cum.dtype, device=cum.device) * cum[:, -1]
            picks = torch.searchsorted(cum, goal[:, None], right=True)[:, 0]
            if any(q.greedy for q in qs):
                greedy = torch.as_tensor([q.greedy for q in qs], device=cum.device)
                picks = torch.where(greedy, table.argmax(-1), picks)
            scores = table.gather(-1, picks[:, None])[:, 0].tolist()
            picks, surprise = picks.tolist(), surprise.tolist()
            elapsed = time.perf_counter() - start
            if step == 0:
                self.stats.prefill_seconds += elapsed
            else:
                self.stats.decode_seconds += elapsed
            nxt = []
            for i in range(n):
                if done[i]:
                    nxt.append(self.eos_id)  # filler; never recorded
                    continue
                k = picks[i]
                if not np.isfinite(scores[i]):
                    raise FloatingPointError("non-finite communication logits")
                tokens[i].append(k)
                logps[i].append(scores[i])
                entropy[i] += surprise[i]
                done[i] = k == self.eos_id
                nxt.append(k)
            if all(done):
                break
            ids = torch.as_tensor(nxt, device=self.device)[:, None]
            mask = torch.cat([mask, torch.ones_like(mask[:, :1])], dim=1)
            pos = pos[:, -1:] + 1
        out = []
        for i, b in enumerate(built):
            words = [t for t in tokens[i] if t != self.eos_id]
            out.append(
                PhaseSample(
                    phase=phase,
                    prompt_input_ids=b.input_ids,
                    output_ids=tuple(tokens[i]),
                    old_logp=float(np.sum(logps[i])),
                    token_logps=tuple(logps[i]),
                    entropy=entropy[i],
                    text=self.tokenizer.decode(words),
                    truncated_memory=b.dropped,
                )
            )
        return out

    def _rescore(self, samples: list[PhaseSample], adapters: list[str]) -> list[PhaseSample]:
        start = time.perf_counter()
        tokens: list = [None] * len(samples)
        for i in sorted(range(len(samples)), key=lambda i: adapters[i]):  # few switches
            self.bank.activate(self.prefix + adapters[i])
            tokens[i] = self.recompute_token_logps(samples[i], adapter_id=adapters[i]).cpu()
        exact = [float(t.double().sum()) for t in tokens]
        self.stats.rescore_seconds += time.perf_counter() - start
        for s, new in zip(samples, exact):
            drift = abs(new - s.old_logp)
            self.stats.drift_sum += drift
            self.stats.drift_n += 1
            self.stats.drift_max = max(self.stats.drift_max, drift)
        # The per-token values are the ones a token-level objective compares against.
        return [
            replace(s, old_logp=new, token_logps=tuple(t.tolist()))
            for s, new, t in zip(samples, exact, tokens)
        ]

    # ---- recomputation ---------------------------------------------------------

    def recompute_token_logps(self, sample: PhaseSample, *, adapter_id: str) -> torch.Tensor:
        """Per-token version of `recompute_logp` for one free-text sample."""
        if self.bank.active_name != self.prefix + adapter_id:
            raise RuntimeError(f"adapter {adapter_id} is not active")
        n = len(sample.output_ids)
        row = sample.prompt_input_ids + sample.output_ids[:-1]
        logits, _ = self._forward(*self._left_pad([row]), keep=n)
        target = torch.as_tensor(sample.output_ids, device=self.device)
        return self._comm_logp(logits[0, -n:], sample.phase).gather(-1, target[:, None])[:, 0]

    def recompute_logp(self, samples: Sequence[PhaseSample], *, adapter_id: str) -> torch.Tensor:
        """Log-probabilities of stored samples under the current adapter.

        Uses stored token IDs and masks only: nothing is re-rendered or re-sampled.
        The caller activates the adapter (training or not) beforehand. Forced samples
        return an exact, gradient-free zero.
        """
        if self.bank.active_name != self.prefix + adapter_id:
            raise RuntimeError(f"adapter {adapter_id} is not active")
        if self.exact and len(samples) > 1:
            return torch.cat([self.recompute_logp([s], adapter_id=adapter_id) for s in samples])
        result: list[torch.Tensor] = [torch.zeros((), device=self.device)] * len(samples)
        live = [i for i, s in enumerate(samples) if not s.forced]
        if not live:
            return torch.stack(result)
        # The last output token is never an input: it only gets predicted.
        rows = [samples[i].prompt_input_ids + samples[i].output_ids[:-1] for i in live]
        ids, mask, pos = self._left_pad(rows)
        keep = max(len(samples[i].output_ids) for i in live)
        logits, _ = self._forward(ids, mask, pos, keep=keep)
        for row, i in enumerate(live):
            s = samples[i]
            scores = logits[row, keep - len(s.output_ids) :]
            if s.valid_token_ids is None:
                target = torch.as_tensor(s.output_ids, device=self.device)
                logp = self._comm_logp(scores, s.phase).gather(-1, target[:, None]).sum()
            else:
                table = self._choice_logp(scores[-1], s.valid_token_ids, s.phase)
                if s.choice_ranking is not None:
                    logp = self._ranking_logp(table, s.choice_ranking)
                else:
                    logp = table[s.choice_index]
            result[i] = logp
        return torch.stack(result)


