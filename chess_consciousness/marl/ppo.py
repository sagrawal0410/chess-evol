"""Per-agent clipped policy objective with one shared team advantage. No value loss."""
from __future__ import annotations

import math
from collections import defaultdict
from functools import partial
from types import SimpleNamespace

import torch

from ..agents.adapter_bank import AdapterBank
from ..agents.base import LANGUAGE, PHASES
from ..env.piece_registry import SLOTS
from ..seeding import derive_rng
from .records import AgentStep, TeamStep


class PPOError(RuntimeError):
    pass


def clipped_objective(log_ratio: torch.Tensor, advantage, eps: float) -> torch.Tensor:
    ratio = log_ratio.exp()
    return torch.minimum(ratio * advantage, ratio.clamp(1 - eps, 1 + eps) * advantage)


def trained_samples(step: AgentStep, phases=PHASES) -> list:
    return [s for s in step.samples if not s.forced and s.phase in phases]


def group_by_adapter(steps: list[TeamStep], version: int, phases=PHASES) -> dict[str, list]:
    """Copy each team decision's advantage to every agent alive in it."""
    groups: dict[str, list[tuple[AgentStep, float]]] = defaultdict(list)
    for step in steps:
        if step.policy_version != version:
            raise PPOError(
                f"stale rollout: collected by policy {step.policy_version}, updating {version}"
            )
        if step.advantage_normalized is None:
            raise PPOError("advantages were not computed")
        for a in step.decision.agent_steps:
            if trained_samples(a, phases):
                groups[a.adapter_id].append((a, step.advantage_normalized))
    return groups


def _agent_log_ratios(actor, steps: list[AgentStep], adapter: str, phases=PHASES) -> list[dict]:
    """Per agent step, new - old log-probability by phase, from stored inputs only."""
    live = [trained_samples(step, phases) for step in steps]
    new = iter(actor.recompute_logp([s for x in live for s in x], adapter_id=adapter))
    return [{s.phase: next(new) - s.old_logp for s in x} for x in live]


def phasewise_update(actor, adapter: str, part, cfg, scale: float):
    """Backward pass of one microbatch with a separate clipped ratio per phase.

    Phases are backpropagated one at a time, so memory stays at one forward pass and each
    phase's gradient norm can be read off. Every phase's loss is averaged over the agent
    steps that contain it. Yields (phase, loss, log ratio of the whole sample, advantage).
    """
    for step, advantage in part:
        for s in trained_samples(step, cfg.train_phases):
            if s.phase in LANGUAGE and cfg.language_objective == "token":
                new = actor.recompute_token_logps(s, adapter_id=adapter)
                old = torch.as_tensor(s.token_logps, device=new.device, dtype=new.dtype)
                delta = new - old
                objective = clipped_objective(delta, advantage, cfg.clip_eps).mean()
                total = delta.detach().sum()
            else:
                delta = actor.recompute_logp([s], adapter_id=adapter)[0] - s.old_logp
                objective, total = clipped_objective(delta, advantage, cfg.clip_eps), delta.detach()
            loss = -objective * scale
            yield s, loss, float(total)


def _update_phasewise(actor, bank, adapter, rows, cfg, rng, on_progress=None) -> dict:
    """Like `update_adapter`, but every phase has its own ratio, KL limit and statistics."""
    info = {"samples": len(rows), "optimizer_steps": 0, "stopped_early": False}
    size = cfg.minibatch or len(rows)
    params, last, first = bank.parameters(adapter), {}, True
    with bank.training(adapter) as optimizer:
        for epoch in range(cfg.epochs):
            order = rng.permutation(len(rows))
            for lo in range(0, len(rows), size):
                batch = [rows[int(i)] for i in order[lo : lo + size]]
                count = defaultdict(int)
                for step, _ in batch:
                    for s in trained_samples(step, cfg.train_phases):
                        count[s.phase] += 1
                stats = defaultdict(lambda: defaultdict(list))
                grads: dict[str, list] = {}
                for phase in count:  # one phase at a time, so its gradient is separable
                    optimizer.zero_grad(set_to_none=True)
                    only = SimpleNamespace(
                        train_phases=[phase], clip_eps=cfg.clip_eps,
                        language_objective=cfg.language_objective,
                    )  # fmt: skip
                    for n, row in enumerate(batch):
                        for s, loss, total in phasewise_update(
                            actor, adapter, [row], only, 1 / count[phase]
                        ):
                            if not math.isfinite(total) or abs(total) > 20:
                                raise PPOError(f"{adapter}: unbounded log ratio {total}")
                            loss.backward()
                            x = stats[phase]
                            x["loss"].append(float(loss.detach()))
                            x["log_ratio"].append(total)
                            x["tokens"].append(len(s.output_ids))
                        if on_progress and n % 8 == 7:
                            share = (list(count).index(phase) + (n + 1) / len(batch)) / len(count)
                            on_progress({"epoch": epoch, "rows_done": lo + share * len(batch)})
                    grads[phase] = [
                        torch.zeros_like(p) if p.grad is None else p.grad.detach().clone()
                        for p in params
                    ]
                last = {}
                for phase, x in stats.items():
                    r = x["log_ratio"]
                    last[f"kl_{phase}"] = sum(math.exp(v) - 1 - v for v in r) / len(r)
                    last[f"clip_{phase}"] = sum(
                        abs(math.exp(v) - 1) > cfg.clip_eps for v in r
                    ) / len(r)
                    last[f"grad_norm_{phase}"] = float(
                        torch.sqrt(sum(g.double().pow(2).sum() for g in grads[phase]))
                    )
                    last[f"samples_{phase}"] = len(r)
                    last[f"tokens_{phase}"] = sum(x["tokens"]) / len(r)
                    last[f"max_abs_log_ratio_{phase}"] = max(abs(v) for v in r)
                drift = max(last[f"max_abs_log_ratio_{p}"] for p in stats)
                every = [v for x in stats.values() for v in x["log_ratio"]]
                last["loss"] = sum(sum(x["loss"]) for x in stats.values())
                last["approx_kl"] = sum(last[f"kl_{p}"] for p in stats)
                last["clip_fraction"] = sum(
                    abs(math.exp(v) - 1) > cfg.clip_eps for v in every
                ) / len(every)
                if first:
                    info["initial_max_abs_log_ratio"] = drift
                    info["initial_clip_fraction"] = last["clip_fraction"]
                    if drift > cfg.logratio_tolerance:
                        raise PPOError(
                            f"{adapter}: log-prob mismatch {drift:.2e} before the first update "
                            f"(tolerance {cfg.logratio_tolerance:.0e})"
                        )
                    first = False
                # A phase that moved too far stops; the others keep learning.
                keep = [p for p in stats if last[f"kl_{p}"] <= cfg.target_kl]
                info["stopped_phases"] = sorted(set(stats) - set(keep))
                if not keep:
                    info["stopped_early"] = True
                    if on_progress:
                        on_progress({"epoch": epoch, "stopped_early": True, **last})
                    break
                for i, p in enumerate(params):
                    p.grad = sum(grads[phase][i] for phase in keep)
                norm = float(torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm))
                if not math.isfinite(norm):
                    raise PPOError(f"{adapter}: non-finite gradient")
                last["grad_norm"] = info["grad_norm"] = norm
                optimizer.step()
                info["optimizer_steps"] += 1
                if on_progress:
                    on_progress({"epoch": epoch, "optimizer_step": info["optimizer_steps"], **last})
            if info["stopped_early"]:
                break
    return {**info, **last}


def update_adapter(
    actor, bank: AdapterBank, adapter: str, rows, cfg, rng, on_progress=None
) -> dict:
    """All PPO epochs for one adapter; touches only that adapter and its optimizer."""
    if cfg.ratio_mode == "phasewise":
        return _update_phasewise(actor, bank, adapter, rows, cfg, rng, on_progress)
    info = {"samples": len(rows), "optimizer_steps": 0, "stopped_early": False}
    size = cfg.minibatch or len(rows)
    params = bank.parameters(adapter)
    last: dict[str, float] = {}
    first = True
    with bank.training(adapter) as optimizer:
        for epoch in range(cfg.epochs):
            order = rng.permutation(len(rows))
            for lo in range(0, len(rows), size):
                batch = [rows[int(i)] for i in order[lo : lo + size]]
                optimizer.zero_grad(set_to_none=True)
                kls, clipped, losses, drift = [], [], [], 0.0
                phase_kl = defaultdict(list)
                for mb in range(0, len(batch), cfg.microbatch):
                    terms = []
                    part = batch[mb : mb + cfg.microbatch]
                    log_ratios = _agent_log_ratios(actor, [a for a, _ in part], adapter)
                    for ratios, (_, advantage) in zip(log_ratios, part):
                        joint = torch.stack(list(ratios.values())).sum()
                        objective = clipped_objective(joint, advantage, cfg.clip_eps)
                        terms.append(-objective)
                        value = float(joint.detach())
                        if not math.isfinite(value) or abs(value) > 20:
                            raise PPOError(f"{adapter}: unbounded log ratio {value}")
                        drift = max(drift, abs(value))
                        kls.append(math.exp(value) - 1 - value)
                        clipped.append(abs(math.exp(value) - 1) > cfg.clip_eps)
                        for phase, x in ratios.items():
                            v = float(x.detach())
                            phase_kl[phase].append(math.exp(v) - 1 - v)
                    loss = torch.stack(terms).sum() / len(batch)
                    if not torch.isfinite(loss):
                        raise PPOError(f"{adapter}: non-finite loss")
                    losses.append(float(loss.detach()))
                    loss.backward()
                    if on_progress:
                        on_progress({"epoch": epoch, "rows_done": lo + mb + len(part)})
                kl = sum(kls) / len(kls)
                if first:
                    # Nothing has been updated yet, so old and new must agree.
                    info["initial_max_abs_log_ratio"] = drift
                    info["initial_clip_fraction"] = sum(clipped) / len(clipped)
                    if drift > cfg.logratio_tolerance:
                        raise PPOError(
                            f"{adapter}: log-prob mismatch {drift:.2e} before the first update "
                            f"(tolerance {cfg.logratio_tolerance:.0e})"
                        )
                    first = False
                last = {
                    "loss": sum(losses),
                    "approx_kl": kl,
                    "clip_fraction": sum(clipped) / len(clipped),
                    **{f"kl_{p}": sum(v) / len(v) for p, v in phase_kl.items()},
                }
                if kl > cfg.target_kl:
                    info["stopped_early"] = True
                    if on_progress:
                        on_progress({"epoch": epoch, "stopped_early": True, **last})
                    break
                norm = float(torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm))
                if not math.isfinite(norm):
                    raise PPOError(f"{adapter}: non-finite gradient")
                last["grad_norm"] = info["grad_norm"] = norm
                optimizer.step()
                info["optimizer_steps"] += 1
                if on_progress:
                    on_progress({"epoch": epoch, "optimizer_step": info["optimizer_steps"], **last})
            if info["stopped_early"]:
                break
    return {**info, **last}


def ppo_update(
    actor, bank: AdapterBank, steps: list[TeamStep], cfg, seed: int, on_progress=None
) -> dict:
    """Update every adapter that has data, then advance the policy version."""
    version = actor.policy_version
    phases = cfg.train_phases if cfg.ratio_mode == "phasewise" else PHASES
    groups = group_by_adapter(steps, version, phases)
    metrics = {
        slot: update_adapter(
            actor,
            bank,
            slot,
            groups[slot],
            cfg,
            derive_rng(seed, "ppo", version, slot),
            on_progress and partial(on_progress, slot, len(groups[slot])),
        )
        for slot in SLOTS
        if groups.get(slot)  # never step (or decay) an adapter without samples
    }
    actor.policy_version = version + 1
    return metrics


def phase_statistics(steps: list[TeamStep]) -> dict:
    """Behaviour-policy entropy and message length over non-forced samples."""
    entropy, tokens = defaultdict(list), []
    for step in steps:
        for a in step.decision.agent_steps:
            for s in a.samples:
                if not s.forced:
                    entropy[s.phase].append(s.entropy)
            if a.comm_sample is not None:
                tokens.append(len(a.comm_sample.output_ids))
    out = {f"entropy_{p}": sum(entropy[p]) / len(entropy[p]) for p in PHASES if entropy[p]}
    if tokens:
        out["message_tokens_mean"] = sum(tokens) / len(tokens)
    return out
