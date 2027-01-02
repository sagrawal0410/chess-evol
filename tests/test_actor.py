"""Label tokens, exact sampling/recomputation, masks and adapter routing."""
import math

import numpy as np
import pytest
import torch

from chess_consciousness.agents.action_codec import ActionCodec
from chess_consciousness.agents.base import COMM, PROPOSAL, VOTE, PhaseRequest
from chess_consciousness.agents.memory import AgentMemory
from chess_consciousness.env.chess_env import ChessEnv
from chess_consciousness.env.observations import Observer
from chess_consciousness.env.piece_registry import SLOTS
from chess_consciousness.seeding import derive_rng

MOVES = ("g1f3", "g1h3", "g1e2")


def req(phase, slot="N_g", options=(), salt=0, greedy=False):
    view = Observer("global").view(ChessEnv(), True, slot, 1)
    inbox = () if phase == COMM else (("P_a", "hello"),)
    rng = derive_rng(0, slot, phase, salt)
    return PhaseRequest(phase, view, AgentMemory(), slot, rng, inbox, options, greedy=greedy)


def mixed_requests():
    out = []
    for i, slot in enumerate(SLOTS[::3]):
        out += [
            req(COMM, slot, salt=i),
            req(PROPOSAL, slot, MOVES, i),
            req(VOTE, slot, MOVES * 5, i),
        ]
    return out


def rescore(actor, bank, requests, samples):
    out = []
    for q, s in zip(requests, samples):
        bank.activate(q.adapter_id)
        with torch.no_grad():
            out.append(float(actor.recompute_logp([s], adapter_id=q.adapter_id)[0]))
    return out


def randomize(bank, scale=0.05, prefix=""):
    """Give every adapter a distinct nonzero effect."""
    with torch.no_grad():
        for i, s in enumerate(SLOTS):
            g = torch.Generator().manual_seed(100 + i)
            for p in bank.parameters(prefix + s):
                p.copy_(torch.randn(p.shape, generator=g) * scale * 4)


def test_labels_are_unique_single_tokens(tiny):
    actor, _ = tiny
    codec = actor.codec
    assert len(codec.token_ids) == len(set(codec.token_ids)) >= 64
    assert not set(codec.token_ids) & set(actor.tokenizer.all_special_ids)
    assert codec.allowed(27) == tuple(codec.token_ids[:27])
    with pytest.raises(ValueError):
        codec.allowed(65)
    with pytest.raises(ValueError):
        ActionCodec(actor.tokenizer, "x", count=10_000)


@pytest.mark.parametrize("exact", [False, True])
def test_old_and_recomputed_logp_agree(tiny, exact):
    actor, bank = tiny
    randomize(bank)
    actor.exact = exact
    qs = mixed_requests()
    samples = actor.sample(qs)
    new = rescore(actor, bank, qs, samples)
    np.testing.assert_allclose(new, [s.old_logp for s in samples], atol=0 if exact else 1e-4)


def test_batched_recompute_matches_single(tiny):
    actor, bank = tiny
    randomize(bank)
    qs = [req(COMM, salt=1), req(PROPOSAL, options=MOVES), req(COMM, salt=2), req(VOTE, options=MOVES)]
    samples = actor.sample(qs)
    with torch.no_grad():
        bank.activate("N_g")
        together = actor.recompute_logp(samples, adapter_id="N_g").numpy()
    np.testing.assert_allclose(together, rescore(actor, bank, qs, samples), atol=1e-4)


def test_samples_do_not_depend_on_batching(tiny):
    actor, bank = tiny
    randomize(bank)
    together = actor.sample(mixed_requests())
    alone = [actor.sample([q])[0] for q in mixed_requests()]
    assert [s.output_ids for s in together] == [s.output_ids for s in alone]


def test_mixed_adapter_batches_match_single_adapter_batches(tiny):
    actor, bank = tiny
    randomize(bank)
    base = actor.sample(mixed_requests())
    actor.mixed_adapters = True
    try:
        mixed = actor.sample(mixed_requests())
    finally:
        actor.mixed_adapters = False
    assert [s.output_ids for s in base] == [s.output_ids for s in mixed]
    np.testing.assert_allclose(
        [s.old_logp for s in base], [s.old_logp for s in mixed], atol=1e-4
    )


def test_exact_mode_rescores_mixed_text_under_each_own_adapter(tiny):
    actor, bank = tiny
    randomize(bank)
    actor.mixed_adapters = actor.exact = True
    try:
        qs = mixed_requests()
        samples = actor.sample(qs)
        for q, s in zip(qs, samples):
            bank.activate(q.adapter_id)
            again = actor.recompute_logp([s], adapter_id=q.adapter_id)
            assert float(again) == pytest.approx(s.old_logp, abs=1e-5)  # float32 sums
    finally:
        actor.mixed_adapters = False


def test_adapters_actually_differ(tiny):
    actor, bank = tiny
    randomize(bank)
    s = actor.sample([req(VOTE, "P_a", MOVES)])[0]
    logps = []
    for name in ("P_a", "P_b"):
        bank.activate(name)
        with torch.no_grad():
            logps.append(float(actor.recompute_logp([s], adapter_id=name)[0]))
    assert abs(logps[0] - logps[1]) > 1e-4
    with pytest.raises(RuntimeError):
        actor.recompute_logp([s], adapter_id="P_a")  # wrong adapter active


def test_forced_choice_has_zero_logp_and_no_gradient(tiny):
    actor, bank = tiny
    s = actor.sample([req(VOTE, options=("g1f3",))])[0]
    assert s.forced and s.old_logp == 0.0 and s.output_ids == ()
    bank.activate("N_g", training=True)
    out = actor.recompute_logp([s], adapter_id="N_g")
    assert out.tolist() == [0.0] and not out.requires_grad


def test_choice_uses_masked_categorical_not_full_vocab(tiny):
    actor, bank = tiny
    s = actor.sample([req(PROPOSAL, options=MOVES)])[0]
    assert s.valid_token_ids == actor.codec.allowed(3) and s.output_ids[0] in s.valid_token_ids
    assert sum(math.exp(x) for x in s.choice_logps) == pytest.approx(1, abs=1e-6)
    ids = torch.tensor([s.prompt_input_ids])
    with torch.no_grad():
        full = torch.log_softmax(bank.model(input_ids=ids).logits[0, -1].float(), -1)
    assert float(full[s.output_ids[0]]) < s.old_logp - 0.5


def test_choice_temperature_affects_choices_only_and_recomputes(tiny):
    actor, bank = tiny
    qs = lambda: [req(COMM), req(PROPOSAL, options=MOVES), req(VOTE, options=MOVES)]  # noqa: E731
    cold = actor.sample(qs())
    actor.choice_temperature = 4.0
    try:
        warm = actor.sample(qs())
        np.testing.assert_allclose(
            rescore(actor, bank, qs(), warm), [s.old_logp for s in warm], atol=1e-4
        )
    finally:
        actor.choice_temperature = 1.0
    assert warm[0] == cold[0]
    for a, b in zip(cold[1:], warm[1:]):
        want = np.array(a.choice_logps) / 4
        want -= np.log(np.exp(want).sum())
        np.testing.assert_allclose(b.choice_logps, want, atol=1e-5)
        assert b.entropy > a.entropy


def test_message_tokens_eos_and_forced_stop(tiny):
    actor, bank = tiny
    eos, cap = actor.eos_id, actor.max_new_tokens
    allowed = actor.comm_mask.clone()
    seen = set()
    try:
        # Restrict the vocabulary so both endings occur often.
        actor.comm_mask = torch.zeros_like(allowed)
        actor.comm_mask[[eos, actor.codec.token_ids[0], actor.codec.token_ids[1]]] = True
        qs = [req(COMM, salt=i) for i in range(24)]
        samples = actor.sample(qs)
        new = rescore(actor, bank, qs, samples)
        for s, n in zip(samples, new):
            assert 1 <= len(s.output_ids) <= cap and eos not in s.output_ids[:-1]
            ended = s.output_ids[-1] == eos
            assert ended or len(s.output_ids) == cap  # forced stop adds no EOS
            seen.add(ended)
            assert len(s.token_logps) == len(s.output_ids) == sum(s.sampled_token_mask)
            assert n == pytest.approx(s.old_logp, abs=1e-4)
        assert seen == {True, False}
    finally:
        actor.comm_mask = allowed


def test_communication_mask_blocks_control_tokens(tiny):
    actor, bank = tiny
    mask, tok = actor.comm_mask, actor.tokenizer
    assert mask[actor.eos_id] and not mask[tok.convert_tokens_to_ids("<|im_start|>")]
    assert len(mask) > len(tok) and not mask[len(tok) :].any()


def test_greedy_is_argmax(tiny):
    actor, _ = tiny
    s = actor.sample([req(VOTE, options=MOVES * 3, greedy=True)])[0]
    assert s.choice_index == int(np.argmax(s.choice_logps))


def test_stats_count_tokens(tiny):
    actor, _ = tiny
    before = actor.stats.sampled_tokens[COMM]
    s = actor.sample([req(COMM)])[0]
    assert actor.stats.sampled_tokens[COMM] - before == len(s.output_ids)
