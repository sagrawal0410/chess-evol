import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import pytest
import torch

from chess_consciousness.agents.backends import make_actor
from chess_consciousness.config import Config

torch.set_num_threads(2)  # test files are meant to run side by side


def tiny_config(**env) -> Config:
    cfg = Config(name="t")
    m = cfg.model
    m.backend, m.dtype, m.logp_mode = "tiny", "float32", "batched"
    m.max_context_tokens, m.max_batch, m.gradient_checkpointing = 2048, 16, False
    cfg.communication.max_new_tokens = 4
    cfg.critic.kind = "material"
    cfg.environment.max_game_plies = 8
    for k, v in env.items():
        setattr(cfg.environment, k, v)
    cfg.rollout.parallel_games = 2
    cfg.rollout.learner_decisions_per_update = 4
    cfg.ppo.microbatch = 8
    cfg.ppo.lr = 1e-3
    return cfg.validate()


@pytest.fixture
def cfg():
    return tiny_config()


@pytest.fixture(scope="session")
def _tiny():
    return make_actor(tiny_config(), opponent_banks=1)


@pytest.fixture
def tiny(_tiny):
    """(actor, bank) restored to its initial weights and version after each test."""
    actor, bank, _ = _tiny
    state, opp = bank.snapshot(), bank.snapshot("opp0__")
    version, exact = actor.policy_version, actor.exact
    yield actor, bank
    bank.load(state)
    bank.load(opp, "opp0__")
    bank.optimizers = {}
    bank.activate("P_a")
    actor.policy_version, actor.exact = version, exact


