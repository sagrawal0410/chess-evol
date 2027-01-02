"""End-to-end updates, checkpoint/resume and snapshot self-play."""
import json

import pytest
import torch

from chess_consciousness.env.piece_registry import SLOTS
from chess_consciousness.marl.trainer import Trainer
from tests.conftest import tiny_config


def trainer(tmp_path, name, iterations, resume=None, **changes):
    cfg = tiny_config()
    cfg.output_dir, cfg.name, cfg.num_iterations = str(tmp_path), name, iterations
    cfg.rollout.segment_mode = "complete"
    cfg.environment.max_game_plies = 4
    cfg.rollout.parallel_games = cfg.rollout.learner_decisions_per_update = 1  # one short game
    for key, value in changes.items():
        section, field = key.split("__")
        setattr(getattr(cfg, section), field, value)
    return Trainer(cfg.validate(), resume=resume)


def test_resume_is_bit_identical_to_uninterrupted_training(tmp_path):
    full = trainer(tmp_path, "full", 3)
    full.train()
    part = trainer(tmp_path, "part", 2)
    part.train()
    rest = trainer(tmp_path, "part", 3, resume=str(tmp_path / "part"))
    assert rest.iteration == 2 and rest.actor.policy_version == 2
    rest.train()
    a, b = full.bank.snapshot(), rest.bank.snapshot()
    initial = trainer(tmp_path, "init", 1).bank.snapshot()
    for s in SLOTS:
        assert all(torch.equal(a[s][k], b[s][k]) for k in a[s])
        assert any(not torch.equal(a[s][k], initial[s][k]) for k in a[s])
    replay = (tmp_path / "part" / "replays" / "iter_00001.jsonl").read_text().splitlines()
    step = next(r for r in map(json.loads, replay) if r["type"] == "step")
    public = json.dumps({k: v for k, v in step.items() if k != "trainer_only"})
    assert step["trainer_only"]["fen_before"] not in public and "value_before" not in public
    state = json.loads((tmp_path / "part/checkpoints/iter_00003/state.json").read_text())
    assert state["packages"]["torch"] and state["roster"] == list(SLOTS)
    assert not list((tmp_path / "part" / "checkpoints").glob(".tmp*"))


def test_trainer_guards(tmp_path):
    trainer(tmp_path, "x", 1).train()
    with pytest.raises(FileExistsError):
        trainer(tmp_path, "x", 1)
    with pytest.raises(ValueError, match="environment"):
        trainer(
            tmp_path, "x", 2, resume=str(tmp_path / "x"), environment__observation="heterogeneous"
        )


def test_self_play_snapshots_stay_frozen(tmp_path):
    t = trainer(
        tmp_path, "sp", 3,
        self_play__enabled=True, self_play__snapshot_interval=1,
        self_play__pool_size=2, self_play__snapshot_weight=1.0,
    )  # fmt: skip
    t.train_iteration()
    frozen = t.bank.snapshot("opp0__")
    learner = t.bank.snapshot()
    assert all(torch.equal(frozen[s][k], learner[s][k]) for s in SLOTS for k in frozen[s])
    t.train_iteration()
    after = t.bank.snapshot("opp0__")
    assert all(torch.equal(frozen[s][k], after[s][k]) for s in SLOTS for k in frozen[s])
    m = t.train_iteration()
    assert m["snapshot_added"] == "snapshot_v3"
    assert [o.version for o in t.pool.snapshots] == ["snapshot_v2", "snapshot_v3"]
    replay = (tmp_path / "sp" / "replays" / "iter_00003.jsonl").read_text().splitlines()
    versions = {json.loads(r)["opponent_version"] for r in replay if '"type": "step"' in r}
    assert versions <= {"snapshot_v1", "snapshot_v2"} and versions
    again = trainer(
        tmp_path, "sp", 4, resume=str(tmp_path / "sp"),
        self_play__enabled=True, self_play__snapshot_interval=1,
        self_play__pool_size=2, self_play__snapshot_weight=1.0,
    )  # fmt: skip
    assert [o.version for o in again.pool.snapshots] == ["snapshot_v2", "snapshot_v3"]


def test_snapshot_in_use_is_not_replaced(tmp_path):
    t = trainer(
        tmp_path, "busy", 1, self_play__enabled=True, self_play__pool_size=1,
        self_play__snapshot_weight=1.0,
    )  # fmt: skip
    assert t.add_snapshot() == "snapshot_v0"
    t.collector.active.append(t.collector._new_game())
    assert t.add_snapshot() is None
    t.collector.active.clear()
    assert t.add_snapshot() == "snapshot_v0"
