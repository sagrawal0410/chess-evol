"""The live feed and the dashboard's readings of it."""
import json
import subprocess

import chess
import pytest

from chess_consciousness.agents.base import RandomPolicy
from chess_consciousness.critic.stockfish import MaterialCritic
from chess_consciousness.marl.collector import Collector
from chess_consciousness.marl.live import LiveFeed
from chess_consciousness.marl.opponents import OpponentPool
from chess_consciousness.marl.records import step_to_dict
from dashboard.data import Analyst, Store, mentions
from dashboard.video import encoder, infer_reply, render


@pytest.fixture
def run(cfg, tmp_path):
    cfg.environment.max_game_plies = 60
    feed = LiveFeed(tmp_path / "r", kind="training", iterations=1)
    c = Collector(cfg, RandomPolicy(), MaterialCritic(), OpponentPool("random_legal"))
    counts = []

    def on_step(step, count):
        counts.append(count)
        feed.append("decisions.jsonl", {"iteration": 1, **step_to_dict(step)})

    c.on_step = on_step
    c.collect()
    feed.status("finished")
    assert counts == [1, 2, 3, 4]
    return Store(tmp_path).get("r")


def test_mentions_by_name_and_square():
    at = {"N_g": "f3", "P_e": "e4", "K_e": "e1"}
    assert mentions("N_g, hold e4!", "K_e", at) == ["P_e", "N_g"]
    assert mentions("I stay on f3", "N_g", at) == []  # itself
    assert mentions("Watch d5 and R_a", "K_e", at) == []  # empty square, dead piece


def test_rows_are_read_incrementally_and_match_the_records(run):
    run.refresh()
    assert len(run.rows) == 4
    with (run.folder / "decisions.jsonl").open("a") as f:
        f.write('{"half": ')  # a line still being written
    run.refresh()
    assert len(run.rows) == 4
    d = run.decision(2)
    assert d["light"]["move"] == d["chosen"]["canonical"]
    assert len(d["light"]["votes"]) == len(d["agents"]) == d["light"]["voters"]


def test_analysis_scores_the_played_move_among_all_legal_moves(run):
    run.refresh()
    for i in range(4):
        d = run.decision(i)
        a = Analyst.analyse(None, MaterialCritic(), d)
        assert a["legal"] == chess.Board(d["trainer_only"]["fen_before"]).legal_moves.count()
        assert a["best"] >= a["team_best"] >= a["chosen"] and len(a["team"]) == len(d["candidates"])
        run.analysis[i] = a
    q = run.metrics()["quality"][0]
    assert q["n"] == 4 and q["loss"] >= 0 and 0 <= q["best_pick"] <= 1


def test_video_is_playable_and_replies_are_inferred(run, tmp_path):
    game = run.games()[0]["game"]
    rows = run.game(game)
    bare = json.loads(json.dumps(rows[0]))
    want = bare.pop("opponent_move")
    after = bare["trainer_only"].pop("fen_after")
    follower = {"trainer_only": {"fen_before": after}}
    assert infer_reply(bare, follower) == (want, after)  # evaluation files lack both
    out = tmp_path / "v.mp4"
    render(rows[:1], out, "Draw: stalemate")
    info = subprocess.run([encoder(), "-i", str(out)], capture_output=True, text=True).stderr
    assert "h264" in info and "1280x720" in info


def test_feed_failure_never_raises(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("")
    feed = LiveFeed(blocker / "sub")
    feed.status("playing games")
    feed.append("decisions.jsonl", {})
