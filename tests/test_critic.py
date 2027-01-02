"""WDL perspective, terminal handling, caching, GAE and normalization."""
import chess
import chess.engine
import numpy as np
import pytest

from chess_consciousness.critic.gae import compute_gae, normalize_advantages
from chess_consciousness.critic.stockfish import (
    CriticError, MaterialCritic, StockfishCritic, history_key, wdl_to_value,
    white_near_mate_from_info, white_value_from_info,
)  # fmt: skip

W, B = chess.WHITE, chess.BLACK
UP_QUEEN = "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


def info(w, d, l, turn):
    return {"wdl": chess.engine.PovWdl(chess.engine.Wdl(w, d, l), turn)}


def test_wdl_normalization_and_pov():
    assert wdl_to_value(chess.engine.Wdl(700, 200, 100)) == pytest.approx(0.6)
    assert white_value_from_info(info(700, 200, 100, W)) == pytest.approx(0.6)
    assert white_value_from_info(info(700, 200, 100, B)) == pytest.approx(-0.6)
    assert wdl_to_value(chess.engine.Wdl(1000, 0, 0)) == 1.0


def test_mate_fallback_and_missing_wdl():
    mate = lambda n, c: {"score": chess.engine.PovScore(chess.engine.Mate(n), c)}  # noqa: E731
    assert white_value_from_info(mate(3, W)) == 1.0
    assert white_value_from_info(mate(3, B)) == -1.0
    assert white_value_from_info(mate(-3, W)) == -1.0
    with pytest.raises(CriticError):
        white_value_from_info({"score": chess.engine.PovScore(chess.engine.Cp(50), W)})


@pytest.fixture(scope="module")
def sf():
    with StockfishCritic(nodes=1000) as c:
        yield c


def test_stockfish_perspective_and_range(sf):
    board = chess.Board(UP_QUEEN)
    v = sf.value(board, W)
    assert 0.8 < v <= 1.0 and sf.value(board, B) == -v
    # Same fixed perspective after the side to move changes.
    board.push_uci("e2e4")
    assert sf.value(board, W) > 0.8


def test_stockfish_terminal_positions_are_zero(sf):
    mate = chess.Board()
    for m in ("f2f3", "e7e5", "g2g4", "d8h4"):
        mate.push_uci(m)
    stale = chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")
    bare = chess.Board("7k/8/6K1/8/8/8/8/8 w - - 0 1")
    for b in (mate, stale, bare):
        assert sf.value(b, W) == sf.value(b, B) == 0.0


def test_stockfish_value_independent_of_evaluation_order(sf):
    board = chess.Board()
    board.push_uci("e2e4")
    first = sf.value(board, W)
    with StockfishCritic(nodes=1000) as other:
        for uci in ("d2d4", "g1f3", "b1c3"):
            b = chess.Board()
            b.push_uci(uci)
            other.value(b, W)
        assert other.value(board, W) == first


def test_critic_has_no_trainable_parameters(sf):
    assert not hasattr(sf, "parameters")


def test_cache_key_covers_history_and_counters():
    plain = chess.Board()
    repeated = chess.Board()
    for m in ("g1f3", "g8f6", "f3g1", "f6g8"):
        repeated.push_uci(m)
    assert plain.board_fen() == repeated.board_fen()
    assert history_key(plain) != history_key(repeated)


def test_cache_bounded_and_counts_hits():
    c = MaterialCritic(cache_size=2)
    board = chess.Board()
    c.value(board, W), c.value(board, B)
    assert (c.hits, c.misses) == (1, 1)
    for m in ("e2e4", "e7e5", "g1f3"):
        board.push_uci(m)
        c.value(board, W)
    assert len(c._cache) == 2


# ---- GAE -------------------------------------------------------------------------

V = [0.10, 0.25, 0.15]
NEXT = [0.25, 0.15, 0.0]
END = [False, False, True]


def gae(v=V, n=NEXT, r=(0, 0, 1), term=END, seg=END, g=1.0, lam=1.0):
    return compute_gae(v, n, r, term, seg, g, lam)


def test_gae_hand_example():
    adv, delta = gae()
    np.testing.assert_allclose(delta, [0.15, -0.10, 0.85])
    np.testing.assert_allclose(adv, [0.90, 0.75, 0.85])
    np.testing.assert_allclose(gae(lam=0.0)[0], delta)
    np.testing.assert_allclose(gae(lam=0.5)[0], [0.15 + 0.5 * 0.325, -0.10 + 0.5 * 0.85, 0.85])


def test_gae_other_perspective_is_negated():
    neg = gae([-x for x in V], [-x for x in NEXT], (0, 0, -1))[0]
    np.testing.assert_allclose(neg, -gae()[0])


def test_gae_lambda_one_telescopes_to_discounted_return():
    g = 0.9
    adv, _ = gae(g=g)
    np.testing.assert_allclose(adv, [g**2 - 0.10, g - 0.25, 1 - 0.15])


def test_truncation_bootstraps_and_termination_ignores_stale_value():
    stale = [0.25, 0.15, 0.7]
    cut = gae(n=stale, r=(0, 0, 0), term=[False] * 3)[1]
    assert cut[-1] == pytest.approx(0.7 - 0.15)
    ended = gae(n=stale)[1]
    assert ended[-1] == pytest.approx(1 - 0.15)


def test_gae_does_not_cross_segments():
    a, _ = gae(g=0.99, lam=0.95)
    b, _ = gae([0.3], [0.4], [0], [False], [True], 0.99, 0.95)
    both, _ = gae(V + [0.3], NEXT + [0.4], [0, 0, 1, 0], END + [False], END + [True], 0.99, 0.95)
    np.testing.assert_allclose(both, np.concatenate([a, b]))
    with pytest.raises(ValueError):
        gae(seg=[False] * 3, term=[False] * 3)


def test_normalization():
    x, mean, std, applied = normalize_advantages([1.0, 2.0, 3.0, 6.0])
    assert applied and mean == 3.0 and x.mean() == pytest.approx(0) and x.std() == pytest.approx(1)
    assert not normalize_advantages([1.0, 2.0])[3]  # too small
    same = normalize_advantages([0.5] * 8)
    assert not same[3] and (same[0] == 0.5).all()  # degenerate


def test_near_mate_value_pays_for_finishing():
    def near(score, w=1000):
        return white_near_mate_from_info({"score": chess.engine.PovScore(score, W), **info(w, 1000 - w, 0, W)})

    steps = [near(chess.engine.Mate(n)) for n in (1, 2, 3, 10, 40)]
    assert steps[0] == 1.0 and steps == sorted(steps, reverse=True) and steps[-1] >= 0.5
    assert near(chess.engine.Cp(900)) == 0.5 and near(chess.engine.Cp(100), 400) == pytest.approx(0.2)
    assert near(chess.engine.Mate(-1)) == -1.0
    with StockfishCritic(nodes=1000, value="near_mate") as c:
        board = chess.Board("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1")  # Ra8 mates
        assert c.value(board, W) == 1.0 and c.value(board, B) == -1.0
        board.push_uci("h2h3")
        board.push_uci("h7h6")  # the chance is gone; the game is still won
        assert 0.0 < c.value(board, W) < 0.8
