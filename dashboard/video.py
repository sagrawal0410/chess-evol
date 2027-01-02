"""Turns a recorded game into an MP4.

The learner always plays up the board, in the same canonical coordinates its pieces use.
Each turn shows: messages, proposals, votes, the chosen move, the opponent's reply.
"""
from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path

import chess
from PIL import Image, ImageDraw, ImageFont

from chess_consciousness.env.observations import canonical_square

W, H, CELL, TOP, LEFT = 1280, 720, 76, 74, 40
FPS = 24
BG, CARD, INK, DIM, LINE = "#0b0b0b", "#191919", "#efefef", "#9c9c9c", "#303030"
LIGHT, DARK, BLUE, ORANGE = "#8a93a0", "#5b6472", "#338ced", "#e76624"
PANEL = LEFT + 8 * CELL + 36
GLYPH = {"p": "♟", "n": "♞", "b": "♝", "r": "♜", "q": "♛", "k": "♚"}
FONTS = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans{}.ttf",
    "/opt/homebrew/share/fonts/DejaVuSans{}.ttf",
)


@lru_cache(None)
def font(size: int, bold: bool = False):
    name = "-Bold" if bold else ""
    for path in FONTS:
        if os.path.exists(path.format(name)):
            return ImageFont.truetype(path.format(name), size)
    local = Path(__file__).with_name("fonts") / f"DejaVuSans{name}.ttf"
    return ImageFont.truetype(str(local), size)


def centre(square: int) -> tuple[float, float]:
    """Pixel centre of a canonical square."""
    f, r = chess.square_file(square), chess.square_rank(square)
    return LEFT + (f + 0.5) * CELL, TOP + (7.5 - r) * CELL


def fit(draw, text: str, f, width: float) -> str:
    text = " ".join(text.split())
    if draw.textlength(text, f) <= width:
        return text
    while text and draw.textlength(text + "…", f) > width:
        text = text[:-1]
    return text + "…"


class Scene:
    """One turn's fixed content; `frame` draws any moment of it."""

    def __init__(self, row: dict, meta: str):
        self.row, self.meta = row, meta
        self.color = row["side"] == "white"
        self.squares = {a["agent_id"]: a["square"] for a in row["agents"]}

    def pieces(self, fen: str) -> dict[int, chess.Piece]:
        board = chess.Board(fen)
        return {canonical_square(s, self.color): p for s, p in board.piece_map().items()}

    def frame(self, pieces, panel, moving=None, arrows=(), marks=(), value=None) -> Image.Image:
        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img, "RGBA")
        d.text((LEFT, 20), f"Turn {self.row['turn_index']}", INK, font(26, True))
        d.text((LEFT + 150, 28), self.meta, DIM, font(16))
        for s in chess.SQUARES:
            x, y = centre(s)
            box = (x - CELL / 2, y - CELL / 2, x + CELL / 2, y + CELL / 2)
            d.rectangle(box, fill=LIGHT if (s // 8 + s % 8) % 2 else DARK)
            if s in marks:
                d.rectangle(box, fill=(51, 140, 237, 90))
        for i in range(8):
            d.text((LEFT - 22, TOP + (i + 0.5) * CELL - 9), str(8 - i), DIM, font(15))
            d.text((LEFT + (i + 0.5) * CELL - 5, TOP + 8 * CELL + 6), "abcdefgh"[i], DIM, font(15))
        for a, b, width, strong in arrows:
            self.arrow(d, a, b, width, strong)
        names = {chess.parse_square(q): n for n, q in self.squares.items()}
        for s, p in pieces.items():
            if moving and s == moving[0]:
                continue
            self.piece(d, centre(s), p, names.get(s))
        if moving:
            a, b, t, p = moving
            t = t * t * (3 - 2 * t)
            (x0, y0), (x1, y1) = centre(a), centre(b)
            self.piece(d, (x0 + (x1 - x0) * t, y0 + (y1 - y0) * t), p, names.get(a))
        self.bar(d, value)
        panel(d)
        return img

    def piece(self, d, xy, p: chess.Piece, name):
        x, y = xy
        own = p.color == self.color
        fill, edge = ("#ffffff", "#1757ac") if own else ("#191919", "#d9d9d9")
        d.text((x, y - 4), GLYPH[p.symbol().lower()], fill, font(54), anchor="mm",
               stroke_width=2, stroke_fill=edge)  # fmt: skip
        if own and name:
            d.text((x - CELL / 2 + 4, y + CELL / 2 - 15), name, "#ffffff", font(11, True),
                   stroke_width=2, stroke_fill="#191919")  # fmt: skip

    def arrow(self, d, a, b, width, strong):
        (x0, y0), (x1, y1) = centre(a), centre(b)
        n = max(1.0, ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5)
        ux, uy = (x1 - x0) / n, (y1 - y0) / n
        head = 10 + width
        colour = (231, 102, 36, 240) if strong else (51, 140, 237, 200)
        ex, ey = x1 - ux * head, y1 - uy * head
        d.line((x0, y0, ex, ey), fill=colour, width=int(width))
        d.polygon([(x1, y1), (ex - uy * head * 0.6, ey + ux * head * 0.6),
                   (ex + uy * head * 0.6, ey - ux * head * 0.6)], fill=colour)  # fmt: skip

    def bar(self, d, value):
        """Stockfish's view, for the audience: full = the learner is winning."""
        x, y0, y1 = LEFT + 8 * CELL + 10, TOP, TOP + 8 * CELL
        d.rectangle((x, y0, x + 10, y1), fill=LINE)
        if value is not None:
            d.rectangle((x, y1 - (y1 - y0) * (value + 1) / 2, x + 10, y1), fill=BLUE)
            d.line((x, (y0 + y1) / 2, x + 10, (y0 + y1) / 2), fill=INK, width=1)

    # ---- panels ----------------------------------------------------------------

    def heading(self, d, title, note):
        d.text((PANEL, TOP - 6), title, INK, font(22, True))
        d.text((PANEL, TOP + 26), note, DIM, font(14))

    def messages(self, shown: int):
        def panel(d):
            self.heading(d, "1  Messages", "Written at the same time, then read by every living piece")
            for k, (sender, text) in enumerate(self.row["messages"][:shown]):
                y = TOP + 56 + k * 35
                d.rounded_rectangle((PANEL, y, W - 24, y + 31), 6, fill=CARD)
                d.text((PANEL + 10, y + 7), sender, INK, font(14, True))
                body = fit(d, text, font(13), W - 24 - PANEL - 72)
                d.text((PANEL + 58, y + 8), body or "(empty)", DIM, font(13))
            if not self.row["messages"]:
                d.text((PANEL, TOP + 60), "No messages in this run", DIM, font(15))
        return panel  # fmt: skip

    def tally(self, title, note, votes: bool, winner=False):
        rows, counts = self.row["candidates"], self.row["vote_counts"]
        backers: dict[int, list[str]] = {}
        for voter, k in self.row["votes"].items():
            backers.setdefault(k, []).append(voter)
        chosen = [self.row["chosen"]["proposer"], self.row["chosen"]["canonical"]]

        def panel(d):
            self.heading(d, title, note)
            for k, (proposer, uci) in enumerate(rows):
                y = TOP + 56 + k * 35
                won = winner and [proposer, uci] == chosen
                d.rounded_rectangle((PANEL, y, W - 24, y + 31), 6, fill=CARD,
                                    outline=ORANGE if won else None, width=2)  # fmt: skip
                d.text((PANEL + 10, y + 7), proposer, INK, font(14, True))
                d.text((PANEL + 58, y + 7), uci, INK, font(14))
                if votes:
                    n = counts[k]
                    if n:
                        d.rounded_rectangle((PANEL + 118, y + 9, PANEL + 118 + 14 * n, y + 22), 3,
                                            fill=ORANGE if won else BLUE)  # fmt: skip
                    who = f"{n}  " + " ".join(backers.get(k, []))
                    x = PANEL + 126 + 14 * n
                    d.text((x, y + 8), fit(d, who, font(12), W - 34 - x), DIM, font(12))
        return panel  # fmt: skip


def infer_reply(row: dict, nxt: dict | None) -> tuple[str | None, str | None]:
    """The opponent's move and the position after it."""
    t = row["trainer_only"]
    after = t.get("fen_after") or (nxt and nxt["trainer_only"]["fen_before"])
    if row.get("opponent_move"):
        return row["opponent_move"], after
    if after:
        board = chess.Board(t["fen_before"])
        board.push_uci(row["chosen"]["uci"])
        for m in list(board.legal_moves) if not t.get("fen_after") else ():
            board.push(m)
            same = board.fen() == after
            board.pop()
            if same:
                return m.uci(), after
    return None, after


def turn_frames(row: dict, nxt: dict | None):
    """Yields (image, seconds) for one turn."""
    t = row["trainer_only"]
    version = row.get("policy_version")
    meta = f"{row['game_id']}  ·  team plays {row['side']}"
    if version is not None:
        meta += f"  ·  after {version} update{'s' if version != 1 else ''}"
    s = Scene(row, meta)
    canon = lambda uci: [  # noqa: E731
        canonical_square(q, s.color)
        for m in [chess.Move.from_uci(uci)]
        for q in (m.from_square, m.to_square)
    ]
    value = t.get("value_before")
    pieces = s.pieces(t["fen_before"])
    n = len(row["messages"])
    for shown in range(4, n + 4, 4):
        yield s.frame(pieces, s.messages(min(shown, n)), value=value), 0.45
    yield s.frame(pieces, s.messages(n), value=value), 1.6
    ends = [(chess.parse_square(u[:2]), chess.parse_square(u[2:4])) for _, u in row["candidates"]]
    panel = s.tally("2  Proposals", "Each piece that can move offers one of its own moves", False)
    yield s.frame(pieces, panel, arrows=[(a, b, 5, False) for a, b in ends], value=value), 1.5
    counts = row["vote_counts"]
    arrows = [(a, b, 3 + 2 * c, False) for (a, b), c in zip(ends, counts) if c]
    panel = s.tally("3  Votes", "One equal vote each; the most votes wins", True)
    yield s.frame(pieces, panel, arrows=arrows, value=value), 1.7
    a, b = canon(row["chosen"]["uci"])
    note = "Tie broken by a random draw" if row["chosen"]["tie_broken"] else "Clear plurality"
    panel = s.tally(f"4  Played {row['chosen']['canonical']}", note, True, winner=True)
    yield s.frame(pieces, panel, arrows=[(a, b, 9, True)], value=value), 0.9
    for k in range(1, 10):
        moving = (a, b, k / 9, pieces[a])
        yield s.frame(pieces, panel, moving=moving, marks=(a, b), value=value), 1 / FPS
    board = chess.Board(t["fen_before"])
    board.push_uci(row["chosen"]["uci"])
    # Name labels follow the moved piece (and a castling rook).
    now = s.pieces(board.fen())
    for name, q in list(s.squares.items()):
        if q == chess.square_name(a):
            s.squares[name] = chess.square_name(b)
    if pieces[a].piece_type == chess.KING and abs(a - b) == 2:
        rook = (b + 1, b - 1) if b > a else (b - 2, b + 1)
        for name, q in list(s.squares.items()):
            if q == chess.square_name(rook[0]):
                s.squares[name] = chess.square_name(rook[1])
    later = t.get("value_next") if t.get("value_next") is not None else value
    yield s.frame(now, panel, marks=(a, b), value=value), 0.7
    reply, after = infer_reply(row, nxt)
    if reply and after:
        a, b = canon(reply)
        for k in range(1, 8):
            yield s.frame(now, panel, moving=(a, b, k / 7, now[a]), value=value), 1 / FPS
        for name, q in list(s.squares.items()):
            if q == chess.square_name(b):
                del s.squares[name]  # captured
        yield s.frame(s.pieces(after), panel, marks=(a, b), value=later), 0.9


def encoder() -> str:
    from imageio_ffmpeg import get_ffmpeg_exe

    return get_ffmpeg_exe()


def render(rows: list[dict], path: Path, ending: str = "", progress=lambda done: None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part.mp4")
    cmd = [encoder(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264",
           "-preset", "veryfast", "-threads", "4", "-crf", "21", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(tmp)]  # fmt: skip
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        image = None
        for i in range(len(rows)):
            for image, seconds in turn_frames(rows[i], rows[i + 1] if i + 1 < len(rows) else None):
                proc.stdin.write(image.tobytes() * max(1, round(seconds * FPS)))
            progress(i + 1)
        if image is not None and ending:
            d = ImageDraw.Draw(image)
            d.rounded_rectangle((LEFT + 60, 330, LEFT + 548, 420), 12, fill=CARD, outline=INK)
            d.text((LEFT + 304, 375), ending, INK, font(24, True), anchor="mm")
            proc.stdin.write(image.tobytes() * 3 * FPS)
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError("video encoder failed")
    except BaseException:
        proc.kill()
        proc.wait()
        tmp.unlink(missing_ok=True)
        raise
    os.replace(tmp, path)


class VideoMaker(threading.Thread):
    """One background queue. Finished games are rendered without being asked."""

    def __init__(self, store):
        super().__init__(daemon=True)
        self.store, self.queue, self.lock = store, OrderedDict(), threading.Lock()

    def request(self, run: str, game: str) -> None:
        with self.lock:
            self.queue.setdefault((run, game), {"state": "waiting", "done": 0, "of": 0})
            self.queue.move_to_end((run, game), last=False)

    def jobs(self, run: str) -> dict:
        with self.lock:
            return {g: dict(j) for (r, g), j in self.queue.items() if r == run}

    def _automatic(self) -> None:
        for run in self.store.scan():
            for g in run.games():
                known = (run.name, g["game"]) in self.queue
                if g["ended"] and g.get("video_turns") != g["turns"] and not known:
                    with self.lock:
                        self.queue[(run.name, g["game"])] = {"state": "waiting", "done": 0, "of": 0}

    def run(self):
        while True:
            self._automatic()
            job = next(((k, j) for k, j in list(self.queue.items()) if j["state"] == "waiting"), None)
            if job is None:
                time.sleep(5)
                continue
            (name, game), info = job
            try:
                run = self.store.get(name)
                rows = run.game(game)
                info |= {"state": "rendering", "of": len(rows)}
                g = next(x for x in run.games() if x["game"] == game)
                ending = ""
                if "termination" in g:
                    word = {1: "Win", 0: "Draw", -1: "Loss", None: "Stopped"}[g["result"]]
                    ending = f"{word}: {g['termination'].replace('_', ' ')}"
                path = run.folder / "videos" / f"{game}.mp4"
                render(rows, path, ending, lambda n: info.update(done=n))
                path.with_suffix(".json").write_text(json.dumps({"turns": len(rows)}))
                with self.lock:
                    self.queue.pop((name, game), None)
            except Exception as e:  # keep serving other games
                info |= {"state": "failed", "error": f"{type(e).__name__}: {e}"[:300]}
