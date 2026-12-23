"""Keeps the profile README alive. Standard library only.

1. Reads open issues titled "net: flip <column>,<row>", flips that square,
   retrains a small neural network from its last weights and redraws the board.
2. Redraws the past year of contributions as a seismograph.
"""
import json
import math
import os
import random
import re
import subprocess
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO = os.environ.get("GITHUB_REPOSITORY", "Tirtharaj-D-Roy/Tirtharaj-D-Roy")
OWNER = REPO.split("/")[0]
COLS, ROWS, H = 14, 7, 6
KEEP = 70
ORANGE, VIOLET, INK, SOFT, BG = "#FF8A3D", "#8B6CFF", "#ecebe7", "#a9a8a1", "#151514"
TITLE = re.compile(r"^net: flip (\d{1,2}),(\d)$")
STATE = ROOT / "net" / "state.json"


# ------------------------------------------------------------ network 2-6-6-1
def new_weights(seed=7):
    r = random.Random(seed)
    layer = lambda a, b: [[r.gauss(0, 1.2 / math.sqrt(a)) for _ in range(a + 1)] for _ in range(b)]
    return [layer(2, H), layer(H, H), layer(H, 1)]


def spot(x, y):
    return [(x - (COLS - 1) / 2) / 3.5, ((ROWS - 1) / 2 - y) / 2]


def forward(w, v):
    acts = [v]
    for i, layer in enumerate(w):
        v = [sum(a * b for a, b in zip(n, v)) + n[-1] for n in layer]
        if i < 2:
            v = [math.tanh(z) for z in v]
        acts.append(v)
    return acts


def predict(w, x, y):
    z = max(-30, min(30, forward(w, spot(x, y))[-1][0]))
    return 1 / (1 + math.exp(-z))


def train(w, points, steps, lr=0.03, decay=2e-4):
    data = [(spot(p["x"], p["y"]), p["c"]) for p in points]
    m = [[[0.0] * len(n) for n in l] for l in w]
    s = [[[0.0] * len(n) for n in l] for l in w]
    for t in range(1, steps + 1):
        g = [[[0.0] * len(n) for n in l] for l in w]
        for v, c in data:
            acts = forward(w, v)
            z = max(-30, min(30, acts[-1][0]))
            delta = [1 / (1 + math.exp(-z)) - c]
            for i in (2, 1, 0):
                for k, d in enumerate(delta):
                    row = g[i][k]
                    for j, a in enumerate(acts[i]):
                        row[j] += d * a
                    row[-1] += d
                if i:
                    delta = [(1 - acts[i][j] ** 2) * sum(d * w[i][k][j] for k, d in enumerate(delta))
                             for j in range(len(acts[i]))]
        for i, l in enumerate(w):
            for k, n in enumerate(l):
                for j in range(len(n)):
                    q = g[i][k][j] / len(data) + decay * n[j]
                    m[i][k][j] = 0.9 * m[i][k][j] + 0.1 * q
                    s[i][k][j] = 0.999 * s[i][k][j] + 0.001 * q * q
                    n[j] -= lr * (m[i][k][j] / (1 - 0.9 ** t)) / (math.sqrt(s[i][k][j] / (1 - 0.999 ** t)) + 1e-8)
    return w


def flip(state, x, y, who):
    old = next((p for p in state["points"] if (p["x"], p["y"]) == (x, y)), None)
    c = 1 - (old["c"] if old else int(predict(state["w"], x, y) >= 0.5))
    state["points"] = [p for p in state["points"] if p is not old] + [{"x": x, "y": y, "c": c}]
    state["points"] = state["points"][-KEEP:]
    state["lessons"] += 1
    state["recent"] = ([who] + [u for u in state["recent"] if u != who])[:8]
    return c


# ------------------------------------------------------------ drawing
def mix(p):
    """Belief 0..1 to a colour: violet, through dark, to orange."""
    end = ORANGE if p >= 0.5 else VIOLET
    k = 0.16 + 0.84 * min(1, abs(p - 0.5) * 2)
    a, b = (int(BG[i:i + 2], 16) for i in (1, 3, 5)), (int(end[i:i + 2], 16) for i in (1, 3, 5))
    return "#" + "".join(f"{round(q + (r - q) * k):02x}" for q, r in zip(a, b))


def level(p):
    return min(9, int(p * 10))


def tiles():
    out = ROOT / "net" / "tiles"
    out.mkdir(parents=True, exist_ok=True)
    for lv in range(10):
        for mark, fill in (("", None), ("o", ORANGE), ("v", VIOLET)):
            dot = f'<circle cx="24" cy="24" r="10.5" fill="{BG}"/><circle cx="24" cy="24" r="7" fill="{fill}"/>' if fill else ""
            (out / f"{lv}{mark}.svg").write_text(
                f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 48" width="48" height="48">'
                f'<rect x="2" y="2" width="44" height="44" rx="7" fill="{mix((lv + 0.5) / 10)}"/>{dot}</svg>\n')


def brain(w):
    """Every neuron drawn as the map of where it fires, joined by its real weights."""
    gx, gy, cell = 28, 14, 5
    grid = [[forward(w, [((i + 0.5) / gx * COLS - COLS / 2) / 3.5, (ROWS / 2 - (j + 0.5) / gy * ROWS) / 2])
             for i in range(gx)] for j in range(gy)]
    mw, mh = gx * cell, gy * cell
    ys = [18 + k * (mh + 14) for k in range(H)]
    mid = ys[0] + (ys[-1] + mh - ys[0]) / 2
    cols = [(150, None), (450, None), (800, None)]

    def tile(x, y, value, c=cell):
        rows = {}
        for j in range(gy):
            for i in range(gx):
                rows.setdefault(level(value(grid[j][i])), []).append((i, j))
        rects = "".join(f'<path fill="{mix((lv + 0.5) / 10)}" d="' +
                        "".join(f"M{x + i * c} {y + j * c}h{c}v{c}h-{c}z" for i, j in cells) + '"/>'
                        for lv, cells in sorted(rows.items()))
        return f'<g shape-rendering="crispEdges">{rects}</g>'

    def wire(x0, y0, x1, y1, v):
        return (f'<path d="M{x0} {y0:.0f}C{(x0 + x1) / 2:.0f} {y0:.0f} {(x0 + x1) / 2:.0f} {y1:.0f} {x1} {y1:.0f}" '
                f'stroke="{ORANGE if v > 0 else VIOLET}" stroke-width="{min(7, 0.4 + abs(v) * 1.5):.1f}" '
                f'stroke-opacity="{min(0.9, 0.12 + abs(v) * 0.3):.2f}"/>')

    ins = [(60, mid - 75), (60, mid + 75)]
    big, ox = 11, 940
    oy = mid - gy * big / 2
    x1, x2 = 210, 560
    wires = "".join(wire(ins[j][0] + 14, ins[j][1], x1, ys[k] + mh / 2, w[0][k][j]) for k in range(H) for j in range(2))
    wires += "".join(wire(x1 + mw, ys[j] + mh / 2, x2, ys[k] + mh / 2, w[1][k][j]) for k in range(H) for j in range(H))
    wires += "".join(wire(x2 + mw, ys[j] + mh / 2, ox, mid, w[2][0][j]) for j in range(H))
    body = f'<g fill="none" stroke-linecap="round">{wires}</g>'
    arrow = {0: "M-6 0H6M2 -4L6 0L2 4", 1: "M0 6V-6M-4 -2L0 -6L4 -2"}
    for j, (x, y) in enumerate(ins):
        body += (f'<g transform="translate({x} {y:.0f})"><circle r="16" fill="{BG}" stroke="{INK}" stroke-width="2"/>'
                 f'<path d="{arrow[j]}" fill="none" stroke="{INK}" stroke-width="2"/></g>')
    for k in range(H):
        body += tile(x1, ys[k], lambda a, k=k: (a[1][k] + 1) / 2) + tile(x2, ys[k], lambda a, k=k: (a[2][k] + 1) / 2)
    body += tile(ox, round(oy), lambda a: 1 / (1 + math.exp(-max(-30, min(30, a[3][0])))), big)
    height = round(ys[-1] + mh + 18)
    label = "The network's 12 hidden neurons, each drawn as a map of where it fires, feeding the final answer"
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 {height}" width="1280" height="{height}" '
            f'role="img" aria-label="{label}"><title>{label}</title><rect width="1280" height="{height}" rx="22" fill="{BG}"/>{body}</svg>\n')


def seismograph(days, total):
    """One line per quarter, like the paper drum of a real station. Each day's jolt is sized by its count."""
    width, x0, x1, gap = 1280, 160, 1235, 74
    n = 92
    rows = [days[max(0, len(days) - n * (4 - i)):len(days) - n * (3 - i)] for i in range(4)]
    top = max([c for _, c in days] + [1])
    height = 4 * gap + 40
    r = random.Random(5)
    body = ""
    for i, row in enumerate(rows):
        y = 58 + i * gap
        step = (x1 - x0) / n
        d, x = f"M{x0} {y}", x0
        carry = 0.0
        for _, count in row:
            jolt = 34 * math.sqrt(count / top)
            for q in range(6):
                carry = max(jolt * math.exp(-q / 5), carry * 0.72)
                amp = max(0.7, carry)
                d += f"L{x + step * (q + 0.5) / 6:.1f} {y + (-1) ** q * amp * r.uniform(0.6, 1):.1f}"
            x += step
        label = date.fromisoformat(row[0][0]).strftime("%b %Y") if row else ""
        body += (f'<text x="36" y="{y + 7}" fill="{SOFT}" font-size="21" font-family="system-ui,-apple-system,Segoe UI,Helvetica,Arial,sans-serif">{label}</text>'
                 f'<path class="t" style="animation-delay:{i * 0.7:.1f}s" pathLength="1" d="{d}" fill="none" stroke="{INK if i < 3 else ORANGE}" stroke-width="1.6" stroke-linejoin="round"/>')
    css = (".t{stroke-dasharray:1;animation:t 2.6s linear both}@keyframes t{from{stroke-dashoffset:1}}"
           "@media(prefers-reduced-motion:reduce){.t{animation:none}}")
    label = f"{total} contributions in the past year, drawn as a seismograph trace"
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" '
            f'aria-label="{label}"><title>{label}</title><style>{css}</style><rect width="{width}" height="{height}" rx="22" fill="{BG}"/>{body}</svg>\n')


# ------------------------------------------------------------ README
def put(text, name, body):
    return re.sub(rf"(<!--{name}-->).*?(<!--/{name}-->)", lambda m: m[1] + body + m[2], text, flags=re.S)


def board(state):
    marks = {(p["x"], p["y"]): "vo"[p["c"]] for p in state["points"]}
    lines = []
    for y in range(ROWS):
        row = ""
        for x in range(COLS):
            p = predict(state["w"], x, y)
            want = "violet" if (marks.get((x, y)) or ("o" if p >= 0.5 else "v")) == "o" else "orange"
            url = (f"https://github.com/{REPO}/issues/new?title=net%3A+flip+{x}%2C{y}"
                   f"&body=Press+the+green+Create+button+to+teach+the+network+that+this+square+is+{want}."
                   f"+It+retrains+and+the+profile+redraws+in+about+a+minute.")
            row += (f'<a href="{url}"><img src="net/tiles/{level(p)}{marks.get((x, y), "")}.svg" width="7%" '
                    f'align="top" alt="Teach square {x},{y} {want}"></a>')
        lines.append(row)
    return "\n<p align=\"center\">" + "<br>".join(lines) + "</p>\n"


def replace_image(folder, stem, tag, content):
    """A new file name each time, so GitHub's image cache never shows an old picture."""
    for old in (ROOT / folder).glob(f"{stem}-*.svg"):
        old.unlink()
    (ROOT / folder / f"{stem}-{tag}.svg").write_text(content)
    return f"{folder}/{stem}-{tag}.svg"


def gh(*args):
    return subprocess.run(["gh", *args], check=True, capture_output=True, text=True).stdout


def contributions():
    query = "query($u:String!){user(login:$u){contributionsCollection{contributionCalendar{totalContributions weeks{contributionDays{date contributionCount}}}}}}"
    cal = json.loads(gh("api", "graphql", "-f", f"query={query}", "-f", f"u={OWNER}"))
    cal = cal["data"]["user"]["contributionsCollection"]["contributionCalendar"]
    days = [(d["date"], d["contributionCount"]) for wk in cal["weeks"] for d in wk["contributionDays"]]
    return days, cal["totalContributions"]


def render(state, activity=None):
    readme = ROOT / "README.md"
    text = readme.read_text()
    right = sum((predict(state["w"], p["x"], p["y"]) >= 0.5) == bool(p["c"]) for p in state["points"])
    who = ", ".join(f'<a href="https://github.com/{u}">{u}</a>' for u in state["recent"])
    text = put(text, "board", board(state))
    text = put(text, "score", f'<p>{state["lessons"]} lessons so far. It currently agrees with {right} of its {len(state["points"])} dots.'
               + (f" Latest teachers: {who}." if who else " Nobody has taught it yet, so you would be the first.") + "</p>")
    src = replace_image("net", "brain", state["lessons"], brain(state["w"]))
    text = put(text, "brain", f'<p><img src="{src}" width="100%" alt="Each hidden neuron drawn as a map of where it fires, joined by its real weights"></p>')
    if activity:
        days, total = activity
        src = replace_image("assets", "activity", days[-1][0], seismograph(days, total))
        text = put(text, "activity", f'<p><img src="{src}" width="100%" alt="{total} contributions in the past year, drawn as a seismograph trace"></p>')
    readme.write_text(text)


def main():
    state = json.loads(STATE.read_text())
    issues = json.loads(gh("api", f"repos/{REPO}/issues?state=open&sort=created&direction=asc&per_page=30"))
    done = []
    for issue in issues:
        m = TITLE.match(issue["title"].strip())
        if not m or "pull_request" in issue:
            continue
        x, y = int(m[1]), int(m[2])
        if x < COLS and y < ROWS:
            c = flip(state, x, y, issue["user"]["login"])
            done.append((issue["number"], x, y, c))
    if done:
        train(state["w"], state["points"], 700)
        STATE.write_text(json.dumps(state) + "\n")
    render(state, contributions())
    notes = []
    for number, x, y, c in done:
        now = predict(state["w"], x, y)
        learned = (now >= 0.5) == bool(c)
        colour = "orange" if c else "violet"
        sure = round((now if c else 1 - now) * 100)
        notes.append({"number": number, "body":
                      f"Lesson taken. After retraining, the network is {sure}% sure that square is {colour}."
                      + ("" if learned else " It still disagrees with you, so try teaching a neighbouring square too.")
                      + f"\n\n[See the new board](https://github.com/{OWNER}#teach-my-neural-network)"})
    (ROOT / ".replies.json").write_text(json.dumps(notes))


if __name__ == "__main__":
    main()
