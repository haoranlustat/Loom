"""Draw Loom's README figures as SVG pages; headless Chrome renders them to PNG.

    python3 assets/make_figures.py        # needs google-chrome and the Fira Sans font

Typography rule for every figure: one sturdy sans (Fira Sans), black text only,
nothing thin, nothing grey, nothing italic. Emphasis comes from weight and size.
Grey is used for strokes only. The background is white, and the loom keeps its
colours: wood, steel, cream and ten thread colours.
"""
import pathlib
import subprocess

OUT = pathlib.Path(__file__).resolve().parent
INK = "#111111"
LINE, RULE = "#8c8c8c", "#cfcfcf"          # for strokes only, never for text
WOOD, WOOD_HI, STEEL, CREAM = "#8d6b45", "#b08a5d", "#d8d1c2", "#efe6d2"
COLORS = ["#e76f51", "#f4a261", "#e9c46a", "#a7c957", "#52b788",
          "#2a9d8f", "#4ea8de", "#6d6ff0", "#a565e8", "#e56b9f"]
P = [COLORS[0], COLORS[2], COLORS[4], COLORS[7]]   # one colour per principle
FONT = "'Fira Sans', 'Helvetica Neue', Arial, sans-serif"
DEFS = ('<defs><marker id="a" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" '
        'orient="auto-start-reverse"><path d="M1 1.5L8.5 5L1 8.5" fill="none" stroke="context-stroke" '
        'stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/></marker></defs>')


def t(x, y, s, size=26, weight=400, anchor="start"):
    return (f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}" font-weight="{weight}" '
            f'fill="{INK}" text-anchor="{anchor}">{s}</text>')


def person(cx, cy, label_y=None):
    return (f'<circle cx="{cx}" cy="{cy-20}" r="17" fill="none" stroke="{INK}" stroke-width="2.6"/>'
            f'<path d="M{cx-31} {cy+36} Q{cx-31} {cy+4} {cx} {cy+4} Q{cx+31} {cy+4} {cx+31} {cy+36}" fill="none" '
            f'stroke="{INK}" stroke-width="2.6" stroke-linecap="round"/>'
            + t(cx, label_y or cy + 70, "you", 28, 600, "middle"))


def sheet(x, y, w, h, colours, fill="#fff", stroke=INK):
    """A page with a few coloured lines of text on it."""
    out = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="3" fill="{fill}" stroke="{stroke}" stroke-width="1.6"/>']
    step = (h - 24) / max(len(colours), 1)
    for k, colour in enumerate(colours):
        yy = y + 12 + step * (k + 0.5)
        out.append(f'<line x1="{x+12}" y1="{yy:.1f}" x2="{x+w-12-(k%2)*w*0.2:.1f}" y2="{yy:.1f}" stroke="{colour}" '
                   f'stroke-width="4.5" stroke-linecap="round"/>')
    return "".join(out)


def page(name, w, h, body):
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">'
           f'<rect width="{w}" height="{h}" fill="#fff"/>{DEFS}{"".join(body)}</svg>')
    html = OUT / f"{name}.html"
    html.write_text(f'<!doctype html><html><body style="margin:0;background:#fff">{svg}</body></html>')
    subprocess.run(["google-chrome", "--headless=new", "--no-sandbox", "--disable-gpu", "--hide-scrollbars",
                    "--force-device-scale-factor=2", f"--window-size={w},{h}",
                    f"--screenshot={OUT / (name + '.png')}", f"file://{html}"], capture_output=True)
    html.unlink()


def hero():
    W, H = 1280, 560
    xs = [616 + i * 44 for i in range(10)]
    BEAM, REED, TOP, BOT = 78, 236, 296, 462
    rows = [TOP + 15 * j for j in range(12)]
    L, R = xs[0] - 30, xs[-1] + 30
    o = [t(70, 258, "Loom", 172, 600),
         t(76, 332, "One researcher,", 37, 400),
         t(76, 378, "ten agent research threads.", 37, 400),
         t(76, 440, "On goal. Simple. Within resources. Never idle.", 22, 500)]
    for x, c in zip(xs, COLORS):
        o.append(f'<line x1="{x}" y1="{BEAM+8}" x2="{x}" y2="{BOT+10}" stroke="{c}" stroke-width="5" stroke-linecap="round"/>')
    for y in rows:
        o.append(f'<line x1="{L+6}" y1="{y}" x2="{R-6}" y2="{y}" stroke="{CREAM}" stroke-width="12" stroke-linecap="round"/>')
    for j, y in enumerate(rows):
        for i, x in enumerate(xs):
            if (i + j) % 2 == 0:
                o.append(f'<line x1="{x}" y1="{y-6.5}" x2="{x}" y2="{y+6.5}" stroke="{COLORS[i]}" stroke-width="6"/>')
    for y in (BEAM - 8, BOT + 8):
        o.append(f'<rect x="{L-14}" y="{y}" width="{R-L+28}" height="18" rx="9" fill="{WOOD}"/>')
        o.append(f'<rect x="{L-8}" y="{y+3}" width="{R-L+16}" height="4" rx="2" fill="{WOOD_HI}" opacity="0.6"/>')
    o.append(f'<rect x="{L-6}" y="{REED-7}" width="{R-L+12}" height="14" rx="4" fill="{STEEL}"/>')
    for x, c in zip(xs, COLORS):
        o.append(f'<line x1="{x}" y1="{REED-9}" x2="{x}" y2="{REED+9}" stroke="{c}" stroke-width="5"/>')
    sy, sx = TOP - 26, xs[6] + 6
    o.append(f'<path d="M{L+6} {sy} L{sx-60} {sy}" stroke="{CREAM}" stroke-width="3" stroke-linecap="round"/>')
    o.append(f'<path d="M{sx-64} {sy} Q{sx} {sy-21} {sx+64} {sy} Q{sx} {sy+21} {sx-64} {sy} Z" fill="{WOOD_HI}" stroke="{WOOD}" stroke-width="2"/>')
    o.append(f'<rect x="{sx-24}" y="{sy-5.5}" width="48" height="11" rx="5.5" fill="{CREAM}"/>')
    for label, y in (("fixed goal", 150), ("non-stop work", sy + 8), ("simple project", 388),
                     ("watched resources", BOT + 24)):
        o.append(t(R + 22, y, label, 22, 500))
    page("loom-hero", W, H, o)


def problem():
    W, H = 1280, 560
    habits = ["circle in one corner and lose the big picture",
              "drift away from the original goal",
              "pile on details instead of changing the method",
              "scatter the code across a hundred files",
              "fill the disk with old notes and temporary files",
              "leave the GPU idle",
              "stop after every step and wait to be asked"]
    owner = [0, 0, 1, 1, 2, 2, 3]
    principles = [("The goal is fixed", "a sealed charter, re-read every cycle"),
                  ("Keep only what is needed", "a budget of files and folder levels"),
                  ("Resources are watched", "disk marks, a short memory, busy GPUs"),
                  ("The work never stops", "every cycle leaves the next step")]
    ys = [132 + i * 58 for i in range(7)]
    py = [(ys[0] + ys[1]) / 2 - 8, (ys[2] + ys[3]) / 2 - 8, (ys[4] + ys[5]) / 2 - 8, ys[6] - 8]
    o = [t(60, 66, "Left alone, an agent will", 32, 600), t(800, 66, "Loom holds it to", 32, 600)]
    for y, habit, k in zip(ys, habits, owner):
        o.append(t(60, y, habit, 25, 400))
        o.append(f'<path d="M672 {y-8} C736 {y-8} 726 {py[k]:.1f} 790 {py[k]:.1f}" fill="none" stroke="{P[k]}" '
                 f'stroke-width="4" stroke-linecap="round"/>')
    for k, (name, how) in enumerate(principles):
        o.append(f'<line x1="798" y1="{py[k]-20:.1f}" x2="798" y2="{py[k]+38:.1f}" stroke="{P[k]}" stroke-width="8" stroke-linecap="round"/>')
        o.append(t(822, py[k] + 4, name, 28, 600))
        o.append(t(822, py[k] + 36, how, 22, 400))
    page("fig-problem", W, H, o)


def goal():
    W, H = 1280, 500
    o = [t(60, 66, "The charter", 32, 600), t(500, 66, "Every cycle starts from it", 32, 600)]
    x, y, w, band = 60, 92, 330, 76
    o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{band*4}" rx="3" fill="#fff" stroke="{INK}" stroke-width="1.6"/>')
    for k, name in enumerate(["Goal", "Question", "Done when", "Not doing"]):
        top = y + k * band
        if k:
            o.append(f'<line x1="{x}" y1="{top}" x2="{x+w}" y2="{top}" stroke="{RULE}" stroke-width="1.4"/>')
        o.append(f'<line x1="{x+20}" y1="{top+16}" x2="{x+20}" y2="{top+band-16}" stroke="{COLORS[k*2]}" stroke-width="7" stroke-linecap="round"/>')
        o.append(t(x + 44, top + band / 2 + 9, name, 27, 600))
    # the seal
    o.append(f'<circle cx="{x+w-46}" cy="{y+band*4-44}" r="27" fill="{WOOD_HI}" stroke="{WOOD}" stroke-width="2"/>')
    o.append(f'<path d="M{x+w-58} {y+band*4-44} l9 9 l16 -19" fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>')
    o.append(t(60, 444, "Only the researcher edits it.", 25, 500))
    o.append(t(60, 478, "A changed charter stops the thread.", 25, 500))
    size, gap, x0, top = 52, 20, 500, 150
    o.append(f'<path d="M{x+w} 122 H{x0+9*(size+gap)+size/2}" fill="none" stroke="{INK}" stroke-width="2"/>')
    for i in range(10):
        cx = x0 + i * (size + gap) + size / 2
        back = (i + 1) % 5 == 0
        o.append(f'<line x1="{cx}" y1="122" x2="{cx}" y2="{top-4}" stroke="{INK}" stroke-width="2" marker-end="url(#a)"/>')
        o.append(f'<rect x="{cx-size/2}" y="{top}" width="{size}" height="{size}" rx="3" fill="{CREAM if back else "#fff"}" '
                 f'stroke="{WOOD if back else INK}" stroke-width="{2.4 if back else 1.6}"/>')
        if not back:
            o.append(f'<line x1="{cx-14}" y1="{top+size/2}" x2="{cx+14}" y2="{top+size/2}" stroke="{COLORS[i]}" stroke-width="5" stroke-linecap="round"/>')
        o.append(t(cx, top + size + 32, str(i + 1), 24, 600 if back else 400, "middle"))
    o.append(t(500, 316, "Cycles 5 and 10 are step backs: no code, three questions.", 26, 600))
    for k, line in enumerate(["What is the biggest unknown between here and done?",
                              "Is the recent work aimed at it?",
                              "What can be deleted?"]):
        o.append(f'<circle cx="510" cy="{358+k*38}" r="5" fill="{WOOD}"/>')
        o.append(t(530, 366 + k * 38, line, 25, 400))
    page("fig-goal", W, H, o)


def budget():
    W, H = 1280, 500
    o = [f'<line x1="640" y1="36" x2="640" y2="{H-36}" stroke="{RULE}" stroke-width="1.5"/>',
         t(60, 66, "What an agent builds", 32, 600), t(700, 66, "What the budget allows", 32, 600)]
    counts = [6, 8, 5, 9, 7, 8]
    for level, n in enumerate(counts):
        fx, fy = 70 + level * 44, 104 + level * 48
        if level:
            o.append(f'<path d="M{fx-30} {fy-30} V{fy+10} H{fx-4}" fill="none" stroke="{LINE}" stroke-width="1.6"/>')
        o.append(f'<path d="M{fx} {fy} h12 l5 6 h17 v22 h-34 z" fill="{CREAM}" stroke="{WOOD}" stroke-width="1.6" stroke-linejoin="round"/>')
        for k in range(n):
            o.append(f'<rect x="{fx+48+k*27}" y="{fy+2}" width="17" height="23" rx="2" fill="#fff" stroke="{LINE}" stroke-width="1.6"/>')
    o.append(t(60, 444, f"{sum(counts)} files, {len(counts)} folders deep.", 25, 500))
    o.append(t(60, 478, "Nobody will ever read it.", 25, 500))
    for k, name in enumerate(["experiment.ipynb", "data.py", "README.md"]):
        yy = 108 + k * 74
        o.append(sheet(700, yy, 46, 56, [P[k]] * 3))
        o.append(t(766, yy + 37, name, 26, 500))
    bx, by, bw = 700, 366, 500
    o.append(t(bx, by - 16, "3 of 12 files, 0 of 2 folder levels", 24, 500))
    o.append(f'<rect x="{bx}" y="{by}" width="{bw}" height="18" rx="9" fill="{CREAM}"/>')
    o.append(f'<rect x="{bx}" y="{by}" width="{bw*3/12}" height="18" rx="9" fill="{WOOD}"/>')
    o.append(t(700, 444, "One notebook is enough for most projects.", 25, 500))
    o.append(t(700, 478, "Over budget, the next cycle may only delete.", 25, 500))
    page("fig-budget", W, H, o)


def resources():
    W, H = 1280, 450
    x0, bw, nx = 250, 560, 850
    o = []

    def bar(y, share, colour, x=x0, width=bw):
        return (f'<rect x="{x}" y="{y}" width="{width}" height="22" rx="11" fill="{CREAM}"/>'
                + (f'<rect x="{x}" y="{y}" width="{width*share:.1f}" height="22" rx="11" fill="{colour}"/>' if share else ""))

    # disk
    y = 96
    o.append(t(60, y + 20, "Disk", 30, 600))
    o.append(bar(y, 0.62, WOOD_HI))
    for share, label, anchor, dx in ((0.8, "80%: clean up first", "end", 6), (0.9, "90%: stop", "start", -6)):
        mx = x0 + bw * share
        o.append(f'<line x1="{mx}" y1="{y-10}" x2="{mx}" y2="{y+32}" stroke="{INK}" stroke-width="3" stroke-linecap="round"/>')
        o.append(t(mx + dx, y - 20, label, 22, 500, anchor))
    o.append(t(x0, y + 58, "62% full", 22, 500))
    o.append(t(nx, y + 6, "A full disk stops every thread", 24, 400))
    o.append(t(nx, y + 38, "on the machine.", 24, 400))
    # gpu
    y = 236
    o.append(t(60, y + 20, "GPU", 30, 600))
    half = (bw - 20) / 2
    o.append(bar(y, 0.97, COLORS[4], x0, half))
    o.append(bar(y, 0, COLORS[4], x0 + half + 20, half))
    o.append(t(x0, y + 58, "GPU 0: 97% busy", 22, 500))
    o.append(t(x0 + half + 20, y + 58, "GPU 1: idle", 22, 500))
    o.append(t(nx, y + 6, "An idle GPU with a run ready", 24, 400))
    o.append(t(nx, y + 38, "gets the run first.", 24, 400))
    # memory
    y = 366
    o.append(t(60, y + 20, "Memory", 30, 600))
    o.append(bar(y, 48 / 120, COLORS[7]))
    o.append(t(x0, y + 58, "STATE.md: 48 of 120 lines", 22, 500))
    o.append(t(nx, y + 6, "One short file, rewritten every", 24, 400))
    o.append(t(nx, y + 38, "cycle. Temporary files: scratch/", 24, 400))
    page("fig-resources", W, H, o)


def loop():
    W, H = 1280, 450
    y = 132
    o = []
    # brief: the charter and the state, read first
    o.append(sheet(95, y - 46, 110, 92, [COLORS[0], COLORS[2], COLORS[4], COLORS[6]]))
    # one step: the shuttle
    sx = 470
    o.append(f'<line x1="{sx-110}" y1="{y}" x2="{sx-60}" y2="{y}" stroke="{CREAM}" stroke-width="5" stroke-linecap="round"/>')
    o.append(f'<path d="M{sx-72} {y} Q{sx} {y-26} {sx+72} {y} Q{sx} {y+26} {sx-72} {y} Z" fill="{WOOD_HI}" stroke="{WOOD}" stroke-width="2"/>')
    o.append(f'<rect x="{sx-26}" y="{y-6}" width="52" height="12" rx="6" fill="{CREAM}"/>')
    o.append(t(sx, y - 58, "every fifth cycle: step back", 23, 500, "middle"))
    # done: a strip of cloth, one more row woven
    o.append(sheet(740, y - 46, 100, 92, [COLORS[1], COLORS[3], COLORS[5], COLORS[7], COLORS[9]], CREAM, WOOD))
    o.append(person(1150, y + 6, label_y=y + 104))
    for cx, name, lines in ((150, "Brief", ["read the charter,", "the state, the checks"]),
                            (470, "One step", ["the smallest that", "moves toward done"]),
                            (790, "Done", ["say what it did,", "write the next step"]),
                            (1150, None, ["look in", "when you like"])):
        if name:
            o.append(t(cx, y + 104, name, 28, 600, "middle"))
        for k, line in enumerate(lines):
            o.append(t(cx, y + 138 + k * 30, line, 23, 400, "middle"))
    for x1, x2 in ((220, 350), (556, 726), (856, 1100)):
        o.append(f'<line x1="{x1}" y1="{y}" x2="{x2}" y2="{y}" stroke="{INK}" stroke-width="2" marker-end="url(#a)"/>')
    o.append(t(978, y - 16, "loom threads", 23, 500, "middle"))
    o.append(f'<path d="M790 {y+186} V{y+226} Q790 {y+244} 772 {y+244} H168 Q150 {y+244} 150 {y+226} V{y+188}" fill="none" '
             f'stroke="{INK}" stroke-width="2" stroke-dasharray="7 7" marker-end="url(#a)"/>')
    o.append(t(470, y + 284, "loom run starts a fresh agent for the next cycle", 24, 500, "middle"))
    page("fig-loop", W, H, o)


if __name__ == "__main__":
    hero(); problem(); goal(); budget(); resources(); loop()
