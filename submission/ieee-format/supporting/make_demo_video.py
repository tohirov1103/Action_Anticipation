"""Render the 62-second demo video from the study's own outputs (run from the project root).

    .venv/bin/python -B make_demo_video.py OUT.mp4 [POSTER.png]

Example video: Breakfast P03_cam01_P03_cereals, the first test video of split 1 in sorted order
(the same fixed rule as the paper's Fig. 3). Models: official split-1 runs, seed 0.
"""
import subprocess, sys, textwrap
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch, Rectangle

sys.path.insert(0, ".")
from anticipation.data import Dataset, to_segments
from anticipation.evaluate import load_run
from anticipation.inference import anticipate
from segmentation.predict import load_model, segment
from segmentation.train import load_video

OUT = sys.argv[1]; POSTER = sys.argv[2] if len(sys.argv) > 2 else None
FPS, DUR, W, H = 30, 62.0, 1920, 1080

# ---------------- data ----------------
ds = Dataset("data/breakfast"); VIDEO = "P03_cam01_P03_cereals"
gt = ds.ground_truth(VIDEO); n = len(gt); t_obs = int(0.2 * n); hor = int(0.5 * n)
prefix = ds.read_labels(f"labels/breakfast/mstcn/split1/obs0.2/{VIDEO}.txt")
seg = load_model("models/mstcn/breakfast/split1/full", ds.n_classes, "cpu"); seg.eval()
feats, _ = load_video(ds, VIDEO); whole = segment(seg, feats, 1, "cpu")[:t_obs]
fc = {}
for m in ("B0", "proposed"):
    cfg, model = load_run(f"runs/replication/breakfast/split1/{m}/seed0", "cpu")
    fc[m, "prefix"] = np.load(f"runs/replication/breakfast/split1/{m}/seed0/predictions/mstcn__test.split1.npz")[f"{VIDEO}/obs0.2-pred0.5"].astype(int)
    fc[m, "whole"] = anticipate(model, whole, n, 0.5, cfg["len_scale"], "cpu")
future = gt[t_obs:t_obs + hor]
acc = {k: 100 * float((v == future).mean()) for k, v in fc.items()}
print({f"{k[0]}/{k[1]}": round(a, 1) for k, a in acc.items()})

# ---------------- style ----------------
NAVY, GOLD, INK, MUTED, CARD, LINE = "#202D57", "#C28A14", "#191919", "#5c5c5c", "#F1F4FA", "#c9cfdd"
PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SIL = ds.class_ids["SIL"]
order = []
for f in [gt[:t_obs + hor], prefix, whole] + list(fc.values()):
    for c in to_segments(f)[0]:
        if c != SIL and c not in order:
            order.append(c)
assert len(order) <= len(PAL), [ds.classes[c] for c in order]
COLOR = {c: PAL[i] for i, c in enumerate(order)}; COLOR[SIL] = "#bdbdbd"
DARK_TEXT = {order[i] for i in range(len(order)) if PAL[i] in ("#257de0", "#008a17", "#6a4ce2")}
NAME = lambda c: ds.classes[c].replace("_", " ")
FONT = "Liberation Sans"
pt = lambda px: px * 72 / 100

# layout (pixels, y downwards)
X0, X1, VIEW = 560, 1560, 0.70
fx = lambda frame: X0 + (frame / n) / VIEW * (X1 - X0)
ROWS = {"gt": 215, "hist": 295, "b0": 375, "ours": 455, "w_hist": 652, "w_b0": 730, "w_ours": 808}
BAR = 52

fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
ax = fig.add_axes([0, 0, 1, 1])
renderer = fig.canvas.get_renderer()
_width_cache = {}
def text_width(s, px, bold=False):
    key = (s, px, bold)
    if key not in _width_cache:
        fp = FontProperties(family=FONT, size=pt(px), weight="bold" if bold else "normal")
        _width_cache[key] = renderer.get_text_width_height_descent(s, fp, ismath=False)[0]
    return _width_cache[key]

def T(x, y, s, px, color=INK, bold=False, ha="left", va="center", alpha=1.0, italic=False, z=3):
    ax.text(x, y, s, fontsize=pt(px), color=color, fontweight="bold" if bold else "normal", ha=ha, va=va,
            alpha=alpha, family=FONT, style="italic" if italic else "normal", zorder=z)

def box(x, y, w, h, color, alpha=1.0, r=0, ec="none", lw=0, ls="-", z=1):
    if r:
        ax.add_patch(FancyBboxPatch((x + r, y + r), w - 2 * r, h - 2 * r, boxstyle=f"round,pad={r}", fc=color, ec=ec, lw=lw, alpha=alpha, ls=ls, zorder=z))
    else:
        ax.add_patch(Rectangle((x, y), w, h, fc=color, ec=ec, lw=lw, alpha=alpha, ls=ls, zorder=z))

ease = lambda u: 0.0 if u <= 0 else 1.0 if u >= 1 else u * u * (3 - 2 * u)
prog = lambda t, a, b: ease((t - a) / (b - a))

def track(row, frames, start, upto, alpha=1.0):
    """Draw frames[0:upto] of a track starting at video frame `start`."""
    y = ROWS[row] - BAR / 2; pos = 0
    for c, L in zip(*to_segments(frames)):
        shown = min(L, max(0, upto - pos))
        if shown <= 0:
            break
        xa, xb = fx(start + pos), fx(start + pos + shown)
        box(xa, y, xb - xa - 2, BAR, COLOR[c], alpha)
        label = NAME(c)
        if shown == L and text_width(label, 19) < (xb - xa) - 10:
            T((xa + xb) / 2, ROWS[row], label, 19, "white" if c in DARK_TEXT else INK, ha="center", alpha=alpha)
        pos += L

def correctness(row, pred, upto, alpha=1.0):
    y = ROWS[row] + BAR / 2 + 4
    ok = pred[:upto] == future[:upto]
    box(fx(t_obs), y, fx(t_obs + upto) - fx(t_obs), 7, "#e3e6ee", alpha)
    for c, L, s in zip(*to_segments(ok.astype(int)), np.cumsum(np.r_[0, to_segments(ok.astype(int))[1][:-1]])):
        if c == 1:
            box(fx(t_obs + s), y, fx(t_obs + s + L) - fx(t_obs + s), 7, NAVY, alpha)

def row_label(row, line1, line2, alpha=1.0):
    T(80, ROWS[row] - 12, line1, 23, NAVY, bold=True, alpha=alpha)
    T(80, ROWS[row] + 15, line2, 18, MUTED, alpha=alpha)

def accuracy(row, value, alpha):
    T(X1 + 40, ROWS[row] - 8, f"{value:.0f}%", 34, NAVY, bold=True, alpha=alpha)
    T(X1 + 40, ROWS[row] + 22, "of future frames correct", 16, MUTED, alpha=alpha)

SCENES = [  # start, step label, headline, caption
    (5.0, "Step 1 of 5", "The system watches the first 20% of the video",
     "The model sees only video features. The top row is the human annotation, shown for reference: the person takes a bowl and starts pouring cereals."),
    (13.0, "Step 2 of 5", "The segmenter (MS-TCN) labels what it saw",
     "It labels the whole history as background (SIL). Given a cut-off video, MS-TCN treats the cut as the end of the video."),
    (21.0, "Step 3 of 5", "Two forecasters predict the next 50% from that history",
     "B0 was trained on clean labels; ours was trained on real segmenter mistakes. Both continue the background and then guess other recipes."),
    (30.0, "Step 4 of 5", "Compare with what really happened",
     "Dark ticks under each forecast mark correct frames. With a wrong history, neither forecast follows the real recipe."),
    (39.0, "Step 5 of 5", "Diagnostic: what if the segmenter saw the whole video?",
     "This history uses future frames, so it is not a fair test input; it shows where the problem lies. Given the right history, both forecasters predict take bowl → pour cereals → pour milk."),
]

def scene_at(t):
    cur = None
    for s in SCENES:
        if t >= s[0]:
            cur = s
    return cur

def draw(t):
    ax.clear(); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
    box(0, 0, W, H, "white", z=0)
    if not (t < 4.5 or t >= 52.5):
        draw_timeline(t)
    draw_cards(t)


def draw_timeline(t):
    sc = scene_at(t)
    # header
    if sc:
        T(80, 62, sc[1].upper(), 21, GOLD, bold=True)
        T(80, 112, sc[2], 40, NAVY, bold=True)
    # axis and now-line
    for p in range(0, 71, 10):
        x = fx(p / 100 * n)
        ax.plot([x, x], [503, 511], color=MUTED, lw=1.2)
        T(x, 528, f"{p}", 17, MUTED, ha="center")
    ax.plot([X0, X1], [503, 503], color=MUTED, lw=1.2)
    T((X0 + X1) / 2, 556, "% of the video", 17, MUTED, ha="center")
    diag = prog(t, 39.3, 40.3)
    xnow = fx(t_obs)
    ax.plot([xnow, xnow], [168, 488], color=INK, lw=2, ls=(0, (6, 5)))
    if diag > 0:
        ax.plot([xnow, xnow], [618, 618 + diag * (ROWS["w_ours"] + 32 - 618)], color=INK, lw=2, ls=(0, (6, 5)))
    T(xnow + 8, 172, "now", 18, INK, bold=True, va="center")

    # Step 1: playhead reveals the annotated history
    p1 = prog(t, 5.6, 10.0)
    dim = 1 - 0.62 * diag
    row_label("gt", "What really happens", "annotation, for reference")
    track("gt", gt[:t_obs], 0, int(p1 * t_obs))
    if t < 13.0 and 5.0 <= t:
        xp = fx(p1 * t_obs)
        ax.plot([xp, xp], [180, 480], color=GOLD, lw=3)
    # unknown future on the annotation row until step 4
    p4 = prog(t, 30.6, 33.6)
    fut_x0 = fx(t_obs + int(p4 * hor))
    if p4 < 1:
        box(fut_x0, ROWS["gt"] - BAR / 2, X1 - fut_x0, BAR, "white", ec="#b8bfd0", lw=1.4, ls=(0, (5, 4)))
        if t >= 5.0:
            T((fut_x0 + X1) / 2, ROWS["gt"], "future: not yet known", 19, MUTED, ha="center", italic=True)
    track("gt", future, t_obs, int(p4 * hor))

    # Step 2: segmenter history
    if t >= 13.0:
        row_label("hist", "Segmenter's history", "MS-TCN, first 20% only", dim)
        track("hist", prefix, 0, int(prog(t, 13.6, 16.4) * t_obs), dim)
    # Step 3: forecasts
    if t >= 21.0:
        row_label("b0", "Forecast: B0", "clean-label training", dim)
        row_label("ours", "Forecast: ours", "measured-error training", dim)
        track("b0", fc["B0", "prefix"], t_obs, int(prog(t, 21.6, 25.0) * hor), dim)
        track("ours", fc["proposed", "prefix"], t_obs, int(prog(t, 23.2, 26.8) * hor), dim)
    # Step 4: correctness and accuracy
    if t >= 30.0:
        a = prog(t, 33.8, 34.6) * dim
        correctness("b0", fc["B0", "prefix"], int(p4 * hor), dim)
        correctness("ours", fc["proposed", "prefix"], int(p4 * hor), dim)
        accuracy("b0", acc["B0", "prefix"], a); accuracy("ours", acc["proposed", "prefix"], a)
    # Step 5: diagnostic rows
    if t >= 39.0:
        ax.plot([80, 1840], [578, 578], color=LINE, lw=1.5, alpha=diag)
        T(80, 603, "If the segmenter had seen the whole video (diagnostic only: uses future frames)", 20, GOLD, bold=True, alpha=diag)
        row_label("w_hist", "Segmenter's history", "whole video seen", diag)
        row_label("w_b0", "Forecast: B0", "from that history", diag)
        row_label("w_ours", "Forecast: ours", "from that history", diag)
        track("w_hist", whole, 0, int(prog(t, 40.3, 42.0) * t_obs), diag)
        track("w_b0", fc["B0", "whole"], t_obs, int(prog(t, 42.0, 44.6) * hor), diag)
        track("w_ours", fc["proposed", "whole"], t_obs, int(prog(t, 42.8, 45.4) * hor), diag)
        if t >= 45.4:
            a = prog(t, 45.6, 46.4)
            correctness("w_b0", fc["B0", "whole"], hor, a); correctness("w_ours", fc["proposed", "whole"], hor, a)
            accuracy("w_b0", acc["B0", "whole"], a); accuracy("w_ours", acc["proposed", "whole"], a)

    # legend and caption
    lx = 80
    for c in [SIL] + order:
        box(lx, 864, 22, 22, COLOR[c]); T(lx + 30, 875, NAME(c), 17, INK)
        lx += 52 + text_width(NAME(c), 17) + 10
    box(lx + 10, 872, 40, 7, NAVY); T(lx + 58, 875, "correct frame", 17, INK)
    box(80, 905, 1760, 120, CARD, r=14)
    if sc:
        for i, line in enumerate(textwrap.wrap(sc[3], 118)):
            T(110, 945 + i * 36, line, 25, INK)
    T(80, 1056, "Team Swift · Learning to Forecast Actions from Imperfect Video Labels · Breakfast test video P03_cam01_P03_cereals, split 1, seed 0", 15, MUTED)



def draw_cards(t):
    if t < 5.0:
        ab = 1 - prog(t, 4.5, 5.0)
        a = 1 - prog(t, 4.3, 4.6)
        box(0, 0, W, H, NAVY, ab, z=20)
        T(160, 330, "DEMO", 26, GOLD, bold=True, alpha=a, z=21)
        T(160, 410, "Forecasting cooking actions", 66, "white", bold=True, alpha=a, z=21)
        T(160, 490, "from imperfect video labels", 66, "white", bold=True, alpha=a, z=21)
        T(160, 590, "Breakfast test video P03_cam01_P03_cereals · a person making cereals", 30, "white", alpha=a, z=21)
        T(160, 640, "Chosen by a fixed rule (first test video of split 1), not by its result · models: split 1, seed 0", 22, "#c9d2ea", alpha=a, z=21)
        T(160, 860, "Team Swift · Central Asian University", 24, "#c9d2ea", alpha=a, z=21)
    if t >= 52.0:
        box(0, 0, W, H, "white", prog(t, 52.0, 52.5), z=20)
        a = prog(t, 52.5, 53.0)
        T(80, 62, "ACROSS ALL TEST VIDEOS", 21, GOLD, bold=True, alpha=a, z=21)
        T(80, 112, "What the full study shows", 40, NAVY, bold=True, alpha=a, z=21)
        stats = [("+2.77 / +1.78", "MoC points: training on measured errors beats clean-label training (Breakfast / 50Salads, 5 seeds)"),
                 ("85%", "of Breakfast histories end in background when the video is cut and segmented alone (truth: 5%)"),
                 ("6.4% → 32.7%", "baseline accuracy on Breakfast if the segmenter saw the whole video (diagnostic)")]
        for i, (big, small) in enumerate(stats):
            y0 = 200 + i * 230; a_i = prog(t, 52.6 + i * 0.9, 53.4 + i * 0.9) * a
            box(80, y0, 1760, 200, NAVY if i == 0 else CARD, a_i, r=16, z=20)
            col = "white" if i == 0 else NAVY
            T(130, y0 + 100, big, 64, col, bold=True, alpha=a_i, z=21)
            for j, line in enumerate(textwrap.wrap(small, 58)):
                T(820, y0 + 78 + j * 44, line, 30, "white" if i == 0 else INK, alpha=a_i, z=21)
        T(80, 925, "Takeaway: on Breakfast, how the observed video is segmented matters more than whose errors the forecaster learns from.", 26, NAVY, bold=True, alpha=prog(t, 56.0, 57.0) * a, z=21)
        T(80, 1056, "Team Swift · Learning to Forecast Actions from Imperfect Video Labels", 15, MUTED, alpha=a, z=21)


import os
if os.environ.get("STILLS"):  # quick layout check: render selected times to PNG and stop
    for ts in os.environ["STILLS"].split(","):
        draw(float(ts)); fig.savefig(f"{OUT}-{ts}.png", dpi=100)
    sys.exit(0)

cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
       "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", OUT]
proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
frames = int(DUR * FPS)
for k in range(frames):
    draw(k / FPS)
    fig.canvas.draw()
    proc.stdin.write(bytes(fig.canvas.buffer_rgba()))
    if POSTER and k == int(48.0 * FPS):
        fig.savefig(POSTER, dpi=100)
proc.stdin.close(); proc.wait()
print("frames", frames, "exit", proc.returncode)
