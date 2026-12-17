"""Figures for the paper (SVG, column width) and the deck (PNG). Data come from the archived study outputs."""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, ".")
from anticipation.data import Dataset, to_segments

S = Path(sys.argv[1]); A = Path("results/final/analysis")
INK, INK2, GRID, BLUE, ORANGE = "#191919", "#5c5c5c", "#d9d9d9", "#257de0", "#f47230"
plt.rcParams.update({"font.family": "Liberation Sans", "svg.fonttype": "path", "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})

# ---------- Forest plot of paired differences ----------
rows = [("vs B0", "mstcn", "B0"), ("vs B1", "mstcn", "B1"), ("vs in-sample", "mstcn", "in_sample"), ("vs B0, clean inputs", "gt", "B0")]
data = {}
for ds in ("breakfast", "50salads"):
    for label, src, base in rows:
        j = json.load(open(A / f"{ds}-proposed-vs-{base}-{src}.json"))
        data[ds, label] = (j["difference_points"], *j["ci95"])

def forest(ax, ds, title, fs, show_y):
    ys = np.arange(len(rows))[::-1]
    ax.axvline(0, color=INK2, lw=1)
    ax.axvline(-1, color=INK2, lw=0.8, ls=(0, (3, 3)))
    for y, (label, _, _) in zip(ys, rows):
        d, lo, hi = data[ds, label]
        clean = "clean" in label
        clears = (lo > -1) if clean else (lo > 0)
        ax.plot([lo, hi], [y, y], color=BLUE, lw=2, solid_capstyle="round")
        ax.plot(d, y, "o", ms=fs * 0.75, mfc=BLUE if clears else "white", mec=BLUE, mew=2, zorder=3)
        fmt = lambda v: f"{v:+.2f}".replace("-", "\u2212")
        ax.text(1.03, y, f"{fmt(d)}  [{fmt(lo)}, {fmt(hi)}]", transform=ax.get_yaxis_transform(),
                va="center", ha="left", fontsize=fs * 0.85, color=INK, clip_on=False)
    ax.set_yticks(ys); ax.set_yticklabels([r[0] for r in rows] if show_y else [], fontsize=fs)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlim(-2.6, 4.0); ax.set_xticks([-2, 0, 2, 4])
    ax.tick_params(axis="x", labelsize=fs * 0.9); ax.tick_params(axis="y", length=0)
    ax.set_title(title, fontsize=fs, loc="left", color=INK, fontweight="bold")
    ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)

def forest_fig(w, h, fs, vertical, out, margins):
    fig, axes = plt.subplots(2 if vertical else 1, 1 if vertical else 2, figsize=(w, h), sharex=True)
    forest(axes[0], "breakfast", "Breakfast (4 splits)", fs, True)
    forest(axes[1], "50salads", "50Salads (5 splits)", fs, True)
    axes[-1].set_xlabel("Proposed minus comparator (MoC points)", fontsize=fs * 0.9)
    if not vertical: axes[0].set_xlabel("Proposed minus comparator (MoC points)", fontsize=fs * 0.9)
    fig.subplots_adjust(left=margins[0], right=margins[1], top=0.93, bottom=0.12, hspace=0.32)
    for o in out: fig.savefig(o, dpi=300, bbox_inches="tight")
    plt.close(fig)

forest_fig(3.45, 3.1, 7.5, True, [S / "paper/fig/forest.svg"], (0.30, 0.64))
forest_fig(4.3, 4.3, 13.5, True, [S / "deck/fig/forest.png"], (0.37, 0.60))

# ---------- Demonstration timeline ----------
ds = Dataset("data/breakfast"); video, alpha, beta = "P03_cam01_P03_cereals", 0.2, 0.5
gt = ds.ground_truth(video); n = len(gt); t = int(alpha * n); h = int(beta * n)
pre = ds.read_labels(Path(f"labels/breakfast/mstcn/split1/obs{alpha}/{video}.txt"))
fc = {m: np.load(f"runs/replication/breakfast/split1/{m}/seed0/predictions/mstcn__test.split1.npz")[f"{video}/obs{alpha}-pred{beta}"].astype(int)
      for m in ("B0", "proposed")}
tracks = [("Ground truth", 0, gt[:t + h]), ("MS-TCN history", 0, pre), ("B0 forecast", t, fc["B0"]), ("Proposed forecast", t, fc["proposed"])]
order = []
for _, _, f in tracks:
    for c in to_segments(f)[0]:
        if c not in order and ds.classes[c] != "SIL": order.append(c)
pal = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
assert len(order) <= len(pal), order
color = {c: pal[i] for i, c in enumerate(order)}; color[ds.class_ids["SIL"]] = "#bdbdbd"
print("timeline classes", [ds.classes[c] for c in order])

def timeline(w, h_in, fs, out, label_min):
    fig, ax = plt.subplots(figsize=(w, h_in))
    seg_labels = []
    for row, (name, start, frames) in enumerate(tracks):
        y = len(tracks) - 1 - row; pos = start
        for c, L in zip(*to_segments(frames)):
            ax.barh(y, L / n, left=pos / n, height=0.62, color=color[c], edgecolor="white", linewidth=1)
            if L / n >= label_min:
                name_c = ds.classes[c].replace("_", " ")
                txt = ax.text((pos + L / 2) / n, y, name_c, ha="center", va="center", fontsize=fs * 0.8,
                        color="#191919" if c not in (order[0:1] + order[5:7]) else "white")
                seg_labels.append((txt, pos / n, (pos + L) / n))
            pos += L
    ax.axvline(alpha, color=INK, lw=1.2, ls=(0, (4, 3)))
    ax.text(alpha, len(tracks) - 0.35, " now (20% observed)", fontsize=fs * 0.8, va="bottom", ha="left", color=INK)
    ax.set_yticks(range(len(tracks))); ax.set_yticklabels([tr[0] for tr in tracks][::-1], fontsize=fs)
    ax.set_xlim(0, (t + h) / n); ax.set_ylim(-0.5, len(tracks) - 0.1)
    ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]); ax.set_xticklabels(["0", "10", "20", "30", "40", "50", "60", "70"], fontsize=fs * 0.85)
    ax.set_xlabel("Percent of the video", fontsize=fs * 0.9)
    ax.tick_params(axis="y", length=0)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    from matplotlib.patches import Patch
    handles = [Patch(color=color[c], label=ds.classes[c].replace("_", " ")) for c in [ds.class_ids["SIL"]] + order]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.45, -0.32), ncol=4, fontsize=fs * 0.8, frameon=False,
              handlelength=1, columnspacing=1)
    fig.tight_layout()
    fig.canvas.draw(); r = fig.canvas.get_renderer()
    for txt, x0, x1 in seg_labels:   # keep a label only if it fits inside its segment
        bb = txt.get_window_extent(r)
        sx0, sx1 = ax.transData.transform((x0, 0))[0], ax.transData.transform((x1, 0))[0]
        if bb.width > (sx1 - sx0) - 4: txt.remove()
    for o in out: fig.savefig(o, dpi=300, bbox_inches="tight")
    plt.close(fig)

timeline(3.45, 2.3, 7, [S / "paper/fig/timeline.svg"], 0.03)
timeline(7.2, 3.2, 14.5, [S / "deck/fig/timeline.png"], 0.03)

# ---------- Breakfast truncation diagnostic ----------
r = json.load(open(S / "sil_full_diag.json"))["splits"]
tot = lambda k: sum(x[k] for x in r.values()); V = tot("videos")
metrics = [("Frames labelled correctly", 100 * tot("fullcut_correct_0.2") / tot("total_0.2"), 100 * tot("prefix_correct_0.2") / tot("total_0.2")),
           ("Last observed frame correct", 100 * tot("last_full_ok_0.2") / V, 100 * tot("last_prefix_ok_0.2") / V),
           ("History ends in SIL", 100 * tot("last_full_sil_0.2") / V, 100 * tot("last_prefix_sil_0.2") / V)]
gt_sil = 100 * tot("last_gt_sil_0.2") / V
print("diag metrics", [(m, round(a, 1), round(b, 1)) for m, a, b in metrics], "gt sil", round(gt_sil, 1))

def diag_fig(w, h, fs, out, wrap=False):
    fig, ax = plt.subplots(figsize=(w, h))
    ys = np.arange(len(metrics))[::-1] * 1.0
    bh = 0.34
    for y, (name, full, pref) in zip(ys, metrics):
        ax.barh(y + bh / 2 + 0.02, full, height=bh, color=BLUE)
        ax.barh(y - bh / 2 - 0.02, pref, height=bh, color=ORANGE)
        for v, yy in ((full, y + bh / 2 + 0.02), (pref, y - bh / 2 - 0.02)):
            ax.text(v + 1.2, yy, f"{v:.1f}%", va="center", fontsize=fs * 0.85, color=INK)
    labels = [m[0] for m in metrics]; labels[2] = f"History ends in SIL\n(ground truth: {gt_sil:.1f}%)"
    if wrap: labels = ["Frames labelled\ncorrectly", "Last observed\nframe correct", f"History ends\nin SIL (truth\n{gt_sil:.1f}%)"]
    ax.set_yticks(ys); ax.set_yticklabels(labels, fontsize=fs)
    ax.set_xlim(0, 100); ax.set_xticks([0, 25, 50, 75, 100]); ax.tick_params(axis="x", labelsize=fs * 0.85)
    ax.set_xlabel("Percent of 1,712 test videos" if wrap else "Percent (1,712 test videos, 20% observed)", fontsize=fs * 0.9)
    ax.tick_params(axis="y", length=0); ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
    for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=BLUE, label="Whole video segmented (sees future)"), Patch(color=ORANGE, label="Prefix segmented alone (as deployed)")],
              loc="upper center", bbox_to_anchor=(0.30 if wrap else 0.35, -0.22 if wrap else -0.28), ncol=1, fontsize=fs * 0.85, frameon=False)
    fig.tight_layout()
    for o in out: fig.savefig(o, dpi=300, bbox_inches="tight")
    plt.close(fig)

diag_fig(3.45, 2.5, 7.5, [S / "paper/fig/truncation.svg"])
diag_fig(4.3, 4.2, 13, [S / "deck/fig/truncation.png"], wrap=True)

from PIL import Image as _I
for f in ("forest", "timeline", "truncation"):
    path = S / "deck/fig" / f"{f}.png"
    _I.open(path).convert("RGB").save(path)

import os as _os
if _os.environ.get("POSTER_DIR"):  # larger type for an A0 poster column (~9.6 in wide)
    _P = Path(_os.environ["POSTER_DIR"])
    forest_fig(3.5, 3.3, 9.5, True, [_P / "forest.svg"], (0.33, 0.62))
    timeline(3.5, 2.8, 8.5, [_P / "timeline.svg"], 0.03)
    diag_fig(3.5, 3.2, 9.5, [_P / "truncation.svg"], wrap=True)
