"""Method diagram (Fig. 1) as SVG: tall for a paper column, wide for the slide."""
import sys
from html import escape
out_dir = sys.argv[1]
NAVY, INK, MUTED, FILL, STROKE, HI = "#202D57", "#191919", "#5c5c5c", "#F1F4FA", "#9aa5c4", "#f47230"

def svg(W, H, boxes, arrows, lanes, fs, tdx=12):
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="Liberation Sans, Arial, Helvetica, sans-serif">',
         '<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
         f'<path d="M0,0 L10,5 L0,10 z" fill="{NAVY}"/></marker></defs>', f'<rect width="{W}" height="{H}" fill="white"/>']
    for (x, y, w, h, title) in lanes:
        o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="none" stroke="#c9cfdd" stroke-dasharray="6 5"/>')
        o.append(f'<text x="{x + tdx}" y="{y + fs + 6}" font-size="{fs}" font-weight="700" fill="{NAVY}">{escape(title)}</text>')
    for key, (x, y, w, h, lines, hi) in boxes.items():
        o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{"#fff4ec" if hi else FILL}" stroke="{HI if hi else STROKE}" stroke-width="{2.2 if hi else 1.3}"/>')
        n = len(lines); lh = fs * 1.22
        y0 = y + h / 2 - (n - 1) * lh / 2 + fs * 0.35
        for i, (t, bold) in enumerate(lines):
            o.append(f'<text x="{x + w / 2}" y="{y0 + i * lh:.1f}" font-size="{fs}" text-anchor="middle" fill="{NAVY if bold else INK}"'
                     f'{" font-weight=\"700\"" if bold else ""}>{escape(t)}</text>')
    for pts, label in arrows:
        d = "M" + " L".join(f"{px},{py}" for px, py in pts)
        o.append(f'<path d="{d}" fill="none" stroke="{NAVY}" stroke-width="2" marker-end="url(#ah)"/>')
        if label:
            (lx, ly, txt) = label
            o.append(f'<text x="{lx}" y="{ly}" font-size="{fs * 0.85}" fill="{MUTED}" font-style="italic" text-anchor="middle">{escape(txt)}</text>')
    o.append("</svg>")
    return "\n".join(o)

B = lambda *l: [(t, i == 0) for i, t in enumerate(l)]
# ---- wide (slide): two lanes, five boxes each ----
W, H, fs = 1500, 610, 21
bw, bh, gap, x0 = 248, 150, 42, 40
xs = [x0 + i * (bw + gap) for i in range(5)]
yt, ys = 70, 410
wide_boxes = {
    "t1": (xs[0], yt, bw, bh, B("Training split", "subjects in 4", "disjoint folds"), False),
    "t2": (xs[1], yt, bw, bh, B("MS-TCN × 4", "trained on 3 folds,", "labels the 4th fold"), True),
    "t3": (xs[2], yt, bw, bh, B("Measured errors", "prefix-only labels for", "every training cut"), True),
    "t4": (xs[3], yt, bw, bh, B("Mix histories", "predicted with prob. p,", "ground truth otherwise"), True),
    "t5": (xs[4], yt, bw, bh, B("Train GRU", "anticipator; targets", "always ground truth"), False),
    "s1": (xs[0], ys, bw, bh, B("Test video", "I3D features of the", "first 20% or 30%"), False),
    "s2": (xs[1], ys, bw, bh, B("MS-TCN", "trained on the whole", "split; prefix only"), False),
    "s3": (xs[2], ys, bw, bh, B("Predicted history", "action labels and", "durations"), False),
    "s4": (xs[3], ys, bw, bh, B("Frozen anticipator", "recursive forecast of", "label + duration"), False),
    "s5": (xs[4], ys, bw, bh, B("Future actions", "next 10–50% of video;", "MoC vs ground truth"), False),
}
row = lambda keys, y: [([(xs[i] + bw, y + bh / 2), (xs[i + 1] - 4, y + bh / 2)], None) for i in range(4)]
wide_arrows = row("t", yt) + row("s", ys) + [([(xs[4] + bw / 2, yt + bh), (xs[4] + bw / 2, (yt + bh + ys) / 2), (xs[3] + bw / 2, (yt + bh + ys) / 2), (xs[3] + bw / 2, ys - 4)],
                                             (xs[3] + bw + gap / 2 + 10, (yt + bh + ys) / 2 - 10, "trained weights"))]
wide_lanes = [(20, 20, W - 40, 240, "Training: measured errors from subject-held-out segmenters (proposed)"),
              (20, 360, W - 40, 230, "Test: the same pipeline for every method")]
open(f"{out_dir}/method_wide.svg", "w").write(svg(W, H, wide_boxes, wide_arrows, wide_lanes, fs))

# ---- tall (paper column) ----
W, H, fs = 700, 900, 21
bw, bh = 290, 118
cx = [58, 378]
r = [70, 222, 374, 610, 762]
tall_boxes = {
    "t1": (cx[0], r[0], bw, bh, B("Training split", "subjects in 4 disjoint", "folds"), False),
    "t2": (cx[1], r[0], bw, bh, B("MS-TCN × 4", "trained on 3 folds,", "labels the 4th fold"), True),
    "t3": (cx[1], r[1], bw, bh, B("Measured errors", "prefix-only labels for", "every training cut"), True),
    "t4": (cx[0], r[1], bw, bh, B("Mix histories", "predicted with prob. p,", "ground truth otherwise"), True),
    "t5": (cx[0], r[2], bw, bh, B("Train GRU anticipator", "future targets always", "ground truth"), False),
    "s1": (cx[0], r[3], bw, bh, B("Test video", "I3D features of the", "first 20% or 30%"), False),
    "s2": (cx[1], r[3], bw, bh, B("MS-TCN", "whole training split;", "prefix only"), False),
    "s3": (cx[1], r[4], bw, bh, B("Predicted history", "labels and durations"), False),
    "s4": (cx[0], r[4], bw, bh, B("Frozen anticipator", "forecast next 10–50%;", "MoC vs ground truth"), False),
}
mid = lambda i: r[i] + bh / 2
tall_arrows = [([(cx[0] + bw, mid(0)), (cx[1] - 4, mid(0))], None),
               ([(cx[1] + bw / 2, r[0] + bh), (cx[1] + bw / 2, r[1] - 4)], None),
               ([(cx[1], mid(1)), (cx[0] + bw + 4, mid(1))], None),
               ([(cx[0] + bw / 2, r[1] + bh), (cx[0] + bw / 2, r[2] - 4)], None),
               ([(cx[0], mid(2)), (34, mid(2)), (34, mid(4)), (cx[0] - 4, mid(4))], (128, 546, "trained weights")),
               ([(cx[0] + bw, mid(3)), (cx[1] - 4, mid(3))], None),
               ([(cx[1] + bw / 2, r[3] + bh), (cx[1] + bw / 2, r[4] - 4)], None),
               ([(cx[1], r[4] + bh - 30), (cx[0] + bw + 4, r[4] + bh - 30)], None)]
tall_lanes = [(14, 16, W - 28, 494, "Training (proposed change)"), (14, 566, W - 28, 326, "Test (every method)")]
open(f"{out_dir}/method_tall.svg", "w").write(svg(W, H, tall_boxes, tall_arrows, tall_lanes, fs, tdx=44))

# ---- slide version: four boxes per lane, larger type ----
W, H, fs = 1200, 560, 30
bw, bh, gap, x0 = 262, 150, 36, 33
xs = [x0 + i * (bw + gap) for i in range(4)]
yt, ys = 66, 356
sb = {
    "t1": (xs[0], yt, bw, bh, B("Training split", "4 participant", "folds"), False),
    "t2": (xs[1], yt, bw, bh, B("MS-TCN × 4", "each skips", "one fold"), True),
    "t3": (xs[2], yt, bw, bh, B("Measured errors", "every training", "prefix"), True),
    "t4": (xs[3], yt, bw, bh, B("Train GRU", "history mixed", "with prob. p"), True),
    "s1": (xs[0], ys, bw, bh, B("Test video", "first 20% or", "30% observed"), False),
    "s2": (xs[1], ys, bw, bh, B("MS-TCN", "segments the", "prefix only"), False),
    "s3": (xs[2], ys, bw, bh, B("Frozen GRU", "forecasts", "the future"), False),
    "s4": (xs[3], ys, bw, bh, B("Future actions", "scored with", "MoC"), False),
}
sa = [([(xs[i] + bw, yt + bh / 2), (xs[i + 1] - 4, yt + bh / 2)], None) for i in range(3)] + \
     [([(xs[i] + bw, ys + bh / 2), (xs[i + 1] - 4, ys + bh / 2)], None) for i in range(3)] + \
     [([(xs[3] + bw / 2, yt + bh), (xs[3] + bw / 2, (yt + bh + ys) / 2), (xs[2] + bw / 2, (yt + bh + ys) / 2), (xs[2] + bw / 2, ys - 4)],
       (xs[2] + bw + gap / 2 + 40, (yt + bh + ys) / 2 - 12, "trained weights"))]
sl = [(12, 10, W - 24, 222, "Training (proposed)"), (12, 300, W - 24, 222, "Test (every method)")]
open(f"{out_dir}/method_slide.svg", "w").write(svg(W, H, sb, sa, sl, fs))
