"""Breakfast truncation diagnostic on every official test video (all four splits).

For each split: segment each test video with the official full-split MS-TCN (a) over the whole
video and (b) using the exported prefix-only labels the study used. Report frame accuracy, the
last-observed-frame accuracy and the share of prefixes ending in SIL. Then score the frozen seed-0
B0 and proposed anticipators on (i) the study's prefix-only labels, which must reproduce the
official scores, and (ii) full-context labels cut at the same frame (a diagnostic input that sees
future frames, so it is not a valid test-time input).
"""
import csv, json, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, ".")
from anticipation.data import Dataset, read_bundle
from anticipation.protocol import ALPHAS, BETAS, observed_frames, predicted_frames, evaluation_window, class_counts, mean_over_classes
from anticipation.evaluate import load_run
from anticipation.inference import anticipate
from anticipation.sources import parse_source
from segmentation.predict import load_model, segment
from segmentation.train import load_video

torch.set_num_threads(4)
ds = Dataset("data/breakfast"); SIL = ds.class_ids["SIL"]
official = {}
with open("results/final/analysis/results.csv") as f:
    for r in csv.DictReader(f):
        if r["dataset"] == "breakfast" and r["seed"] == "0" and r["obs_source"] == "mstcn":
            official[(int(r["split"]), r["method"], float(r["alpha"]), float(r["beta"]))] = float(r["moc"])

class FullContext:
    def __init__(self): self.cache = {}
    def observe(self, video, t, n): return self.cache[video][:t]

report = {"splits": {}}
for split in (1, 2, 3, 4):
    t0 = time.time()
    videos = read_bundle(ds.bundle(split, "test"))
    seg = load_model(f"models/mstcn/breakfast/split{split}/full", ds.n_classes, "cpu"); seg.eval()
    prefix_src = parse_source(f"prefix:labels/breakfast/mstcn/split{split}", ds)
    full_src = FullContext()
    s = {"videos": len(videos), "full_correct": 0, "full_total": 0}
    for a in ALPHAS:
        s.update({f"{k}_{a}": 0 for k in ("prefix_correct", "fullcut_correct", "total", "last_prefix_ok",
                                           "last_full_ok", "last_prefix_sil", "last_full_sil", "last_gt_sil")})
    for v in videos:
        feats, gt = load_video(ds, v)
        full = segment(seg, feats, 1, "cpu"); full_src.cache[v] = full
        s["full_correct"] += int((full == gt).sum()); s["full_total"] += len(gt)
        for a in ALPHAS:
            t = observed_frames(len(gt), a)
            pre = prefix_src.observe(v, t, len(gt))
            s[f"prefix_correct_{a}"] += int((pre == gt[:t]).sum()); s[f"fullcut_correct_{a}"] += int((full[:t] == gt[:t]).sum())
            s[f"total_{a}"] += t
            s[f"last_prefix_ok_{a}"] += int(pre[-1] == gt[t - 1]); s[f"last_full_ok_{a}"] += int(full[t - 1] == gt[t - 1])
            s[f"last_prefix_sil_{a}"] += int(pre[-1] == SIL); s[f"last_full_sil_{a}"] += int(full[t - 1] == SIL)
            s[f"last_gt_sil_{a}"] += int(gt[t - 1] == SIL)
    s["moc"] = {}
    for method in ("B0", "proposed"):
        config, model = load_run(f"runs/replication/breakfast/split{split}/{method}/seed0", "cpu")
        for name, src in (("prefix", prefix_src), ("fullctx", full_src)):
            counts = {(a, b): [0, 0] for a in ALPHAS for b in BETAS}
            for v in videos:
                gt = ds.ground_truth(v); n = len(gt)
                for a in ALPHAS:
                    obs = src.observe(v, observed_frames(n, a), n)
                    fc = anticipate(model, obs, n, max(BETAS), config["len_scale"], "cpu")
                    for b in BETAS:
                        st, en = evaluation_window(n, a, b)
                        c, tot = class_counts(gt[st:en], fc[:predicted_frames(n, b)][:en - st], ds.n_classes)
                        counts[a, b][0] += c; counts[a, b][1] += tot
            mocs = {f"{a}-{b}": mean_over_classes(*counts[a, b]) for a in ALPHAS for b in BETAS}
            s["moc"][f"{method}/{name}"] = {"windows": mocs, "mean": float(np.mean(list(mocs.values())))}
            if name == "prefix":
                diffs = [abs(round(mocs[f"{a}-{b}"], 4) - official[(split, method, a, b)]) for a in ALPHAS for b in BETAS]
                s["moc"][f"{method}/{name}"]["max_abs_diff_vs_official"] = max(diffs)
    s["seconds"] = round(time.time() - t0)
    report["splits"][split] = s
    print(split, json.dumps({k: s[k] for k in ("videos", "seconds")}),
          {k: (round(v["mean"], 2), v.get("max_abs_diff_vs_official")) for k, v in s["moc"].items()}, flush=True)
    Path(sys.argv[1]).write_text(json.dumps(report, indent=1))
print("done")
