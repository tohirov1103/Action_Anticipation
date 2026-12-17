"""Every Breakfast training cut, all four splits: share of predicted histories that end in SIL and whose last label is correct."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
from anticipation.data import Dataset, read_bundle
ds = Dataset("data/breakfast"); SIL = ds.class_ids["SIL"]
res = {}
for split in (1, 2, 3, 4):
    st = {k: [0, 0, 0] for k in ("oof_cuts", "in_sample_cuts")}; gt_sil = n = 0
    for v in read_bundle(ds.bundle(split, "train")):
        gt = ds.ground_truth(v)
        for kind in st:
            with np.load(f"labels/breakfast/{kind}/split{split}/{v}.npz") as f:
                for key in f.files:
                    t = int(key); last = f[key][-1]
                    st[kind][0] += int(last == SIL); st[kind][1] += int(last == gt[t - 1]); st[kind][2] += 1
                    if kind == "oof_cuts": gt_sil += int(gt[t - 1] == SIL); n += 1
    res[split] = {"cuts": n, "gt_sil": gt_sil, **{k: dict(zip(("sil", "last_ok", "n"), x)) for k, x in st.items()}}
    print(split, res[split], flush=True)
Path(sys.argv[1]).write_text(json.dumps(res, indent=1))
