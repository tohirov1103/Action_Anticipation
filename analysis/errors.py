"""Measure frame confusion, segmentation and last-frame errors on saved observations."""

import argparse
from pathlib import Path

from anticipation.artifacts import write_json
from anticipation.corruption import error_statistics
from anticipation.data import Dataset, read_bundle
from anticipation.examples import cut_points
from anticipation.protocol import ALPHAS, observed_frames
from anticipation.sources import parse_source


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--split", type=int, required=True)
    parser.add_argument("--bundle", help="default: official training split for cuts/full, test split for prefix")
    parser.add_argument("--source", required=True)
    parser.add_argument("--mode", choices=["cuts", "prefix", "full"], default="cuts")
    parser.add_argument("--n-iterations", type=int, default=10)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    dataset = Dataset(Path(args.data_root) / args.dataset)
    bundle = args.bundle or dataset.bundle(args.split, "test" if args.mode == "prefix" else "train")
    videos = read_bundle(bundle)
    source = parse_source(args.source, dataset)
    def pairs(alphas=ALPHAS):
        for video in videos:
            gt = dataset.ground_truth(video)
            points = cut_points(gt, args.n_iterations) if args.mode == "cuts" else (
                [observed_frames(len(gt), a) for a in alphas] if args.mode == "prefix" else [len(gt)])
            for t in points:
                yield source.observe(video, t, len(gt)), gt[:t]
    result = error_statistics(pairs(), dataset.n_classes, include_edit=True)
    if args.mode == "prefix":
        result["by_alpha"] = {str(a): error_statistics(pairs([a]), dataset.n_classes, include_edit=True)
                              for a in ALPHAS}
    result.update(dataset=args.dataset, split=args.split, source=args.source, mode=args.mode,
                  bundle=str(bundle), classes=dataset.classes, n_videos=len(videos))
    write_json(args.out, result)
    print(f"frame error={result['frame_error']:.3f}, segment ratio={result['segment_ratio']:.3f}, last-frame error={result['last_frame_error']:.3f}")


if __name__ == "__main__":
    main()
