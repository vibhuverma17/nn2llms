"""AlexNet replication: one entry point for every step.

    uv run python run.py reproduce --download                  # the whole paper, end to end
    uv run python run.py reproduce --archives ~/ilsvrc2012     # same, from image-net.org tar files
    uv run python run.py reproduce --experiments main          # just Table 2's "1 CNN"
    uv run python run.py report                                # paper vs ours, all results
    uv run python run.py download                              # ILSVRC-2012 from Hugging Face, 256x256
    uv run python run.py prepare --archives ~/ilsvrc2012       # or from image-net.org tar files
    uv run python run.py stats                                 # mean image + RGB PCA
    uv run python run.py train --config configs/imagenette.yaml
    uv run python run.py evaluate runs/paper_imagenet/main/best.pt [more.pt ...]
    uv run python run.py benchmark --amp --channels-last
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from alexnet.config import load_config
from alexnet.paper import EXPERIMENTS

PAPER_CONFIG = "configs/paper_imagenet.yaml"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def with_config(sp, default=PAPER_CONFIG):
        sp.add_argument("--config", default=default)
        sp.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                        help="config overrides, e.g. train.amp=true optim.lr=0.02")

    sp = sub.add_parser("reproduce", help="data -> stats -> all experiments -> report")
    with_config(sp)
    source = sp.add_mutually_exclusive_group()
    source.add_argument("--download", action="store_true", help="fetch ILSVRC-2012 from Hugging Face")
    source.add_argument("--archives", type=Path, help="directory with the image-net.org tar files")
    sp.add_argument("--experiments", default="all",
                    help=f"comma-separated subset of: ensemble5, {', '.join(EXPERIMENTS)}")

    sp = sub.add_parser("report", help="print the paper's results next to ours")
    sp.add_argument("--runs", type=Path, default=Path("runs/paper_imagenet"))

    sp = sub.add_parser("download", help="ILSVRC-2012 from Hugging Face -> 256x256 image folders")
    sp.add_argument("--out", type=Path, default=Path("data/imagenet"))
    sp.add_argument("--workers", type=int)

    sp = sub.add_parser("prepare", help="ILSVRC-2012 archives -> 256x256 image folders")
    sp.add_argument("--archives", type=Path, required=True)
    sp.add_argument("--out", type=Path, default=Path("data/imagenet"))
    sp.add_argument("--workers", type=int)

    sp = sub.add_parser("stats", help="mean image and RGB PCA of the training set")
    with_config(sp)
    sp.add_argument("--max-images", type=int, help="use a random subset (default: all)")

    sp = sub.add_parser("train", help="train one network")
    with_config(sp)
    sp.add_argument("--resume", type=Path)

    sp = sub.add_parser("evaluate", help="centre and 10-patch error; several checkpoints = ensemble")
    sp.add_argument("checkpoints", nargs="+", type=Path)
    sp.add_argument("--device", default="auto")
    sp.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")

    sp = sub.add_parser("benchmark", help="training speed on this machine")
    sp.add_argument("--device", default="auto")
    sp.add_argument("--batch-size", type=int, default=128)
    sp.add_argument("--amp", action="store_true")
    sp.add_argument("--channels-last", action="store_true")

    args = p.parse_args()

    if args.cmd == "reproduce":
        from alexnet.reproduce import reproduce
        exps = ["ensemble5", *EXPERIMENTS] if args.experiments == "all" else args.experiments.split(",")
        reproduce(Path(args.config), exps, args.archives, args.download, args.set)
    elif args.cmd == "report":
        from alexnet.report import format_report
        print(format_report(args.runs))
    elif args.cmd == "download":
        from alexnet.download import download_imagenet
        download_imagenet(args.out, workers=args.workers)
    elif args.cmd == "prepare":
        from alexnet.imagenet import prepare_imagenet
        prepare_imagenet(args.archives, args.out, workers=args.workers)
    elif args.cmd == "stats":
        from alexnet.stats import compute_stats
        cfg = load_config(args.config, args.set)
        if not cfg.data.stats_file:
            raise SystemExit(f"{args.config} sets no data.stats_file to write to")
        compute_stats(Path(cfg.data.root) / cfg.data.train_dir, Path(cfg.data.stats_file),
                      size=cfg.data.resize, max_images=args.max_images, workers=cfg.data.num_workers)
    elif args.cmd == "train":
        from alexnet.trainer import train
        train(load_config(args.config, args.set), args.resume)
    elif args.cmd == "evaluate":
        from alexnet.checkpoint import load_model
        from alexnet.runtime import select_device
        from alexnet.trainer import final_eval
        device = select_device(args.device)
        loaded = [load_model(c, device, args.set) for c in args.checkpoints]
        results = final_eval([m for m, _ in loaded], loaded[0][1], device)
        print(json.dumps(results, indent=2))
    elif args.cmd == "benchmark":
        from alexnet.benchmark import benchmark
        benchmark(args.device, args.batch_size, amp=args.amp, channels_last=args.channels_last)


if __name__ == "__main__":
    main()
