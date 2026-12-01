"""Reproduce the paper end to end: data -> statistics -> every experiment -> ensemble -> report."""

from __future__ import annotations

import json
from pathlib import Path

from alexnet.checkpoint import load_model
from alexnet.config import load_config
from alexnet.download import download_imagenet
from alexnet.imagenet import prepare_imagenet
from alexnet.paper import ENSEMBLE, EXPERIMENTS
from alexnet.report import format_report
from alexnet.runtime import select_device
from alexnet.stats import compute_stats
from alexnet.trainer import final_eval, train


def reproduce(config: Path, experiments: list[str], archives: Path | None = None,
              download: bool = False, overrides: list[str] = ()) -> None:
    base = load_config(config, overrides)
    runs = Path(base.train.output_dir)

    if download:
        download_imagenet(Path(base.data.root), size=base.data.resize)
    elif archives:
        prepare_imagenet(archives, Path(base.data.root), size=base.data.resize)
    if base.data.dataset == "imagefolder" and base.data.stats_file and not Path(base.data.stats_file).exists():
        compute_stats(Path(base.data.root) / base.data.train_dir, Path(base.data.stats_file),
                      size=base.data.resize, workers=base.data.num_workers)

    names = [n for e in experiments for n in (ENSEMBLE if e == "ensemble5" else [e])]
    for name in dict.fromkeys(names):
        out = runs / name
        if (out / "results.json").exists():
            print(f"== {name}: done, skipping")
            continue
        print(f"== {name}: training -> {out}")
        train(load_config(config, [*overrides, *EXPERIMENTS[name], f"train.output_dir={out}"]))

    if "ensemble5" in experiments and not (runs / "ensemble5.json").exists():
        device = select_device(base.train.device)
        models = [load_model(runs / n / "best.pt", device)[0] for n in ENSEMBLE]
        results = final_eval(models, base, device)
        (runs / "ensemble5.json").write_text(json.dumps(results, indent=2))

    print()
    print(format_report(runs))
