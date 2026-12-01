"""ResNet CIFAR-10 replication (He et al., 2015): one entry point for every step.

    uv run python run.py reproduce --smoke                    # pipeline check on fake data, ~1 min
    uv run python run.py reproduce --experiments fig1         # plain-20 vs plain-56 (Fig. 1)
    uv run python run.py reproduce --experiments fig6         # 9 nets: plain/ResNet 20-56 + ResNet-110
    uv run python run.py reproduce --experiments all          # + ResNet-110 x5, ResNet-1202, plain-110
    uv run python run.py train resnet56 --set train.amp=true  # one network
    uv run python run.py report                               # paper vs ours, every result and claim
    uv run python run.py plot                                 # redraw Figs. 1, 6, 7 into runs/figures
    uv run python run.py benchmark                            # time per network on this machine
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from resnet.paper import EXPERIMENTS, GROUPS

SMOKE = ["data.fake=true", "train.iterations=60", "train.eval_every=20", "train.output_dir=runs/smoke"]


def expand(spec: str) -> list[str]:
    names = [n for part in spec.split(",") for n in GROUPS.get(part, [part])]
    unknown = [n for n in names if n not in EXPERIMENTS]
    if unknown:
        raise SystemExit(f"Unknown experiment(s) {unknown}. Groups: {list(GROUPS)}; runs: {list(EXPERIMENTS)}")
    return list(dict.fromkeys(names))


def benchmark(depths: list[int], amp: bool, steps: int = 30) -> None:
    import torch
    import torch.nn.functional as F

    from resnet.model import CifarNet
    from resnet.train import autocast, select_device

    device = select_device("auto")
    sync = torch.mps.synchronize if device.type == "mps" else (torch.cuda.synchronize if device.type == "cuda" else lambda: None)
    x = torch.randn(128, 3, 32, 32, device=device)
    y = torch.randint(0, 10, (128,), device=device)
    hours = {}
    for depth in depths:
        model = CifarNet(depth).to(device)
        opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
        for i in range(steps + 5):
            if i == 5:
                sync()
                start = time.perf_counter()
            with autocast(device, amp):
                loss = F.cross_entropy(model(x).float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sync()
        per_iter = (time.perf_counter() - start) / steps
        hours[depth] = per_iter * 64_000 / 3600
        print(f"depth {depth:4d}: {1 / per_iter:6.1f} it/s -> one 64k-iteration run ~{hours[depth]:.1f} h")
    for group, names in GROUPS.items():
        needed = [int("".join(c for c in n.split("_")[0] if c.isdigit())) for n in names]
        if all(d in hours for d in needed):
            print(f"group {group}: ~{sum(hours[d] for d in needed):.1f} h")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("reproduce", help="train a group of experiments, then plot and report")
    sp.add_argument("--experiments", default="fig1", help=f"groups {list(GROUPS)} or run names, comma-separated")
    sp.add_argument("--smoke", action="store_true", help="fake data, 60 iterations, into runs/smoke")
    sp.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")

    sp = sub.add_parser("train", help="train one network")
    sp.add_argument("name", choices=list(EXPERIMENTS))
    sp.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")

    for name in ("report", "plot"):
        sp = sub.add_parser(name)
        sp.add_argument("--runs", type=Path, default=Path("runs"))

    sp = sub.add_parser("benchmark", help="iterations per second for each depth")
    sp.add_argument("--depths", type=int, nargs="+", default=[20, 32, 44, 56, 110])
    sp.add_argument("--amp", action="store_true")

    args = p.parse_args()
    if args.cmd in ("reproduce", "train"):
        from resnet.config import make_config
        from resnet.train import train

        extra = [*(SMOKE if getattr(args, "smoke", False) else []), *args.set]
        names = expand(args.experiments) if args.cmd == "reproduce" else [args.name]
        for name in names:
            cfg = make_config([*EXPERIMENTS[name], *extra])
            if (Path(cfg.train.output_dir) / name / "results.json").exists():
                print(f"== {name}: done, skipping")
                continue
            print(f"== {name}")
            train(cfg, name)
        if args.cmd == "reproduce":
            from resnet.plot import plot_all
            from resnet.report import format_report

            runs = Path(cfg.train.output_dir)
            for path in plot_all(runs):
                print(f"figure: {path}")
            print()
            print(format_report(runs))
    elif args.cmd == "report":
        from resnet.report import format_report
        print(format_report(args.runs))
    elif args.cmd == "plot":
        from resnet.plot import plot_all
        for path in plot_all(args.runs):
            print(path)
    elif args.cmd == "benchmark":
        benchmark(args.depths, args.amp)


if __name__ == "__main__":
    main()
