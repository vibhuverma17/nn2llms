"""Download ILSVRC-2012 from Hugging Face (ILSVRC/imagenet-1k) straight into the paper's
256x256 layout (Sec. 2): data/imagenet/{train,val}/<wnid>/*.JPEG.

These are the same 1,281,167 training and 50,000 validation images that image-net.org
distributes. Access is gated:
    1. accept the terms at https://huggingface.co/datasets/ILSVRC/imagenet-1k
    2. log in once:  uv run hf auth login
Shards (~0.5 GB each) are fetched one ahead, converted, then deleted, so disk use peaks
at about 40 GB of output plus two shards.
"""

from __future__ import annotations

import ast
import json
import os
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download, list_repo_files
from huggingface_hub.errors import HfHubHTTPError

from alexnet.imagenet import DONE, run_jobs, save_256

REPO = "ILSVRC/imagenet-1k"
SPLITS = {"train": ("train", 1_281_167), "val": ("validation", 50_000)}
ACCESS_HELP = (f"No access to {REPO}. Accept the terms at https://huggingface.co/datasets/{REPO} "
               "while logged in, then run `uv run hf auth login` with a read token.")


def read_classes() -> list[tuple[str, str]]:
    """(wnid, name) in label order, from the repo's classes.py, parsed rather than executed."""
    path = hf_hub_download(REPO, "classes.py", repo_type="dataset")
    for node in ast.walk(ast.parse(Path(path).read_text())):
        if isinstance(node, ast.Dict) and len(node.keys) == 1000:
            return [(ast.literal_eval(k), ast.literal_eval(v)) for k, v in zip(node.keys, node.values)]
    raise RuntimeError(f"Could not find the 1000 ILSVRC-2012 classes in {path}")


def _convert(rows: list[tuple[bytes, str, str]], out: Path, size: int, quality: int) -> int:
    for data, wnid, name in rows:
        (out / wnid).mkdir(parents=True, exist_ok=True)
        save_256(data, out / wnid / name, size, quality)
    return len(rows)


def _shard_jobs(shard: Path, out: Path, wnids: list[str], size: int, quality: int, chunk: int = 500):
    index = 0
    for batch in pq.ParquetFile(shard).iter_batches(batch_size=chunk, columns=["image", "label"]):
        rows = []
        for image, label in zip(batch.column("image").to_pylist(), batch.column("label").to_pylist()):
            name = Path(image.get("path") or f"{shard.stem}_{index}").stem + ".JPEG"
            rows.append((image["bytes"], wnids[label], name))
            index += 1
        yield _convert, (rows, out, size, quality)


def download_imagenet(out: Path, size: int = 256, quality: int = 95, workers: int | None = None) -> None:
    out = Path(out)
    if (out / DONE).exists():
        print(f"{out} is already prepared")
        return
    try:
        classes = read_classes()
        files = list_repo_files(REPO, repo_type="dataset")
    except HfHubHTTPError as e:
        raise SystemExit(f"{ACCESS_HELP}\n({e})") from e

    out.mkdir(parents=True, exist_ok=True)
    (out / "class_names.json").write_text(json.dumps(dict(classes), indent=1))
    wnids = [wnid for wnid, _ in classes]
    cache, finished = out / ".download", out / ".shards_done"
    finished.mkdir(exist_ok=True)

    def fetch(name: str) -> Path:
        return Path(hf_hub_download(REPO, name, repo_type="dataset", local_dir=cache))

    workers = workers or os.cpu_count()
    with ProcessPoolExecutor(workers) as pool, ThreadPoolExecutor(1) as fetcher:
        for split, (prefix, expected) in SPLITS.items():
            shards = sorted(f for f in files if f.startswith(f"data/{prefix}-"))
            todo = [s for s in shards if not (finished / Path(s).name).exists()]
            pending = fetcher.submit(fetch, todo[0]) if todo else None
            for i, name in enumerate(todo):
                local = pending.result()
                pending = fetcher.submit(fetch, todo[i + 1]) if i + 1 < len(todo) else None
                label = f"{split} shard {len(shards) - len(todo) + i + 1}/{len(shards)}"
                run_jobs(pool, _shard_jobs(local, out / split, wnids, size, quality), label, None, 2 * workers)
                (finished / Path(name).name).touch()
                local.unlink()
            count = sum(1 for _ in (out / split).rglob("*.JPEG"))
            print(f"{split}: {count:,} images (expected {expected:,})")
            if count != expected:
                raise SystemExit(f"{split} is incomplete; rerun the download to resume")
    (out / DONE).touch()
