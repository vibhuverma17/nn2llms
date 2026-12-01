"""Turn the official ILSVRC-2012 archives into the paper's 256x256 training data (Sec. 2).

Every image is rescaled so its shorter side is 256 and the central 256x256 patch is kept,
exactly as the paper does.

Expected in the archive directory (from image-net.org, after accepting its terms):
    ILSVRC2012_img_train.tar         138 GB, 1,281,167 images
    ILSVRC2012_img_val.tar           6.3 GB, 50,000 images
    ILSVRC2012_devkit_t12.tar.gz     validation labels and class names
"""

from __future__ import annotations

import io
import json
import os
import tarfile
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

from PIL import Image
from scipy.io import loadmat

TRAIN_TAR = "ILSVRC2012_img_train.tar"
VAL_TAR = "ILSVRC2012_img_val.tar"
DEVKIT = "ILSVRC2012_devkit_t12.tar.gz"
DONE = ".done"


def read_devkit(path: Path) -> tuple[list[str], dict[str, str]]:
    with tarfile.open(path) as tar:
        meta = tar.extractfile("ILSVRC2012_devkit_t12/data/meta.mat").read()
        truth = tar.extractfile("ILSVRC2012_devkit_t12/data/ILSVRC2012_validation_ground_truth.txt").read()
    synsets = [s for s in loadmat(io.BytesIO(meta), squeeze_me=True)["synsets"] if int(s["num_children"]) == 0]
    id_to_wnid = {int(s["ILSVRC2012_ID"]): str(s["WNID"]) for s in synsets}
    names = {str(s["WNID"]): str(s["words"]) for s in synsets}
    return [id_to_wnid[int(i)] for i in truth.split()], names


def save_256(data: bytes, dst: Path, size: int, quality: int) -> None:
    img = Image.open(io.BytesIO(data)).convert("RGB")
    scale = size / min(img.size)
    w, h = max(size, round(img.width * scale)), max(size, round(img.height * scale))
    img = img.resize((w, h), Image.BICUBIC)
    left, top = (w - size) // 2, (h - size) // 2
    img.crop((left, top, left + size, top + size)).save(dst, "JPEG", quality=quality)


def _process_class(wnid: str, tar_bytes: bytes, out: Path, size: int, quality: int) -> int:
    dst = out / wnid
    dst.mkdir(parents=True, exist_ok=True)
    count = 0
    with tarfile.open(fileobj=io.BytesIO(tar_bytes)) as tar:
        for member in tar:
            if member.isfile():
                save_256(tar.extractfile(member).read(), dst / member.name, size, quality)
                count += 1
    (dst / DONE).touch()
    return count


def _process_val(items: list[tuple[str, str, bytes]], out: Path, size: int, quality: int) -> int:
    for name, wnid, data in items:
        (out / wnid).mkdir(parents=True, exist_ok=True)
        save_256(data, out / wnid / name, size, quality)
    return len(items)


def _train_jobs(archive: Path, out: Path, size: int, quality: int):
    with tarfile.open(archive, "r|") as tar:
        for member in tar:
            wnid = Path(member.name).stem
            if (out / wnid / DONE).exists():
                continue
            yield _process_class, (wnid, tar.extractfile(member).read(), out, size, quality)


def _val_jobs(archive: Path, out: Path, labels: list[str], size: int, quality: int, chunk: int = 500):
    items = []
    with tarfile.open(archive, "r|") as tar:
        for member in tar:
            if not member.isfile():
                continue
            index = int(Path(member.name).stem.split("_")[-1]) - 1  # ILSVRC2012_val_00000001
            items.append((Path(member.name).name, labels[index], tar.extractfile(member).read()))
            if len(items) == chunk:
                yield _process_val, (items, out, size, quality)
                items = []
    if items:
        yield _process_val, (items, out, size, quality)


def run_jobs(pool: ProcessPoolExecutor, jobs, label: str, expected: int | None, max_pending: int) -> int:
    pending, done = set(), 0
    for fn, args in jobs:
        pending.add(pool.submit(fn, *args))
        if len(pending) >= max_pending:
            finished, pending = wait(pending, return_when=FIRST_COMPLETED)
            done += sum(f.result() for f in finished)
            print(f"\r{label}: {done:,} images", end="", flush=True)
    done += sum(f.result() for f in pending)
    note = f" (expected {expected:,} on a fresh run)" if expected else ""
    print(f"\r{label}: {done:,} images written{note}")
    return done


def prepare_imagenet(archives: Path, out: Path, size: int = 256, quality: int = 95,
                     workers: int | None = None) -> None:
    archives, out = Path(archives), Path(out)
    if (out / DONE).exists():
        print(f"{out} is already prepared")
        return
    for name in (TRAIN_TAR, VAL_TAR, DEVKIT):
        if not (archives / name).is_file():
            raise FileNotFoundError(f"{archives / name} is missing; download it from https://image-net.org")
    labels, names = read_devkit(archives / DEVKIT)
    out.mkdir(parents=True, exist_ok=True)
    (out / "class_names.json").write_text(json.dumps(names, indent=1))

    workers = workers or os.cpu_count()
    limit = 2 * workers
    with ProcessPoolExecutor(workers) as pool:
        run_jobs(pool, _train_jobs(archives / TRAIN_TAR, out / "train", size, quality), "train", 1_281_167, limit)
        if not (out / "val" / DONE).exists():
            run_jobs(pool, _val_jobs(archives / VAL_TAR, out / "val", labels, size, quality), "val", 50_000, limit)
            (out / "val" / DONE).touch()
    (out / DONE).touch()
