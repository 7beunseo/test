"""Stage the official KuaiRec fields needed by the recommendation experiment."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import md5
from pathlib import Path
import shutil
from urllib.request import Request, urlopen
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd


SOURCE = "https://zenodo.org/records/18164998/files/KuaiRec.zip"
SOURCE_MD5 = "261550d472c48eff4990fb13c0e5bcf7"
SOURCE_SIZE = 431_964_858
COLUMNS = ["user_id", "video_id", "timestamp", "watch_ratio"]


def verify(source):
    digest = md5(usedforsecurity=False)
    with source.open("rb") as file:
        for block in iter(lambda: file.read(2**20), b""):
            digest.update(block)
    if digest.hexdigest() != SOURCE_MD5:
        raise ValueError("Official KuaiRec source digest does not match Zenodo metadata.")


def download(source):
    if source.is_file():
        verify(source)
        return
    temporary = source.with_suffix(".ranges")
    with temporary.open("wb") as file:
        file.truncate(SOURCE_SIZE)

    def chunk(bounds):
        start, stop = bounds
        for attempt in range(3):
            try:
                request = Request(SOURCE, headers={"Range": f"bytes={start}-{stop - 1}"})
                with urlopen(request, timeout=50) as response, temporary.open("r+b", buffering=0) as file:
                    expected = f"bytes {start}-{stop - 1}/{SOURCE_SIZE}"
                    if response.status != 206 or response.headers.get("Content-Range") != expected:
                        raise ValueError("Official server returned an unexpected byte range.")
                    file.seek(start)
                    remaining = stop - start
                    while remaining:
                        piece = response.read(min(2**20, remaining))
                        if not piece:
                            raise OSError("KuaiRec range response ended early.")
                        file.write(piece)
                        remaining -= len(piece)
                print(f"Verified byte range received: {start:,}–{stop - 1:,}", flush=True)
                return
            except OSError:
                if attempt == 2:
                    raise

    size = 16 * 2**20
    ranges = [(start, min(start + size, SOURCE_SIZE)) for start in range(0, SOURCE_SIZE, size)]
    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(chunk, ranges))
        verify(temporary)
        temporary.replace(source)
    finally:
        if temporary.exists():
            temporary.unlink()
    print(f"Verified the {source.stat().st_size:,}-byte official KuaiRec archive.", flush=True)


def acquire(full_only):
    output = Path(__file__).resolve().with_name("KuaiRec-components.zip")
    if output.is_file() and not full_only:
        with ZipFile(output) as archive:
            if set(archive.namelist()) == {"big_matrix.csv", "small_matrix.csv", "item_categories.csv"}:
                print(f"KuaiRec components available: {output.stat().st_size:,} bytes", flush=True)
                return
        raise ValueError("Existing KuaiRec component archive has an unexpected file list.")
    temporary = output.with_suffix(".partial")
    source = output.with_name("KuaiRec.zip")
    download(source)
    if full_only:
        return
    try:
        with ZipFile(source) as full, ZipFile(temporary, mode="w", compression=ZIP_DEFLATED) as compact:
            by_name = {Path(name).name: name for name in full.namelist()}
            for name in ("big_matrix.csv", "small_matrix.csv"):
                count = 0
                with full.open(by_name[name]) as raw, compact.open(name, mode="w", force_zip64=True) as target:
                    for chunk in pd.read_csv(raw, usecols=COLUMNS, dtype=str, chunksize=250_000):
                        target.write(chunk.to_csv(index=False, header=count == 0).encode("utf-8"))
                        count += len(chunk)
                print(f"{name}: {count:,} rows", flush=True)
            with full.open(by_name["item_categories.csv"]) as raw, compact.open("item_categories.csv", "w") as target:
                shutil.copyfileobj(raw, target)
        temporary.replace(output)
    finally:
        if temporary.exists():
            temporary.unlink()
    print(f"KuaiRec staged: {output.stat().st_size:,} bytes", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-only", action="store_true")
    acquire(parser.parse_args().full_only)
