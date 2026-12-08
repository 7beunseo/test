"""Stage the official KuaiRec fields needed by the recommendation experiment."""

from hashlib import md5
from io import BytesIO
from pathlib import Path
import shutil
from urllib.request import urlopen
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd


SOURCE = "https://zenodo.org/records/18164998/files/KuaiRec.zip"
SOURCE_MD5 = "261550d472c48eff4990fb13c0e5bcf7"
COLUMNS = ["user_id", "video_id", "timestamp", "watch_ratio"]


def acquire():
    output = Path(__file__).resolve().with_name("KuaiRec-components.zip")
    if output.is_file():
        with ZipFile(output) as archive:
            if set(archive.namelist()) == {"big_matrix.csv", "small_matrix.csv", "item_categories.csv"}:
                print(f"KuaiRec components available: {output.stat().st_size:,} bytes", flush=True)
                return
        raise ValueError("Existing KuaiRec component archive has an unexpected file list.")
    temporary = output.with_suffix(".partial")
    source = BytesIO()
    digest = md5(usedforsecurity=False)
    with urlopen(SOURCE, timeout=45) as response:
        for block in iter(lambda: response.read(2**20), b""):
            digest.update(block)
            source.write(block)
    if digest.hexdigest() != SOURCE_MD5:
        raise ValueError("Official KuaiRec source digest does not match Zenodo metadata.")
    print(f"Verified the {source.tell():,}-byte official KuaiRec archive.", flush=True)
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
    acquire()
