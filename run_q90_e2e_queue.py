"""Run joint-training experiments with at most one GPU worker per dataset."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "q90_e2e_results"


def run_dataset(dataset, seed, max_pairs, dual_selection=False):
    logs = RESULTS / dataset / f"seed_{seed}"
    logs.mkdir(parents=True, exist_ok=True)
    if dataset == "kuairec":
        from q90_gate_kuairec import _archive
        deadline = time.monotonic() + 1800
        while True:
            try:
                _archive()
                break
            except FileNotFoundError:
                if time.monotonic() >= deadline:
                    print("KuaiRec acquisition did not finish within 30 minutes.", flush=True)
                    return 1
                time.sleep(10)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    stages = ("primary", "comparators", "ablation")
    if dataset == "mind":
        stages += ("naml_control", "naml_ablation")
    else:
        stages += ("din_control",)
    if dual_selection:
        stages = ("dual_selection", "comparators")
    for stage in stages:
        if (logs / stage / "RESULT.json").is_file():
            continue
        if stage == "comparators":
            deadline = time.monotonic() + 300
            while not (ROOT / "q90_e2e_comparators.py").is_file() and time.monotonic() < deadline:
                time.sleep(5)
        cmd = [sys.executable, "-u", "-B", "-X", "utf8", str(ROOT / "train_q90_e2e.py"),
               dataset, "--stage", stage, "--seed", str(seed), "--max-pairs", str(max_pairs)]
        with (logs / f"{stage}.log").open("a", encoding="utf-8") as log:
            with subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT) as process:
                print(f"{dataset} {stage} pid={process.pid}", flush=True)
                code = process.wait()
        print(f"{dataset} {stage} exit={code}", flush=True)
        if code:
            return code
    return 0


def run_seeds(dataset, seeds, max_pairs, dual_selection, wait_din):
    if dataset == "kuairec" and wait_din:
        diagnostic = RESULTS / "kuairec" / "seed_20261208" / "din_control" / "DIAGNOSIS.json"
        deadline = time.monotonic() + 600
        while not diagnostic.is_file():
            if time.monotonic() >= deadline:
                print("The DIN fixed-checkpoint diagnostic is still pending.", flush=True)
                return 1
            time.sleep(5)
    for seed in seeds:
        code = run_dataset(dataset, seed, max_pairs, dual_selection)
        if code:
            return code
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--additional-seed", type=int, action="append", default=[])
    parser.add_argument("--max-pairs", type=int, default=60000)
    parser.add_argument("--dataset", choices=("mind", "kuairec"), action="append")
    parser.add_argument("--dual-selection", action="store_true")
    parser.add_argument("--wait-din-diagnosis", action="store_true")
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=2) as pool:
        datasets = tuple(dict.fromkeys(args.dataset or ("mind", "kuairec")))
        seeds = tuple(dict.fromkeys((args.seed, *args.additional_seed)))
        jobs = [pool.submit(run_seeds, name, seeds, args.max_pairs, args.dual_selection, args.wait_din_diagnosis)
                for name in datasets]
        raise SystemExit(int(any(code != 0 for code in [job.result() for job in jobs])))
