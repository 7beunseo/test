"""MIND-small inputs for training the recommender and Q90 gate from scratch."""

import hashlib
import json
from pathlib import Path

import numpy as np


RESEARCH = Path(__file__).resolve().parents[1]
WORK = RESEARCH.parent / "local_workspace"
PREPARED = WORK / "cbm_mind_small_20261113_v1/prepared"
FIELDS = WORK / "official_news_baselines_20261115_v1/prepared"
GROUND = RESEARCH / "mnl_candidate_comparison_graph_20261201/pilot/mnl_mind/RESULT.json"
REF_SEED = 26112101
N_REF = 2048
HISTORY = 20


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load(path, digest=None):
    if digest is not None:
        actual = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                actual.update(block)
        if actual.hexdigest() != digest:
            raise ValueError(f"Source checksum changed: {path}")
    return np.load(path, allow_pickle=False, mmap_mode="r")


def source_receipts(folder, key):
    return {Path(name).name: sha for name, sha in read(folder / "COMPLETE.json")[key].items()}


def references(a, fit):
    fit_times = a["timestamps"][fit]
    cutoff = int(np.sort(fit_times)[len(fit) // 4])
    positives = a["positive_origins"]
    if not np.isin(positives, fit).all():
        raise ValueError("MIND reference clicks must originate in FIT.")
    eligible = a["timestamps"][positives] <= cutoff
    items = a["positive_items"][eligible]
    pool_users = a["users"][positives[eligible]]
    order = np.argsort(pool_users, kind="stable")
    readers, first, count = np.unique(pool_users[order], return_index=True, return_counts=True)
    if len(readers) < N_REF:
        raise ValueError("MIND reference period contains too few eligible readers.")
    rng = np.random.default_rng(REF_SEED)
    sampled = np.sort(rng.choice(len(readers), size=N_REF, replace=False))
    draws = order[first[sampled] + rng.integers(count[sampled])]
    return np.asarray(items[draws], dtype=np.int64), readers[sampled], fit[fit_times > cutoff], cutoff


def geometry(a, origins, include_labels):
    length = np.diff(a["offsets"])[origins]
    offsets = np.r_[0, np.cumsum(length, dtype=np.int64)]
    slots = np.arange(offsets[-1], dtype=np.int64)
    slots += np.repeat(a["offsets"][origins] - offsets[:-1], length)
    hist = a["matured"][origins]
    n_history = np.count_nonzero(hist, axis=1)
    if np.any((hist > 0) != (np.arange(hist.shape[1]) < n_history[:, None])):
        raise ValueError("Expected contiguous oldest-to-newest MIND history with right padding.")
    last = np.maximum(n_history - HISTORY, 0)[:, None] + np.arange(HISTORY)
    recent = np.take_along_axis(hist, last, axis=1)
    panel = dict(items=np.asarray(a["items"][slots], dtype=np.int64), offsets=offsets,
                 history=np.asarray(recent, dtype=np.int64), users=a["users"][origins])
    if include_labels:
        panel["labels"] = np.asarray(a["train_labels"][slots], dtype=np.int8)
    return panel


def open_labels(origins, offsets):
    receipt = Path(read(GROUND)["base_test_receipt"])
    meta = read(receipt)
    if meta["dataset"] != "mind" or meta["split"] != "test" or meta["test_used_for_selection"]:
        raise ValueError("Invalid MIND TEST label provenance.")
    np.testing.assert_array_equal(load(receipt.with_name("origins.npy")), origins)
    np.testing.assert_array_equal(load(receipt.with_name("offsets.npy")), offsets)
    [(path, digest)] = [(Path(p), d) for p, d in meta["label_sha256"].items() if Path(p).name == "labels.npy"]
    labels = load(path, digest)
    if labels.shape != (offsets[-1],):
        raise ValueError("MIND label source has different candidate geometry.")
    return np.asarray(labels, dtype=np.int8)


def prepare(seed):
    hashes = source_receipts(PREPARED, "hashes")
    a = {name: load(PREPARED / f"{name}.npy", hashes[f"{name}.npy"]) for name in (
        "items", "offsets", "users", "timestamps", "matured", "train_labels", "positive_origins",
        "positive_items", "train_origins", "valid_origins", "test_origins", "titles")}
    fit, valid, test = (a[name] for name in ("train_origins", "valid_origins", "test_origins"))
    ref_items, ref_users, fit, cutoff = references(a, fit)
    times = a["timestamps"]
    if not cutoff < times[fit].min() <= times[fit].max() < times[valid].min() <= times[valid].max() < times[test].min():
        raise ValueError("MIND reference, training, VALID and TEST times overlap.")
    train_split = read(PREPARED / "COMPLETE.json")["splits"]["train"]
    valid_train_end = train_split["candidate_start"] + train_split["candidates"]
    if valid_train_end != len(a["train_labels"]) or a["offsets"][test].min() < valid_train_end:
        raise ValueError("Unexpected MIND outcome split geometry.")
    panels = {name: geometry(a, rows, name != "test")
              for name, rows in (("fit", fit), ("valid", valid), ("test", test))}
    metadata = read(FIELDS / "COMPLETE.json")
    if not metadata["category_vocab_fit_only"]:
        raise ValueError("The MIND category information exceeded the FIT vocabulary.")
    field_hash = {Path(name).name: sha for name, sha in metadata["generated_sha256"].items()}
    item_fields = {
        "item_tokens": np.asarray(a["titles"], dtype=np.int32),
        "item_abstract": np.asarray(load(FIELDS / "abstract.npy", field_hash["abstract.npy"]), dtype=np.int32),
        "item_category": np.asarray(load(FIELDS / "category.npy", field_hash["category.npy"])[:, 0], dtype=np.int32),
        "item_subcategory": np.asarray(load(FIELDS / "subcategory.npy", field_hash["subcategory.npy"])[:, 0], dtype=np.int32),
    }
    n_items = len(a["titles"])
    if not all(len(field) == n_items and np.all(field[0] == 0) for field in item_fields.values()):
        raise ValueError("MIND article fields are not aligned to the prepared candidate IDs.")
    if max(item_fields[name].max() for name in ("item_tokens", "item_abstract")) >= metadata["vocab_size"]:
        raise ValueError("MIND article token outside the matching FIT vocabulary.")
    return dict(
        **panels, **item_fields, ref_items=ref_items, ref_users=ref_users,
        open_test_labels=lambda: open_labels(test, panels["test"]["offsets"]),
        protocol=dict(
            dataset="MIND-small", task="click", pretrained_weights=False, seed=seed,
            reference_size=N_REF, reference_seed=REF_SEED, reference_cutoff_timestamp=cutoff,
            reference_source="one observed click per distinct reader in early FIT",
            fit_source="original FIT impressions strictly after the early FIT reference cutoff",
            history="most recent 20 entries in the existing as-of MIND history",
            item_fields="titles and abstracts encoded with the FIT-only word vocabulary, FIT-only category and subcategory",
            test_scope="previously inspected official DEV used as research TEST",
            test_used_for_selection=False,
        ),
    )
