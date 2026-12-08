"""Prepare the end-to-end experiment from official unzipped MIND-small files."""

from array import array
from collections import Counter
from datetime import datetime
from hashlib import sha256
import os
from pathlib import Path
import re

import numpy as np


REFERENCE_SIZE = 2048
REFERENCE_SEED = 26112101
HISTORY = 20
TITLE_LEN = 32
ABSTRACT_LEN = 128
VOCAB_LIMIT = 50_000
TOKEN = re.compile(r"[^\W_]+(?:['’\-][^\W_]+)*")


def source(name):
    path = os.environ.get(name)
    if not path or any(not (Path(path) / file).is_file() for file in ("news.tsv", "behaviors.tsv")):
        raise ValueError(f"Set {name} to an unzipped MIND-small split containing news.tsv and behaviors.tsv.")
    return Path(path)


def articles(paths):
    news = {}
    for folder in paths:
        with (folder / "news.tsv").open(encoding="utf-8-sig") as stream:
            for row in stream:
                item, category, subcategory, title, abstract, *_ = row.rstrip("\r\n").split("\t")
                if item not in news:
                    news[item] = (category, subcategory, title, abstract)
    ids = {item: index for index, item in enumerate(sorted(news), 1)}
    return [("", "", "", "")] + [news[item] for item in ids], ids


def read_panel(folder, item_ids, user_ids, with_labels):
    rows = array("i")
    offsets = array("q", [0])
    origins = array("q")
    histories = array("i")
    users = array("i")
    timestamps = array("q")
    labels = array("b") if with_labels else None
    with (folder / "behaviors.tsv").open(encoding="utf-8-sig") as stream:
        for line in stream:
            origin, reader, stamp, h, slate = line.rstrip("\r\n").split("\t")
            candidates = slate.split()
            if not candidates:
                continue
            recent = [item_ids[item] for item in h.split()[-HISTORY:]]
            histories.extend(recent)
            histories.extend([0] * (HISTORY - len(recent)))
            users.append(user_ids.setdefault(reader, len(user_ids) + 1))
            date = datetime.strptime(stamp, "%m/%d/%Y %I:%M:%S %p")
            timestamps.append((date - datetime(1970, 1, 1)).days * 86_400
                              + date.hour * 3600 + date.minute * 60 + date.second)
            origins.append(int(origin))
            for record in candidates:
                item, sep, label = record.rpartition("-")
                if not sep:
                    raise ValueError("Expected labeled official MIND-small impression entries.")
                rows.append(item_ids[item])
                if with_labels:
                    if label not in ("0", "1"):
                        raise ValueError("An impression outcome is not binary.")
                    labels.append(int(label))
            offsets.append(len(rows))
    panel = {"items": np.asarray(rows), "offsets": np.asarray(offsets), "users": np.asarray(users),
             "history": np.asarray(histories).reshape(-1, HISTORY), "origin": np.asarray(origins),
             "time": np.asarray(timestamps)}
    if with_labels:
        panel["labels"] = np.asarray(labels)
    return panel


def subset(panel, mask):
    origins = np.flatnonzero(mask)
    lengths = np.diff(panel["offsets"])[origins]
    offsets = np.r_[0, np.cumsum(lengths, dtype=np.int64)]
    indexes = np.arange(offsets[-1]) + np.repeat(panel["offsets"][origins] - offsets[:-1], lengths)
    return {key: panel[key][indexes if key in ("items", "labels") else origins]
            for key in panel if key != "offsets"} | {"offsets": offsets}


def bank(early):
    positive = np.flatnonzero(early["labels"] == 1)
    impression = np.searchsorted(early["offsets"][1:], positive, side="right")
    users = early["users"][impression]
    order = np.argsort(users, kind="stable")
    readers, first, counts = np.unique(users[order], return_index=True, return_counts=True)
    if len(readers) < REFERENCE_SIZE:
        raise ValueError(f"Early MIND-small FIT has {len(readers)} clicking readers; {REFERENCE_SIZE} are required.")
    rng = np.random.default_rng(REFERENCE_SEED)
    chosen = np.sort(rng.choice(len(readers), REFERENCE_SIZE, replace=False))
    clicks = positive[order[first[chosen] + rng.integers(counts[chosen])]]
    return np.asarray(early["items"][clicks], dtype=np.int64), np.asarray(readers[chosen], dtype=np.int64)


def feature_arrays(news, observed):
    fit_news = [news[item] for item in sorted(set(observed) - {0})]
    counts = Counter(word for _, _, title, body in fit_news
                     for text in (title, body) for word in TOKEN.findall(text.casefold()))
    vocab = {token: idx for idx, (token, _) in enumerate(
        sorted(counts.items(), key=lambda row: (-row[1], row[0]))[:VOCAB_LIMIT - 2], 2
    )}
    categories = {label: idx for idx, label in enumerate(sorted({row[0] for row in fit_news} - {""}), 2)}
    subcategories = {label: idx for idx, label in enumerate(sorted({row[1] for row in fit_news} - {""}), 2)}
    tokens = np.zeros((len(news), TITLE_LEN), dtype=np.int32)
    abstracts = np.zeros((len(news), ABSTRACT_LEN), dtype=np.int32)
    cats = np.zeros(len(news), dtype=np.int32)
    subs = np.zeros(len(news), dtype=np.int32)
    for item, (category, subcategory, title, body) in enumerate(news[1:], 1):
        for text, dest in ((title, tokens[item]), (body, abstracts[item])):
            words = TOKEN.findall(text.casefold())[:len(dest)]
            dest[:len(words)] = [vocab.get(word, 1) for word in words]
        cats[item] = categories.get(category, 1)
        subs[item] = subcategories.get(subcategory, 1)
    return dict(item_tokens=tokens, item_abstract=abstracts, item_category=cats, item_subcategory=subs)


def geometry_digest(panel):
    digest = sha256()
    for key in ("items", "offsets", "users", "history", "origin", "time"):
        values = np.asarray(panel[key], dtype="<i8")
        digest.update(np.asarray(values.shape, dtype="<i8").tobytes())
        digest.update(memoryview(values).cast("B"))
    return digest.hexdigest()


def prepare(seed):
    train_dir, dev_dir = source("MIND_TRAIN_DIR"), source("MIND_DEV_DIR")
    news, item_ids = articles((train_dir, dev_dir))
    users = {}
    train = read_panel(train_dir, item_ids, users, with_labels=True)
    split_index = len(train["time"]) * 4 // 5
    valid_start = int(np.partition(train["time"], split_index)[split_index])
    fit_all = subset(train, train["time"] < valid_start)
    valid = subset(train, train["time"] >= valid_start)
    fit_index = len(fit_all["time"]) // 4
    cut = int(np.partition(fit_all["time"], fit_index)[fit_index])
    early = subset(fit_all, fit_all["time"] <= cut)
    fit = subset(fit_all, fit_all["time"] > cut)
    test = read_panel(dev_dir, item_ids, users, with_labels=False)
    if not cut < fit["time"].min() <= fit["time"].max() < valid["time"].min() <= valid["time"].max() < test["time"].min():
        raise ValueError("Expected disjoint early FIT, training, VALID and research TEST times.")
    ref_items, ref_users = bank(early)
    observed = np.union1d(np.unique(fit_all["items"]), np.unique(fit_all["history"]))
    fields = feature_arrays(news, observed)
    test_hash = geometry_digest(test)

    def open_test_labels():
        labeled = read_panel(dev_dir, item_ids, users, with_labels=True)
        if geometry_digest(labeled) != test_hash:
            raise ValueError("Research TEST impression geometry changed after scoring.")
        return labeled["labels"]

    return dict(
        fit=fit, valid=valid, test=test, **fields, ref_items=ref_items, ref_users=ref_users,
        open_test_labels=open_test_labels,
        protocol=dict(
            dataset="MIND-small", task="click", pretrained_weights=False, seed=seed,
            reference_size=REFERENCE_SIZE, reference_seed=REFERENCE_SEED,
            reference_cutoff_timestamp=cut, valid_start_timestamp=valid_start,
            reference_source="one observed click per distinct reader in the earliest quarter of FIT",
            fit_source="approximate 80/20 time split of official train at a full timestamp boundary; "
                       "only the FIT interval after the reference cutoff supplies training pairs",
            history="latest 20 official pre-impression clicked items, with right padding",
            item_fields="title and abstract word IDs and the category and subcategory IDs learned only on FIT items",
            test_scope="labeled official DEV used as research TEST",
            test_candidate_sha256=test_hash, test_used_for_selection=False,
        ),
    )
