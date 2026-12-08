"""Chronological KuaiRec 2.0 big-to-small panels for end-to-end Q90 experiments."""

import ast
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
BIG = "big_matrix.csv"
SMALL = "small_matrix.csv"
CATEGORIES = "item_categories.csv"
LOCAL_TIME = timezone(timedelta(hours=8))
REFERENCE_END = "2020-07-19"
FIT_END = "2020-08-08"
VALID_END = "2020-08-15"
HISTORY = 20
REFERENCES = 2048
DAY_MS = 86_400_000
LOCAL_OFFSET_MS = 8 * 3_600_000


def _time(day):
    return int(datetime.fromisoformat(day).replace(tzinfo=LOCAL_TIME).timestamp()) * 1_000


def _archive():
    candidates = (ROOT / "KuaiRec-components.zip", ROOT / "downloads" / "KuaiRec.zip",
                  ROOT / "KuaiRec.zip")
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError("The official KuaiRec 2.0 component ZIP is missing.")


def _member(archive, basename):
    names = [name for name in archive.namelist() if PurePosixPath(name).name == basename]
    if len(names) != 1:
        raise ValueError(f"Expected one KuaiRec archive entry named {basename}.")
    return names[0]


def _fingerprint(*values):
    digest = sha256()
    for value in values:
        value = np.ascontiguousarray(value)
        digest.update(str(value.shape).encode("ascii"))
        digest.update(value.dtype.str.encode("ascii"))
        digest.update(memoryview(value).cast("B"))
    return digest.hexdigest()


@dataclass
class Events:
    users: np.ndarray
    items: np.ndarray
    timestamps: np.ndarray
    labels: np.ndarray | None

    def features(self):
        return self.users, self.items, self.timestamps

    def subset(self, keep):
        labels = self.labels[keep] if self.labels is not None else None
        return Events(*(column[keep] for column in self.features()), labels)


def _read(path, basename, with_labels):
    cols = ["user_id", "video_id", "timestamp"]
    dtypes = dict(user_id=np.int32, video_id=np.int32, timestamp=np.float64)
    if with_labels:
        cols.append("watch_ratio")
        dtypes["watch_ratio"] = np.float64
    parts = {col: [] for col in cols}
    n_rows = 0
    undated = 0
    with ZipFile(path) as archive, archive.open(_member(archive, basename)) as source:
        for chunk in pd.read_csv(source, usecols=cols, dtype=dtypes, chunksize=250_000):
            raw_stamp = chunk["timestamp"].to_numpy()
            missing = np.isnan(raw_stamp)
            if np.isinf(raw_stamp).any() or (raw_stamp <= 0).any() or (basename == BIG and missing.any()):
                raise ValueError(f"{basename} has invalid Unix timestamps.")
            # The official small matrix includes undated rows. Without a timestamp, their
            # membership in a chronological TEST window cannot be established.
            stamp = np.where(missing, 0, np.rint(raw_stamp * 1_000)).astype(np.int64)
            keep = ~missing & (stamp < _time(VALID_END) if basename == BIG else stamp >= _time(VALID_END))
            u = chunk["user_id"].to_numpy()[keep]
            i = chunk["video_id"].to_numpy()[keep]
            if (u < 0).any() or (i < 0).any():
                raise ValueError(f"{basename} has negative user or video IDs.")
            parts["user_id"].append(u)
            parts["video_id"].append(i + 1)
            parts["timestamp"].append(stamp[keep])
            if with_labels:
                ratio = chunk["watch_ratio"].to_numpy()[keep]
                if not np.isfinite(ratio).all():
                    raise ValueError(f"{basename} has nonfinite retained watch ratios.")
                parts["watch_ratio"].append((ratio > 2).astype(np.uint8))
            n_rows += len(chunk)
            undated += int(missing.sum())
    if not parts["user_id"]:
        raise ValueError(f"{basename} is empty.")
    events = Events(*(np.concatenate(parts[col]) for col in cols[:3]),
                    np.concatenate(parts["watch_ratio"]) if with_labels else None)
    if not len(events.users):
        raise ValueError(f"No {basename} records satisfy the registered timestamp window.")
    return events, n_rows, undated


def _categories(path, n_items):
    with ZipFile(path) as archive, archive.open(_member(archive, CATEGORIES)) as source:
        tags = pd.read_csv(source, usecols=["video_id", "feat"])
    items = tags["video_id"].to_numpy(dtype=np.int64) + 1
    if np.any(items <= 0) or len(np.unique(items)) != len(items):
        raise ValueError("Expected distinct official video category IDs.")
    category = np.zeros(max(n_items, int(items.max()) + 1), dtype=np.int32)
    observed = [ast.literal_eval(value) for value in tags["feat"]]
    first = [values[0] if values else None for values in observed]
    lookup = {tag: idx + 1 for idx, tag in enumerate(sorted({tag for tag in first if tag is not None}))}
    category[items] = [lookup.get(tag, 0) for tag in first]
    return category


def _positive_rows(fit):
    positive = np.flatnonzero(fit.labels == 1)
    order = np.lexsort((fit.items[positive], fit.timestamps[positive], fit.users[positive]))
    positive = positive[order]
    if not len(positive):
        raise ValueError("No positive FIT history to construct.")
    users, items, timestamps = (col[positive] for col in fit.features())
    # Multiple archived copies of a positive user/video/timestamp count as one event.
    unique = np.r_[True, (users[1:] != users[:-1]) | (items[1:] != items[:-1]) |
                   (timestamps[1:] != timestamps[:-1])]
    return positive[unique]


def _reference(fit, positive, seed):
    rows = positive[fit.timestamps[positive] < _time(REFERENCE_END)]
    users, starts, counts = np.unique(fit.users[rows], return_index=True, return_counts=True)
    if len(users) < REFERENCES:
        raise ValueError(f"Only {len(users)} readers have a strong positive interaction before gate FIT.")
    rng = np.random.default_rng(seed)
    draw = np.sort(rng.choice(len(users), size=REFERENCES, replace=False))
    selected = rows[starts[draw] + rng.integers(counts[draw])]
    return users[draw], fit.items[selected]


def _history_lookup(fit, positive, last_timestamp, last_user):
    # Merge integer millisecond time and user into a searchable key without ties leaking.
    origin = int(fit.timestamps.min())
    stride = int(last_timestamp) - origin + 1
    if (int(last_user) + 1) * stride > np.iinfo(np.int64).max:
        raise ValueError("KuaiRec user/timestamp keys would overflow.")

    def key(user, timestamp):
        return user.astype(np.int64) * stride + (timestamp - origin)

    keys = key(fit.users[positive], fit.timestamps[positive])
    steps = np.arange(HISTORY, 0, -1)

    def lookup(users, starts):
        result = np.zeros((len(users), HISTORY), dtype=np.int32)
        for start in range(0, len(users), 8192):
            part = slice(start, start + 8192)
            before = np.searchsorted(keys, key(users[part], starts[part]), side="left")
            previous = positive[np.maximum(before[:, None] - steps, 0)]
            eligible = (before[:, None] >= steps) & (fit.users[previous] == users[part, None])
            result[part] = np.where(eligible, fit.items[previous], 0)
        return result

    return lookup


def _panel(events, history_lookup):
    days = (events.timestamps + LOCAL_OFFSET_MS) // DAY_MS
    order = np.lexsort((events.timestamps, events.items, days, events.users))
    users, dates, items = events.users[order], days[order], events.items[order]
    first = np.r_[True, (users[1:] != users[:-1]) | (dates[1:] != dates[:-1]) | (items[1:] != items[:-1])]
    rows = order[first]
    # Restore event order within each user/day after keeping the first exposure to each video.
    rows = rows[np.lexsort((events.items[rows], events.timestamps[rows], days[rows], events.users[rows]))]
    users, dates = events.users[rows], days[rows]
    boundaries = np.flatnonzero(np.r_[True, (users[1:] != users[:-1]) | (dates[1:] != dates[:-1])])
    owners = users[boundaries]
    starts = events.timestamps[rows[boundaries]]
    arrays = dict(items=events.items[rows], offsets=np.r_[boundaries, len(rows)],
                  users=owners, history=history_lookup(owners, starts))
    if events.labels is not None:
        arrays["labels"] = events.labels[rows]
    return arrays, rows


def _check_pair_disjoint(big, small, n_items):
    test_keys = np.unique(small.users.astype(np.int64) * n_items + small.items)
    for start in range(0, len(big.users), 250_000):
        rows = slice(start, start + 250_000)
        fit_keys = big.users[rows].astype(np.int64) * n_items + big.items[rows]
        indices = test_keys.searchsorted(fit_keys).clip(max=len(test_keys) - 1)
        if np.any(test_keys[indices] == fit_keys):
            raise ValueError("Official KuaiRec big and small matrices overlap on a retained user/video pair.")


def prepare(seed):
    path = _archive()
    print(f"KuaiRec 2.0 reading FIT/VALID and outcome-blind TEST features from {path.name}", flush=True)
    big, big_rows, _ = _read(path, BIG, with_labels=True)
    test_events, small_rows, test_undated = _read(path, SMALL, with_labels=False)
    fit = big.subset(big.timestamps < _time(FIT_END))
    fit_targets = fit.subset(fit.timestamps >= _time(REFERENCE_END))
    valid = big.subset(big.timestamps >= _time(FIT_END))
    if not (len(fit_targets.users) and len(valid.users) and
            fit.timestamps.max() < valid.timestamps.min() <= valid.timestamps.max() < test_events.timestamps.min()):
        raise ValueError("KuaiRec FIT/VALID/TEST are empty or not strictly chronological.")
    print(f"KuaiRec events reference/FIT/VALID/TEST={len(fit.users)-len(fit_targets.users):,}/"
          f"{len(fit_targets.users):,}/{len(valid.users):,}/{len(test_events.users):,}", flush=True)
    positive = _positive_rows(fit)
    ref_users, ref_items = _reference(fit, positive, seed)
    n_items = max(int(big.items.max()), int(test_events.items.max())) + 1
    _check_pair_disjoint(big, test_events, n_items)
    categories = _categories(path, n_items)
    history = _history_lookup(
        fit, positive, test_events.timestamps.max(), max(big.users.max(), test_events.users.max()),
    )
    fit_panel, _ = _panel(fit_targets, history)
    valid_panel, _ = _panel(valid, history)
    test_panel, test_rows = _panel(test_events, history)
    test_features_sha = _fingerprint(*test_events.features())
    seen = np.bincount(fit.items, minlength=len(categories)) > 0

    def open_test_labels():
        test_outcomes, _, undated = _read(path, SMALL, with_labels=True)
        if undated != test_undated or _fingerprint(*test_outcomes.features()) != test_features_sha:
            raise ValueError("KuaiRec TEST exposure rows changed after score freezing.")
        return test_outcomes.labels[test_rows]

    return dict(
        item_category=categories, item_seen_fit=seen, ref_items=ref_items, ref_users=ref_users,
        fit=fit_panel, valid=valid_panel, test=test_panel, open_test_labels=open_test_labels,
        protocol=dict(
            dataset="KuaiRec 2.0", dataset_source="https://kuairec.com/", archive=path.name,
            endpoint="Observed first watch_ratio > 2 per user/local-day/video",
            fit_source=BIG, valid_source=BIG, test_source=SMALL,
            reference_before_local_date=REFERENCE_END, fit_before_local_date=FIT_END,
            valid_before_local_date=VALID_END, timezone="UTC+08:00",
            big_total_events=big_rows, small_total_events=small_rows,
            test_events_retained=len(test_events.users),
            test_undated_rows_excluded=test_undated,
            small_dated_rows_before_validation_cutoff=small_rows - test_undated - len(test_events.users),
            retained_big_small_user_video_disjoint=True,
            valid_max_timestamp_ms=int(valid.timestamps.max()),
            test_min_timestamp_ms=int(test_events.timestamps.min()),
            test_exposure_sha256=test_features_sha,
            test_candidate_sha256=_fingerprint(test_rows, test_panel["offsets"]),
            reference_readers=len(ref_users), reference_bank_sha256=_fingerprint(ref_users, ref_items),
            features="Video identity and first official video category tag. ID 0 reserved for padding.",
            candidate_definition="Observed unique videos in a reader's local calendar day, ordered by first exposure.",
            history_definition="Latest 20 strong big FIT events strictly before the first candidate.",
            empty_history_groups={
                name: int(np.count_nonzero(~panel["history"].any(axis=1)))
                for name, panel in (("fit", fit_panel), ("valid", valid_panel), ("test", test_panel))
            },
        ),
    )
