"""Load language-free recommendation panels and measure binary ranking quality."""

import argparse
from dataclasses import dataclass, field
import hashlib
from pathlib import Path

import numpy as np


def _integers(value, name, ndim):
    value = np.asarray(value)
    if value.ndim != ndim or value.dtype.kind not in "iu":
        raise ValueError(f"{name} must be a {ndim}D integer array.")
    if value.size and (int(value.min()) < 0 or int(value.max()) > np.iinfo(np.int64).max):
        raise ValueError(f"{name} must contain nonnegative signed 64-bit integers.")
    return np.ascontiguousarray(value, dtype=np.int64)


def _binary(value, length):
    value = np.asarray(value)
    if (value.shape != (length,) or value.dtype.kind not in "biu"
            or np.any((value != 0) & (value != 1))):
        raise ValueError("labels must be a one-dimensional binary array aligned to candidate rows.")
    return np.ascontiguousarray(value, dtype=np.uint8)


def _readonly(value):
    view = value.view()
    view.flags.writeable = False
    return view


@dataclass(frozen=True)
class Panel:
    items: np.ndarray
    offsets: np.ndarray
    users: np.ndarray
    history: np.ndarray
    labels: np.ndarray | None = None
    groups: np.ndarray = field(init=False)
    lengths: np.ndarray = field(init=False)

    def __post_init__(self):
        items = _integers(self.items, "items", 1)
        offsets = _integers(self.offsets, "offsets", 1)
        users = _integers(self.users, "users", 1)
        history = _integers(self.history, "history", 2)
        if not len(users) or len(offsets) != len(users) + 1 or offsets[0] != 0 or offsets[-1] != len(items):
            raise ValueError("offsets must delimit every slate, starting at 0 and ending at len(items).")
        lengths = np.diff(offsets)
        if np.any(lengths <= 0) or np.any(items == 0):
            raise ValueError("Each slate must contain at least one candidate, and candidate IDs cannot be 0.")
        if history.shape[0] != len(users) or history.shape[1] == 0:
            raise ValueError("history needs one row per slate and at least one column.")
        groups = np.repeat(np.arange(len(users), dtype=np.int64), lengths)
        for name, value in (("items", items), ("offsets", offsets), ("users", users), ("history", history),
                            ("groups", groups), ("lengths", lengths)):
            object.__setattr__(self, name, _readonly(value))
        if self.labels is not None:
            object.__setattr__(self, "labels", _readonly(_binary(self.labels, len(items))))


def load_panel(path, require_labels=True):
    """Read candidate geometry and, only when requested, its FIT or VALID labels."""
    with np.load(path, allow_pickle=False) as archive:
        required = ("items", "offsets", "users", "history")
        if require_labels:
            required += ("labels",)
        missing = set(required).difference(archive.files)
        if missing:
            raise ValueError(f"{path} is missing panel arrays {', '.join(sorted(missing))}.")
        return Panel(**{name: archive[name] for name in required})


def _categories(catalog):
    primary = _integers(catalog["item_category"], "item_category", 1)
    secondary = _integers(catalog["item_subcategory"], "item_subcategory", 1)
    if len(primary) < 2 or primary.shape != secondary.shape or primary[0] or secondary[0]:
        raise ValueError("The catalog requires aligned primary and secondary IDs with an all-zero padding row.")
    limit = np.iinfo(np.int64).max
    if int(primary.max()) * (int(secondary.max()) + 1) + int(secondary.max()) > limit:
        raise ValueError("Category IDs are too large to encode parent-child pairs. Compact them first.")
    return dict(item_category=primary, item_subcategory=secondary)


def load_catalog(path):
    """Read integer item metadata indexed by item ID, with row zero reserved."""
    with np.load(path, allow_pickle=False) as archive:
        required = {"item_category", "item_subcategory"}
        if not required.issubset(archive.files):
            raise ValueError(f"{path} requires item_category and item_subcategory arrays.")
        return _categories(archive)


def validate_panel_catalog(panel, catalog):
    """Check item-index bounds before training or frozen scoring."""
    size = len(catalog["item_category"])
    if int(panel.items.max()) >= size or int(panel.history.max()) >= size:
        raise ValueError("A candidate or history item ID is outside the catalog.")


def numeric_inputs(catalog, fit):
    """Build integer model inputs, fitting the item ID vocabulary on FIT only."""
    features = _categories(catalog)
    validate_panel_catalog(fit, features)
    seen = np.union1d(np.unique(fit.items), np.unique(fit.history))
    return {**features, "seen_items": seen[seen > 0]}


def panel_sha256(panel):
    """Hash candidate order and causal input geometry, independently of label bytes."""
    digest = hashlib.sha256(b"erpr-panel-v1\0")
    for value in (panel.items, panel.offsets, panel.users, panel.history):
        digest.update(np.asarray([value.ndim, *value.shape], dtype="<i8").tobytes())
        canonical = np.ascontiguousarray(value, dtype="<i8")
        digest.update(memoryview(canonical).cast("B"))
    return digest.hexdigest()


def load_labels(path, panel):
    """Open a separate outcome archive only after predictions for its panel are frozen."""
    with np.load(path, allow_pickle=False) as archive:
        if not {"labels", "panel_sha256"}.issubset(archive.files):
            raise ValueError("A separate outcome archive requires labels and panel_sha256.")
        binding = archive["panel_sha256"]
        if binding.shape != () or binding.dtype.kind != "U" or binding.item() != panel_sha256(panel):
            raise ValueError("The outcome archive is not bound to this panel geometry.")
        return _binary(archive["labels"], len(panel.items))


class Ranking:
    """Macro metrics over slates with at least one positive and one negative candidate."""

    def __init__(self, panel, labels=None, dataset="mind"):
        if dataset != "mind":
            raise ValueError("This implementation uses the impression-level MIND metric definitions.")
        labels = panel.labels if labels is None else labels
        self.panel = panel
        self.labels = _binary(labels, len(panel.items))
        self.positive = np.add.reduceat(self.labels, panel.offsets[:-1], dtype=np.int64)
        self.mixed = (self.positive > 0) & (self.positive < panel.lengths)
        if not self.mixed.any():
            raise ValueError("Ranking requires at least one slate containing both labels.")
        self.ranks = np.arange(len(panel.items)) - panel.offsets[panel.groups] + 1

    def measure(self, scores, full=True, lists=None):
        scores = np.asarray(scores)
        panel = self.panel
        if (scores.shape != (len(panel.items),) or scores.dtype.kind not in "fiu"
                or not np.isfinite(scores).all()):
            raise ValueError("scores must contain a finite real value for each candidate.")
        keep = self.mixed
        if lists is not None:
            lists = np.asarray(lists)
            if lists.shape != keep.shape or lists.dtype.kind != "b":
                raise ValueError("lists must contain one Boolean selection per slate.")
            keep = keep & lists
        count = int(keep.sum())
        if count == 0:
            return {"mixed_lists": 0}
        descending = -scores if scores.dtype.kind == "f" else ~scores
        order = np.lexsort((descending, panel.groups))
        relevant = self.labels[order]
        discount = 1 / np.log2(self.ranks + 1)
        ideal = np.r_[0., np.cumsum(1 / np.log2(np.arange(2, 12)))]
        start = panel.offsets[:-1]
        positive = self.positive[keep]
        result = {"mixed_lists": count}
        for k in ((5, 10) if full else (10,)):
            dcg = np.add.reduceat(relevant * discount * (self.ranks <= k), start)
            result[f"ndcg{k}"] = float((dcg[keep] / ideal[np.minimum(k, positive)]).mean())
        if full:
            reciprocal = np.add.reduceat(relevant / self.ranks, start)[keep] / positive
            ascending = np.lexsort((scores, panel.groups))
            ordered_groups = panel.groups[ascending]
            ordered_scores = scores[ascending]
            changed = (ordered_groups[1:] != ordered_groups[:-1]) | (ordered_scores[1:] != ordered_scores[:-1])
            end = np.r_[0, np.flatnonzero(changed) + 1, len(scores)]
            midranks = (self.ranks[end[:-1]] + self.ranks[end[1:] - 1]) / 2
            rank_sum = np.add.reduceat(self.labels[ascending] * np.repeat(midranks, np.diff(end)), start)[keep]
            negative = panel.lengths[keep] - positive
            auc = (rank_sum - positive * (positive + 1) / 2) / (positive * negative)
            result.update(auc=float(auc.mean()), mrr=float(reciprocal.mean()))
        return result


def demo(out):
    """Generate a small synthetic catalog and reader-disjoint splits."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    names = ("catalog", "fit", "valid", "test", "test_outcomes")
    paths = {name: out / f"{name}.npz" for name in names}
    conflicts = [path for path in paths.values() if path.exists()]
    if conflicts:
        raise FileExistsError(f"Demo would overwrite {conflicts[0]}.")
    generator = np.random.default_rng(42)
    secondary = np.r_[0, np.repeat(np.arange(1, 13), 6)]
    primary = np.r_[0, (secondary[1:] - 1) // 4 + 1]
    np.savez_compressed(paths["catalog"], item_category=primary, item_subcategory=secondary)
    for split, first, count in (("fit", 0, 512), ("valid", 512, 128), ("test", 640, 128)):
        users = np.arange(first, first + count, dtype=np.int64)
        offsets = [0]
        offers, clicks, history = [], [], np.zeros((count, 12), dtype=np.int64)
        for i in range(count):
            child = generator.integers(1, 13)
            preferred = np.flatnonzero(secondary == child)
            click = generator.choice(preferred)
            past = generator.choice(preferred[preferred != click], size=generator.integers(1, 6), replace=False)
            history[i, :len(past)] = past
            others = np.setdiff1d(np.arange(1, len(secondary)), np.r_[click, past])
            candidates = generator.permutation(np.r_[click, generator.choice(others, size=11, replace=False)])
            offers.append(candidates)
            clicks.append(candidates == click)
            offsets.append(offsets[-1] + len(candidates))
        panel = Panel(np.concatenate(offers), np.asarray(offsets), users, history, np.concatenate(clicks))
        geometry = {key: getattr(panel, key) for key in ("items", "offsets", "users", "history")}
        if split == "test":
            np.savez_compressed(paths[split], **geometry)
            np.savez_compressed(paths["test_outcomes"], labels=panel.labels, panel_sha256=panel_sha256(panel))
        else:
            np.savez_compressed(paths[split], **geometry, labels=panel.labels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    example = commands.add_parser("demo", help="generate a synthetic example")
    example.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    demo(args.out)


if __name__ == "__main__":
    main()
