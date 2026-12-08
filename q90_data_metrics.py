"""Candidate panels and ranking metrics shared across Q90 experiments."""

import json

import numpy as np
from sklearn.metrics import roc_auc_score


class Panel:
    def __init__(self, arrays, has_labels):
        self.items = np.asarray(arrays["items"])
        self.base = np.asarray(arrays["base"], dtype=np.float32)
        self.offsets = np.asarray(arrays["offsets"])
        self.lengths = np.diff(self.offsets)
        if self.offsets[0] != 0 or self.offsets[-1] != len(self.items) or np.any(self.lengths < 1):
            raise ValueError("Invalid candidate-list offsets.")
        self.groups = np.repeat(np.arange(len(self.lengths)), self.lengths)
        self.history = np.asarray(arrays["history"])
        self.weights = arrays.get("weights")
        self.users = arrays.get("users")
        self.labels = np.asarray(arrays["labels"]) if has_labels else None
        if self.base.shape != self.items.shape or not np.isfinite(self.base).all():
            raise ValueError("Backbone scores must be finite and aligned to candidates.")
        if self.history.ndim != 2 or len(self.history) != len(self.lengths):
            raise ValueError("Each ranking list must have one padded history.")
        if self.weights is not None and (self.weights.shape != self.history.shape
                                         or not np.isfinite(self.weights).all()
                                         or np.any(self.weights < 0)):
            raise ValueError("History weights must be finite, nonnegative and aligned.")

    def pair_sampler(self):
        negative = np.flatnonzero(self.labels == 0)
        counts = np.bincount(self.groups[negative], minlength=len(self.lengths))
        starts = np.cumsum(counts) - counts
        positive = np.flatnonzero((self.labels == 1) & (counts[self.groups] > 0))
        if not len(positive):
            raise ValueError("FIT contains no lists with both outcomes.")

        def sample(rng, limit):
            chosen = rng.permutation(positive)[:limit]
            users = self.groups[chosen]
            return chosen, negative[starts[users] + rng.integers(counts[users])]

        return sample


class Ranking:
    def __init__(self, panel, labels, dataset):
        self.panel = panel
        self.labels = np.asarray(labels, dtype=np.int64)
        self.dataset = dataset
        if len(self.labels) != len(panel.items) or not np.isin(self.labels, (0, 1)).all():
            raise ValueError("Ranking labels must match the frozen binary candidate roster.")
        self.positive = np.add.reduceat(self.labels, panel.offsets[:-1])
        self.mixed = (self.positive > 0) & (self.positive < panel.lengths)
        if not self.mixed.any():
            raise ValueError("Ranking requires lists with both outcomes.")
        self.ranks = np.arange(len(self.labels)) - np.repeat(panel.offsets[:-1], panel.lengths) + 1

    def measure(self, scores, full=False, lists=None):
        panel = self.panel
        order = np.lexsort((-scores, panel.groups))
        relevant = self.labels[order]
        discounts = 1 / np.log2(self.ranks + 1)
        ideal = np.r_[0., np.cumsum(1 / np.log2(np.arange(2, 12)))]
        at_start = panel.offsets[:-1]
        keep = self.mixed if lists is None else self.mixed & lists
        count = int(keep.sum())
        if not count:
            return {"mixed_lists": 0}
        result = {"mixed_lists": count}
        for k in ((5, 10) if full else (10,)):
            dcg = np.add.reduceat(relevant * discounts * (self.ranks <= k), at_start)
            result[f"ndcg{k}"] = float((dcg[keep] / ideal[np.minimum(k, self.positive[keep])]).mean())
        if full:
            if self.dataset == "mind":
                rr = np.add.reduceat(relevant / self.ranks, at_start)[keep] / self.positive[keep]
                ascending = np.lexsort((scores, panel.groups))
                sorted_groups, sorted_scores = panel.groups[ascending], scores[ascending]
                boundaries = np.r_[0, np.flatnonzero((np.diff(sorted_groups) != 0)
                                                    | (np.diff(sorted_scores) != 0)) + 1, len(scores)]
                tie_ranks = np.repeat((self.ranks[boundaries[:-1]] + self.ranks[boundaries[1:] - 1]) / 2,
                                      np.diff(boundaries))
                rank_sum = np.add.reduceat(self.labels[ascending] * tie_ranks, at_start)[keep]
                pos = self.positive[keep]
                auc = ((rank_sum - pos * (pos + 1) / 2) / (pos * (panel.lengths[keep] - pos))).mean()
            else:
                rr = np.maximum.reduceat(relevant / self.ranks, at_start)[keep]
                rows = keep[panel.groups] if lists is not None else slice(None)
                auc = roc_auc_score(self.labels[rows], scores[rows])
            result.update(auc=float(auc), mrr=float(rr.mean()))
        return result


def save_json(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)
