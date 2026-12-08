"""Turn score contributions off at a fixed joint-training checkpoint."""

import argparse
from hashlib import sha256
import importlib
import json

import numpy as np
import torch

from train_q90_e2e import ADAPTERS, ROOT, Ranking, Recommender, make_panel, reference_vectors, rows, save_json


SCORE_NAMES = ("base_path", "q90_only", "full")
QUANTILES = (0, .01, .05, .25, .5, .75, .95, .99, 1)
EPSILON = 1e-7
GATE_HISTOGRAM_BINS = 1000


def digest(values):
    return sha256(memoryview(np.ascontiguousarray(values))).hexdigest()


def summarize_delta(values):
    if not len(values):
        return None
    return {
        "count": len(values),
        "mean": float(values.mean(dtype=np.float64)),
        "mean_absolute": float(np.abs(values).mean(dtype=np.float64)),
        "std": float(values.std(dtype=np.float64)),
        "fraction_positive": float((values > EPSILON).mean()),
        "fraction_negative": float((values < -EPSILON).mean()),
        "quantiles": dict(zip(map(str, QUANTILES), np.quantile(values, QUANTILES).tolist(), strict=True)),
    }


class GateDistribution:
    """Count all active evidence and keep a fixed-size histogram of its gate."""

    def __init__(self, device):
        self.histogram = torch.zeros(GATE_HISTOGRAM_BINS, dtype=torch.int64, device=device)
        self.counts = torch.zeros(5, dtype=torch.int64, device=device)
        self.moments = torch.zeros(3, dtype=torch.float64, device=device)
        self.minimum = torch.tensor(torch.inf, device=device)
        self.maximum = torch.tensor(-torch.inf, device=device)

    def add(self, excess, valid, gate):
        active = valid & excess.gt(0)
        values = (gate - 1)[active].float()
        self.histogram += torch.histc(values, bins=GATE_HISTOGRAM_BINS, min=-.5, max=.5).long()
        self.counts += torch.stack((valid.sum(), active.sum(), active.any(1).sum(),
                                    (values > EPSILON).sum(), (values < -EPSILON).sum()))
        self.moments += torch.stack((values.sum(dtype=torch.float64), values.abs().sum(dtype=torch.float64),
                                     values.square().sum(dtype=torch.float64)))
        delta = gate - 1
        self.minimum = torch.minimum(self.minimum, delta.masked_fill(~active, torch.inf).amin())
        self.maximum = torch.maximum(self.maximum, delta.masked_fill(~active, -torch.inf).amax())

    def summary(self, size):
        valid, active, candidates, amplified, suppressed = self.counts.tolist()
        result = {"valid_candidate_history_pairs": valid, "active_candidate_history_pairs": active,
                  "q90_active_history_fraction": active / valid if valid else 0.,
                  "q90_active_candidate_fraction": candidates / size,
                  "active_gate_delta": None}
        if active:
            total, absolute, square = self.moments.tolist()
            low, high = self.minimum.item(), self.maximum.item()
            counts = self.histogram.cpu().numpy()
            cdf = counts.cumsum()
            indexes = cdf.searchsorted(1 + (active - 1) * np.array(QUANTILES))
            estimate = np.clip((indexes + .5) / GATE_HISTOGRAM_BINS - .5, low, high)
            estimate[[0, -1]] = low, high
            result["active_gate_delta"] = dict(
                count=active, mean=total / active, mean_absolute=absolute / active,
                std=max(0., square / active - (total / active) ** 2) ** .5,
                fraction_positive=amplified / active, fraction_negative=suppressed / active,
                quantiles=dict(zip(map(str, QUANTILES), estimate.tolist(), strict=True)),
                histogram=dict(min=-.5, max=.5, counts=counts.tolist()),
            )
        return result


def score_panel(model, panel, cache, bank, ref_users, device, batch_size):
    scores = [np.empty(len(panel.items), dtype=np.float32) for _ in SCORE_NAMES]
    gate_stats = GateDistribution(device)
    active_candidates = np.empty(len(panel.items), dtype=bool)
    for start in range(0, len(panel.items), batch_size):
        stop = min(len(panel.items), start + batch_size)
        inputs = rows(panel, np.arange(start, stop), device)
        raw, q90_only, full, excess, valid, gate = model(
            *inputs, bank, ref_users, cached=cache, return_diagnostics=True)
        for destination, part in zip(scores, (raw, q90_only, full), strict=True):
            destination[start:stop] = part.cpu().numpy()
        active_candidates[start:stop] = (valid & excess.gt(0)).any(1).cpu().numpy()
        gate_stats.add(excess, valid, gate)
    if not all(np.isfinite(part).all() for part in scores):
        raise ValueError("Fixed-checkpoint scores must be finite.")
    raw, q90_only, full = scores
    gate_delta = full - q90_only
    changed = np.abs(gate_delta) > EPSILON
    distribution = dict(
        gate_stats.summary(len(panel.items)),
        q90_score_delta=summarize_delta(q90_only - raw),
        gate_score_delta=summarize_delta(gate_delta),
        gate_score_delta_when_q90_active=summarize_delta(gate_delta[active_candidates]),
        gate_changed_candidate_fraction=float(changed.mean()),
        gate_changed_list_fraction=float(np.logical_or.reduceat(changed, panel.offsets[:-1]).mean()),
    )
    return scores, distribution


def load_data(dataset, seed, trained):
    adapter = ADAPTERS[dataset]
    if dataset == "mind" and trained["protocol"].get("fit_source", "").startswith("approximate 80/20"):
        adapter = "q90_e2e_mind_raw"
    data = importlib.import_module(adapter).prepare(seed)
    if data["protocol"] != trained["protocol"]:
        raise ValueError("Prepared split or FIT reference provenance differs from the checkpoint protocol.")
    for name, expected in trained.get("panels", {}).items():
        actual = data[name]
        if expected != {"candidates": len(actual["items"]), "lists": len(actual["offsets"]) - 1}:
            raise ValueError(f"Checkpoint {name} geometry does not match the diagnostic panel.")
    return data


def compare(ranking, scores):
    return {key: ranking.measure(values, full=True) for key, values in zip(SCORE_NAMES, scores, strict=True)}


@torch.inference_mode()
def run(dataset, seed, naml=False, batch_size=768, *, din=False):
    if naml and din:
        raise ValueError("Choose one matched checkpoint family.")
    if naml and dataset != "mind":
        raise ValueError("The matched NAML diagnostic applies to MIND.")
    if din and dataset != "kuairec":
        raise ValueError("The matched DIN diagnostic applies to KuaiRec.")
    torch.set_num_threads(1)
    matched = "naml" if naml else "din" if din else None
    stage = f"{matched}_control" if matched else "primary"
    path = ROOT / "q90_e2e_results" / dataset / f"seed_{seed}" / stage
    trained = json.loads((path / "RESULT.json").read_text(encoding="utf-8"))
    data = load_data(dataset, seed, trained)
    valid, test = (make_panel(data[key]) for key in ("valid", "test"))
    valid_ranking = Ranking(valid, valid.labels, dataset)
    device = torch.device("cuda")
    item_count = len(data["item_category"])
    ref_ids = torch.as_tensor(data["ref_items"], device=device, dtype=torch.long)
    ref_users = torch.as_tensor(data["ref_users"], device=device, dtype=torch.long)
    test_scores, experiments, freeze_models = {}, {}, {}
    modes = (f"{matched}_centered",) if matched else ("q90", "centered")
    for mode in modes:
        model = Recommender(data, item_count, trained.get("embedding_dim", 32), mode).to(device).eval()
        checkpoint = path / f"{mode}.pt"
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        cache = reference_vectors(model, torch.arange(item_count, device=device))
        bank = cache[ref_ids]
        validation, valid_dist = score_panel(model, valid, cache, bank, ref_users, device, batch_size)
        valid_metrics = compare(valid_ranking, validation)
        epoch = trained["models"][mode]["epoch"]
        expected = trained["models"][mode]["validation_ndcg10"][epoch - 1]
        if abs(valid_metrics["full"]["ndcg10"] - expected) > 1e-7:
            raise ValueError(f"Fixed {mode} checkpoint does not reproduce its selected VALID NDCG@10.")
        scores, test_dist = score_panel(model, test, cache, bank, ref_users, device, batch_size)
        hashes = {key: digest(part) for key, part in zip(SCORE_NAMES, scores, strict=True)}
        matches = hashes["full"] == trained["models"][mode]["prediction_sha256"]
        if not matches:
            raise ValueError(f"Fixed {mode} checkpoint does not reproduce its frozen TEST scores.")
        test_scores[mode] = scores
        freeze_models[mode] = dict(
            selected_epoch=epoch, checkpoint_sha256=sha256(checkpoint.read_bytes()).hexdigest(),
            prediction_sha256=hashes, validation_ndcg10=valid_metrics["full"]["ndcg10"])
        experiments[mode] = {
            "selected_epoch": epoch,
            "lambda": torch.nn.functional.softplus(model.excess_scale).item(),
            "valid": valid_metrics,
            "prediction_hash_matches_training": matches,
            "q90_active_candidate_fraction": test_dist["q90_active_candidate_fraction"],
            "gate_changed_candidate_fraction": test_dist["gate_changed_candidate_fraction"],
            "distributions": {"valid": valid_dist, "test": test_dist},
        }
        print(f"{dataset} {mode} fixed-checkpoint score variants frozen", flush=True)
    freeze_file = path / "DIAGNOSIS_FREEZE.json"
    save_json(freeze_file, {"dataset": dataset, "stage": stage, "seed": seed,
                            "models": freeze_models, "test_labels_opened": False})
    ranking = Ranking(test, data["open_test_labels"](), dataset)
    for mode, scores in test_scores.items():
        experiments[mode]["test"] = compare(ranking, scores)
    save_json(path / "DIAGNOSIS.json", {"dataset": dataset, "stage": stage, "seed": seed,
              "freeze_sha256": sha256(freeze_file.read_bytes()).hexdigest(),
              "test_labels_opened": True, "experiments": experiments})
    if (ROOT / "q90_study_document.py").is_file():
        from q90_study_document import publish
        publish()
    for mode, values in experiments.items():
        print(mode, "lambda", values["lambda"],
              "VALID", {key: v["ndcg10"] for key, v in values["valid"].items()},
              "TEST", {key: v["ndcg10"] for key, v in values["test"].items()},
              flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=ADAPTERS)
    parser.add_argument("--seed", type=int, default=20261208)
    family = parser.add_mutually_exclusive_group()
    family.add_argument("--naml", action="store_true", help="Use the matched NAML centering checkpoint.")
    family.add_argument("--din", action="store_true", help="Use the matched DIN centering checkpoint.")
    parser.add_argument("--batch-size", type=int, default=768, help="Match the training evaluation batch size.")
    args = parser.parse_args()
    run(args.dataset, args.seed, args.naml, args.batch_size, din=args.din)
