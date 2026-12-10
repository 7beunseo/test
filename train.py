"""Train, freeze scores, and evaluate metadata-only recommenders."""

import argparse
import json
from pathlib import Path
import os

import numpy as np
import torch
from torch.nn import functional as F

from data import load_catalog, load_labels, load_panel, numeric_inputs, panel_sha256, Ranking, validate_panel_catalog
from independent_erpr import IndependentERPR
from model import MODELS, MetadataRecommender, fit_child_prevalence, fingerprint


EPOCHS, BATCH, LIMIT = 5, 64, 60_000
MODES = ("base", "erpr_fixed", "erpr")
SSL_WEIGHT = .1


class HistoryAuxiliary(MetadataRecommender):
    """Predict the last past click's topic using its strictly earlier prefix."""

    def __init__(self, inputs, rates, mode):
        super().__init__(inputs, "nrms_pool", rates, mode=mode)
        if self.primary.num_embeddings < 2:
            raise ValueError("Next-topic prediction requires at least one known primary topic.")
        with torch.random.fork_rng(devices=[]):
            self.aux_topic_head = torch.nn.Linear(self.items.embedding_dim, self.primary.num_embeddings - 1)

    def auxiliary_loss(self, history):
        present = history.ne(0)
        sequence = torch.arange(history.shape[1], device=history.device)
        last = torch.where(present, sequence, -1).max(-1).values.clamp(min=0)
        topic = self.primary_index[history.gather(1, last[:, None]).squeeze(1)]
        earlier = (sequence < last[:, None]) & self.item_index[history].ne(0)
        eligible = earlier.sum(-1).ge(2) & topic.gt(0)
        if not eligible.any():
            return self.items.weight.new_zeros(())
        prefix = history[eligible].masked_fill(~earlier[eligible], 0)
        encoded, weight = self.history_pool(self.article_encoder(prefix), prefix.ne(0))
        return F.cross_entropy(self.aux_topic_head((encoded * weight[..., None]).sum(1)), topic[eligible] - 1)


def write_json(path, values):
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(values, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def save_weights(path, values):
    pending = path.with_suffix(".pending")
    torch.save(values, pending)
    pending.replace(path)


def file_digest(path):
    from hashlib import sha256

    checksum = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            checksum.update(block)
    return checksum.hexdigest()


def fit_pairs(panel, rng):
    negatives = np.flatnonzero(panel.labels == 0)
    n = np.bincount(panel.groups[negatives], minlength=len(panel.lengths))
    starts = np.cumsum(n) - n
    positives = np.flatnonzero((panel.labels == 1) & (n[panel.groups] > 0))
    if not len(positives):
        raise ValueError("FIT needs candidate lists with positive and negative outcomes.")
    selected = rng.permutation(positives)[:LIMIT]
    groups = panel.groups[selected]
    widths = n[groups]
    samples = rng.integers(widths[:, None], size=(len(groups), 4))
    for position in range(1, samples.shape[1]):
        repeated = (widths >= 4) & (samples[:, position:position + 1] == samples[:, :position]).any(1)
        while repeated.any():
            samples[repeated, position] = rng.integers(widths[repeated])
            repeated = (widths >= 4) & (samples[:, position:position + 1] == samples[:, :position]).any(1)
    return groups, np.column_stack((selected, negatives[starts[groups, None] + samples]))


def batch(panel, groups, items, mask, device):
    return (torch.as_tensor(panel.history[groups], device=device, dtype=torch.long),
            torch.as_tensor(items, device=device, dtype=torch.long),
            torch.as_tensor(panel.users[groups], device=device, dtype=torch.long),
            torch.as_tensor(mask, device=device, dtype=torch.bool))


@torch.inference_mode()
def predict(model, panel, device):
    model.eval()
    model.prepare_cache()
    scores = np.empty(len(panel.items), dtype=np.float32)
    order = np.argsort(panel.lengths, kind="stable")[::-1]
    start = 0
    while start < len(order):
        stop = min(len(order), start + max(1, min(256, 3072 // panel.lengths[order[start]])))
        groups = order[start:stop]
        widths = panel.lengths[groups, None]
        positions = np.arange(int(widths.max()))
        mask = positions < widths
        rows = panel.offsets[groups, None] + np.minimum(positions, widths - 1)
        logits, _ = model(*batch(panel, groups, np.where(mask, panel.items[rows], 0), mask, device))
        scores[rows[mask]] = logits.cpu().numpy()[mask]
        start = stop
    if not np.isfinite(scores).all():
        raise ValueError("The model returned non-finite scores.")
    return scores


def build(args, settings):
    fit = load_panel(args.fit)
    catalog = load_catalog(args.catalog)
    validate_panel_catalog(fit, catalog)
    inputs = numeric_inputs(catalog, fit)
    mode = settings["mode"]
    rates = None if mode == "base" else fit_child_prevalence(inputs, fit)
    if settings["architecture"] == IndependentERPR.name:
        variant = f"ssl_{mode}" if settings["auxiliary"] else mode
        model = IndependentERPR(inputs, rates, mode=variant)
    else:
        model = (HistoryAuxiliary(inputs, rates, mode) if settings["auxiliary"] else
                 MetadataRecommender(inputs, settings["architecture"], rates, mode=mode))
    return fit, catalog, model.to(args.device)


def train(args):
    independent = args.architecture == IndependentERPR.name
    if (args.auxiliary and args.architecture not in ("nrms_pool", IndependentERPR.name)
            or args.mode == "erpr_fixed" and (args.auxiliary or independent)):
        raise ValueError("The independent backbone and the auxiliary arms support base and erpr modes.")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    settings = dict(architecture=args.architecture, mode=args.mode, auxiliary=args.auxiliary, seed=args.seed,
                    epochs=EPOCHS, batch_size=BATCH, positive_cap=LIMIT, negative_samples=4)
    fit, catalog, model = build(args, settings)
    valid = load_panel(args.valid)
    validate_panel_catalog(valid, catalog)
    settings.update(fit_sha256=panel_sha256(fit), fit_labels_sha256=fingerprint(fit.labels),
                    catalog_sha256=file_digest(args.catalog), valid_sha256=panel_sha256(valid),
                    valid_labels_sha256=fingerprint(valid.labels), device=args.device)
    rank = Ranking(valid)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    args.out.mkdir(parents=True, exist_ok=True)
    checkpoint = args.out / "checkpoint.pt"
    receipt = args.out / "CHECKPOINT.json"
    progress = args.out / "training-resume.pt"
    if receipt.exists():
        raise FileExistsError("This run already has a frozen checkpoint. Use a fresh output directory for another condition.")
    history, best_index, best_state = [], None, None
    if progress.exists():
        saved = torch.load(progress, map_location="cpu", weights_only=True)
        if saved["settings"] != settings:
            raise ValueError("The resume file belongs to different FIT/VALID inputs or training settings.")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["torch_rng"])
        if args.device == "cuda":
            torch.cuda.set_rng_state(saved["cuda_rng"])
        rng.bit_generator.state = saved["numpy_rng"]
        history, best_index, best_state = saved["history"], saved["best_index"], saved["best_state"]
    for epoch in range(len(history) + 1, EPOCHS + 1):
        model.train()
        if not independent:
            model.cache = None
        groups, rows = fit_pairs(fit, rng)
        for first in range(0, len(groups), BATCH):
            chosen = rows[first:first + BATCH]
            inputs = batch(fit, groups[first:first + len(chosen)], fit.items[chosen],
                           np.ones_like(chosen, dtype=bool), args.device)
            logits, _ = model(*inputs)
            loss = F.cross_entropy(logits, torch.zeros(len(chosen), device=args.device, dtype=torch.long))
            if args.auxiliary:
                auxiliary = model.auxiliary(inputs[0])[0] if independent else model.auxiliary_loss(inputs[0])
                loss = loss + SSL_WEIGHT * auxiliary
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        scores = predict(model, valid, args.device)
        metrics = rank.measure(scores)
        history.append(dict(epoch=epoch, metrics=metrics, score_sha256=fingerprint(scores)))
        if best_index is None or metrics["ndcg10"] > history[best_index]["metrics"]["ndcg10"]:
            best_index = epoch - 1
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        print(f"Epoch {epoch}/{EPOCHS}  VALID NDCG@10 {metrics['ndcg10']:.6f}", flush=True)
        save_weights(progress, dict(settings=settings, model=model.state_dict(), optimizer=optimizer.state_dict(),
                                     torch_rng=torch.get_rng_state(), numpy_rng=rng.bit_generator.state,
                                     cuda_rng=torch.cuda.get_rng_state() if args.device == "cuda" else None,
                                     history=history, best_index=best_index, best_state=best_state))
    model.load_state_dict(best_state)
    if fingerprint(predict(model, valid, args.device)) != history[best_index]["score_sha256"]:
        raise ValueError("The best VALID checkpoint did not reproduce its saved scores.")
    save_weights(checkpoint, best_state)
    write_json(receipt, dict(settings=settings, history=history, best_epoch=best_index + 1,
                             checkpoint_sha256=file_digest(checkpoint), test_labels_opened=False))
    progress.unlink(missing_ok=True)


def score(args):
    record = json.loads((args.out / "CHECKPOINT.json").read_bytes())
    checkpoint = args.out / "checkpoint.pt"
    settings = record["settings"]
    if (record["test_labels_opened"] or file_digest(checkpoint) != record["checkpoint_sha256"]
            or file_digest(args.catalog) != settings["catalog_sha256"]):
        raise ValueError("The frozen checkpoint or catalogue does not match training.")
    fit, catalog, model = build(args, settings)
    if panel_sha256(fit) != settings["fit_sha256"] or fingerprint(fit.labels) != settings["fit_labels_sha256"]:
        raise ValueError("Scoring must reuse the exact FIT opportunity data.")
    test = load_panel(args.test, require_labels=False)
    validate_panel_catalog(test, catalog)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    values = predict(model, test, args.device)
    score_path = args.out / "test_scores.npy"
    seal = args.out / "TEST_FREEZE.json"
    if seal.exists():
        raise FileExistsError("TEST scores are already frozen in this run directory.")
    pending = score_path.with_suffix(".pending")
    with pending.open("wb") as stream:
        np.save(stream, values, allow_pickle=False)
    pending.replace(score_path)
    write_json(seal, dict(checkpoint_sha256=record["checkpoint_sha256"], roster_sha256=panel_sha256(test),
                          score_sha256=file_digest(score_path), test_labels_opened=False))


def evaluate(args):
    seal = args.out / "TEST_FREEZE.json"
    record = json.loads(seal.read_bytes())
    result_path = args.out / "TEST_RESULT.json"
    test = load_panel(args.test, require_labels=False)
    score_path = args.out / "test_scores.npy"
    if (record["test_labels_opened"] or record["roster_sha256"] != panel_sha256(test)
            or record["score_sha256"] != file_digest(score_path)
            or record["checkpoint_sha256"] != file_digest(args.out / "checkpoint.pt")):
        raise ValueError("TEST scores or candidate geometry changed after the freeze.")
    scores = np.load(score_path, allow_pickle=False)
    if scores.shape != test.items.shape or not np.isfinite(scores).all():
        raise ValueError("The frozen scores do not match the TEST candidate vector.")
    if result_path.exists():
        result = json.loads(result_path.read_bytes())
        if result["freeze_sha256"] != file_digest(seal):
            raise ValueError("The existing TEST result belongs to a different score freeze.")
        print(json.dumps(result["metrics"], indent=2))
        return
    labels = load_labels(args.labels, test)
    result = Ranking(test, labels).measure(scores)
    write_json(result_path, dict(metrics=result, freeze_sha256=file_digest(seal)))
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    fitting = actions.add_parser("train")
    scoring = actions.add_parser("score")
    evaluating = actions.add_parser("evaluate")
    for command in (fitting, scoring, evaluating):
        command.add_argument("--out", required=True, type=Path)
    for command in (fitting, scoring):
        command.add_argument("--fit", required=True, type=Path)
        command.add_argument("--catalog", required=True, type=Path)
        command.add_argument("--device", choices=("cuda", "cpu"), default="cuda" if torch.cuda.is_available() else "cpu")
    fitting.add_argument("--valid", required=True, type=Path)
    fitting.add_argument("--architecture", choices=(*MODELS, IndependentERPR.name), default=IndependentERPR.name)
    fitting.add_argument("--mode", choices=MODES, default="erpr")
    fitting.add_argument("--seed", type=int, default=26112101)
    fitting.add_argument("--auxiliary", action="store_true")
    for command in (scoring, evaluating):
        command.add_argument("--test", required=True, type=Path)
    evaluating.add_argument("--labels", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    {"train": train, "score": score, "evaluate": evaluate}[args.action](args)


if __name__ == "__main__":
    main()
