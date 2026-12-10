"""Train OpportunityChoice, freeze full-slate TEST scores, and evaluate them."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from data import load_catalog, load_panel, numeric_inputs, panel_sha256, Ranking, validate_panel_catalog
from model import fingerprint
from opportunity_choice import OpportunityChoice
from train import batch, evaluate, file_digest, predict, save_weights, write_json


EPOCHS = 5
FIT_SLATE_BATCH = 64
FIT_CANDIDATE_SLOTS = 3072
LEARNING_RATE = .001
MODEL_SOURCE = Path(__file__).resolve().with_name("opportunity_choice.py")


def fit_slate_batches(fit, rng):
    """Visit every eligible FIT slate once, padding only inside a batch."""
    positives = np.add.reduceat(fit.labels, fit.offsets[:-1])
    eligible = np.flatnonzero((fit.lengths > 1) & (positives > 0))
    if not len(eligible):
        raise ValueError("FIT requires at least one multiple-candidate slate with a positive outcome.")
    randomized = rng.permutation(eligible)
    order = randomized[np.argsort(-fit.lengths[randomized], kind="stable")]
    blocks = []
    first = 0
    while first < len(order):
        width = int(fit.lengths[order[first]])
        stop = min(len(order), first + max(1, min(FIT_SLATE_BATCH, FIT_CANDIDATE_SLOTS // width)))
        blocks.append(order[first:stop])
        first = stop
    for number in rng.permutation(len(blocks)):
        groups = blocks[number]
        widths = fit.lengths[groups, None]
        columns = np.arange(int(widths.max()))
        mask = columns < widths
        positions = fit.offsets[groups, None] + np.minimum(columns, widths - 1)
        yield groups, positions, mask


def slate_cross_entropy(scores, labels, mask):
    """Return one cross-entropy per slate, weighting its positives equally."""
    clicked = labels.bool() & mask
    log_probability = F.log_softmax(scores.masked_fill(~mask, -torch.inf), dim=-1)
    return -log_probability.masked_fill(~clicked, 0.).sum(dim=-1) / clicked.sum(dim=-1)


def inputs(args):
    fit = load_panel(args.fit)
    catalog = load_catalog(args.catalog)
    model_inputs = numeric_inputs(catalog, fit)
    identity = dict(fit_sha256=panel_sha256(fit), fit_labels_sha256=fingerprint(fit.labels),
                    catalog_sha256=file_digest(args.catalog), model_sha256=file_digest(MODEL_SOURCE))
    return fit, catalog, model_inputs, identity


def fit_epoch(model, optimizer, fit, rng, device):
    model.train()
    count = 0
    total = torch.zeros((), dtype=torch.float64, device=device)
    for groups, positions, mask in fit_slate_batches(fit, rng):
        history, items, users, present = batch(fit, groups, np.where(mask, fit.items[positions], 0), mask, device)
        labels = torch.as_tensor(np.where(mask, fit.labels[positions], 0), dtype=torch.bool, device=device)
        scores, _ = model(history, items, users, present)
        losses = slate_cross_entropy(scores, labels, present)
        optimizer.zero_grad(set_to_none=True)
        losses.mean().backward()
        optimizer.step()
        total += losses.detach().sum(dtype=torch.float64)
        count += len(groups)
    average = float(total.item() / count)
    if not np.isfinite(average):
        raise FloatingPointError("A FIT slate produced a non-finite likelihood.")
    return count, average


def train(args):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    fit, catalog, model_inputs, frozen_inputs = inputs(args)
    valid = load_panel(args.valid)
    validate_panel_catalog(valid, catalog)
    policy = dict(architecture=OpportunityChoice.name, seed=args.seed, epochs=EPOCHS,
                  objective="full-slate positive-mass cross-entropy", batch_size=FIT_SLATE_BATCH,
                  candidate_slots=FIT_CANDIDATE_SLOTS, learning_rate=LEARNING_RATE, device=args.device,
                  valid_sha256=panel_sha256(valid), valid_labels_sha256=fingerprint(valid.labels), **frozen_inputs)
    model = OpportunityChoice(model_inputs).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    rank = Ranking(valid)

    args.out.mkdir(parents=True, exist_ok=True)
    resume = args.out / "training-resume.pt"
    checkpoint = args.out / "checkpoint.pt"
    receipt = args.out / "CHECKPOINT.json"
    if receipt.is_file():
        raise FileExistsError("This output directory already contains a frozen checkpoint.")
    history, best_index, best_state = [], None, None
    if resume.is_file():
        saved = torch.load(resume, map_location="cpu", weights_only=True)
        if saved["policy"] != policy:
            raise ValueError("The saved training state has a different input identity or training policy.")
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["torch_rng"])
        if args.device == "cuda":
            torch.cuda.set_rng_state(saved["cuda_rng"])
        rng.bit_generator.state = saved["numpy_rng"]
        history, best_index, best_state = saved["history"], saved["best_index"], saved["best_state"]

    for epoch in range(len(history) + 1, EPOCHS + 1):
        count, loss = fit_epoch(model, optimizer, fit, rng, args.device)
        scores = predict(model, valid, args.device)
        metrics = rank.measure(scores)
        history.append(dict(epoch=epoch, fit_slates=count, mean_fit_slate_nll=loss, metrics=metrics,
                            score_sha256=fingerprint(scores)))
        if best_index is None or metrics["ndcg10"] > history[best_index]["metrics"]["ndcg10"]:
            best_index = epoch - 1
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        save_weights(resume, dict(policy=policy, history=history, best_index=best_index, best_state=best_state,
                                  model=model.state_dict(), optimizer=optimizer.state_dict(),
                                  torch_rng=torch.get_rng_state(), numpy_rng=rng.bit_generator.state,
                                  cuda_rng=torch.cuda.get_rng_state() if args.device == "cuda" else None))
        print(f"Epoch {epoch}/{EPOCHS}  FIT slates {count}  VALID NDCG@10 {metrics['ndcg10']:.6f}", flush=True)

    model.load_state_dict(best_state, strict=True)
    if fingerprint(predict(model, valid, args.device)) != history[best_index]["score_sha256"]:
        raise ValueError("The selected checkpoint did not reproduce its frozen VALID scores.")
    save_weights(checkpoint, best_state)
    write_json(receipt, dict(settings=policy, history=history, best_epoch=best_index + 1,
                             checkpoint_sha256=file_digest(checkpoint), test_labels_opened=False))
    resume.unlink(missing_ok=True)


def score(args):
    receipt = json.loads((args.out / "CHECKPOINT.json").read_bytes())
    checkpoint = args.out / "checkpoint.pt"
    settings = receipt["settings"]
    if (receipt["test_labels_opened"] or settings["architecture"] != OpportunityChoice.name
            or file_digest(checkpoint) != receipt["checkpoint_sha256"]):
        raise ValueError("TEST prediction requires the frozen OpportunityChoice checkpoint.")
    seal = args.out / "TEST_FREEZE.json"
    if seal.is_file():
        raise FileExistsError("This output directory already contains frozen TEST scores.")
    _, catalog, model_inputs, identity = inputs(args)
    if any(settings[key] != value for key, value in identity.items()):
        raise ValueError("TEST prediction must use the original FIT, catalog, and model source.")
    test = load_panel(args.test, require_labels=False)
    validate_panel_catalog(test, catalog)
    model = OpportunityChoice(model_inputs).to(args.device)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    values = predict(model, test, args.device)
    score_path = args.out / "test_scores.npy"
    pending = score_path.with_suffix(".pending")
    with pending.open("wb") as stream:
        np.save(stream, values, allow_pickle=False)
    pending.replace(score_path)
    write_json(seal, dict(checkpoint_sha256=receipt["checkpoint_sha256"], roster_sha256=panel_sha256(test),
                          score_sha256=file_digest(score_path), test_labels_opened=False))


def check():
    """Exercise the choice law with mask, candidate permutation, and gradients."""
    torch.manual_seed(11)
    metadata = dict(item_category=np.array([0, 1, 1, 2]), item_subcategory=np.array([0, 1, 2, 1]),
                    seen_items=np.array([1, 2]))
    model = OpportunityChoice(metadata)
    history = torch.tensor([[1, 2, 0], [0, 0, 0]])
    items = torch.tensor([[1, 2, 1, 3, 0], [2, 3, 0, 0, 0]])
    proposed = items.ne(0)
    users = torch.arange(len(items))
    scores, attention = model(history, items, users, proposed, weights=True)
    torch.testing.assert_close((scores.exp() * proposed).sum(dim=-1), torch.ones(len(items)))
    assert torch.count_nonzero(attention[~proposed]) == 0
    labels = torch.tensor([[0, 1, 1, 0, 0], [0, 1, 0, 0, 0]])
    loss = slate_cross_entropy(scores, labels, proposed).mean()
    loss.backward()
    gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
    assert gradients and all(gradient.isfinite().all() for gradient in gradients)
    order = torch.tensor([3, 4, 0, 2, 1])
    reordered, _ = model(history, items[:, order], users, proposed[:, order])
    torch.testing.assert_close(reordered, scores[:, order], atol=2e-6, rtol=2e-6)
    print("OpportunityChoice CPU check passed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    fitting = actions.add_parser("train")
    scoring = actions.add_parser("score")
    evaluating = actions.add_parser("evaluate")
    actions.add_parser("check")
    for command in (fitting, scoring, evaluating):
        command.add_argument("--out", required=True, type=Path)
    for command in (fitting, scoring):
        command.add_argument("--fit", required=True, type=Path)
        command.add_argument("--catalog", required=True, type=Path)
        command.add_argument("--device", choices=("cuda", "cpu"), default="cuda" if torch.cuda.is_available() else "cpu")
    fitting.add_argument("--valid", required=True, type=Path)
    fitting.add_argument("--seed", type=int, default=26112101)
    for command in (scoring, evaluating):
        command.add_argument("--test", required=True, type=Path)
    evaluating.add_argument("--labels", required=True, type=Path)
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if args.action == "check":
        check()
        return
    {"train": train, "score": score, "evaluate": evaluate}[args.action](args)


if __name__ == "__main__":
    main()
