"""Train a standalone recommendation model and full-training baselines."""

import argparse
from hashlib import sha256
import importlib
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from q90_data_metrics import Panel, Ranking, save_json


ROOT = Path(__file__).resolve().parent
ADAPTERS = {"mind": "q90_e2e_mind", "kuairec": "q90_gate_kuairec"}
PRIMARY = ("centered", "q90", "base")
COMPARATORS = {"mind": ("naml", "nrms"), "kuairec": ("din", "neumf")}


class TokenView(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.context = nn.Conv1d(dim, dim, kernel_size=3, padding=1)
        self.attention = nn.Linear(dim, 1)

    def forward(self, x, present):
        hidden = self.context(x.transpose(1, 2)).transpose(1, 2).relu()
        weight = self.attention(hidden).squeeze(-1).masked_fill(~present, -1e4).softmax(1) * present
        return (hidden * weight.unsqueeze(-1)).sum(1)


class ItemEncoder(nn.Module):
    def __init__(self, data, dim, item_count):
        super().__init__()
        self.dim = dim
        self.news = "item_tokens" in data
        self.field_attention = nn.Linear(dim, 1)
        if self.news:
            fields = ["item_tokens"]
            if "item_abstract" in data:
                fields.append("item_abstract")
            self.text_fields = nn.ModuleDict({key: TokenView(dim) for key in fields})
            self.words = nn.Embedding(1 + max(int(data[key].max()) for key in fields), dim, padding_idx=0)
        else:
            self.video = nn.Embedding(item_count, dim, padding_idx=0)
        fields = ("item_category", "item_subcategory")
        self.categories = nn.ModuleDict({
            key: nn.Embedding(int(data[key].max()) + 1, dim, padding_idx=0) for key in fields if key in data
        })
        keys = [*self.categories, *(self.text_fields if self.news else ())]
        for key in keys:
            self.register_buffer(key, torch.tensor(data[key], dtype=torch.int32), persistent=False)
        if not self.news:
            seen = np.zeros(item_count, dtype=bool)
            seen[data["fit"]["items"]] = True
            seen[data["fit"]["history"]] = True
            seen[data["ref_items"]] = True
            seen[0] = False
            self.register_buffer("seen", torch.from_numpy(seen), persistent=False)

    def forward(self, ids):
        vectors, present = [], []
        if self.news:
            for key, pool in self.text_fields.items():
                tokens = getattr(self, key)[ids]
                valid = tokens.ne(0)
                vectors.append(pool(self.words(tokens), valid))
                present.append(valid.any(1))
        else:
            valid = self.seen[ids]
            vectors.append(self.video(ids * valid))
            present.append(valid)
        for key, embedding in self.categories.items():
            values = getattr(self, key)[ids]
            vectors.append(embedding(values))
            present.append(values.ne(0))
        field = torch.stack(vectors, dim=1)
        mask = torch.stack(present, dim=1)
        weights = self.field_attention(field).squeeze(-1).masked_fill(~mask, -1e4).softmax(1) * mask
        return F.normalize((field * weights.unsqueeze(-1)).sum(1), dim=-1, eps=1e-6) * ids.ne(0).unsqueeze(1)


class Recommender(nn.Module):
    def __init__(self, data, item_count, dim, mode):
        super().__init__()
        self.native = mode.split("_", 1)[0] if mode.startswith(("naml_", "din_")) else None
        self.mode = mode.split("_", 1)[1] if self.native else mode
        if self.native:
            from q90_e2e_comparators import FullBaseline
            baseline = FullBaseline(data, self.native, dim=dim)
            if self.native == "naml":
                self.encoder = baseline.encoder
                self.native_pool = baseline.user_pool
            else:
                self.din = baseline
        else:
            self.encoder = ItemEncoder(data, dim, item_count)
            self.prior = nn.Sequential(nn.Linear(dim * 3 + 1, dim), nn.Tanh(), nn.Linear(dim, 1))
            self.relevance = nn.Sequential(nn.Linear(4 * dim, dim * 2), nn.ReLU(), nn.Linear(dim * 2, 1))
        if self.mode != "base":
            self.excess_scale = nn.Parameter(torch.tensor(-.4327521))
        if self.mode in ("centered", "uncentered", "single"):
            self.relationship = nn.Linear(dim, 16, bias=False)
            self.condition = nn.Linear(dim, 16)
            nn.init.zeros_(self.condition.weight)
            nn.init.zeros_(self.condition.bias)

    def encode_items(self, ids):
        return self.din.din_item_vectors(ids) if self.native == "din" else self.encoder(ids)

    def forward(self, items, history_ids, user, refs, ref_users, cached=None, return_components=False,
                return_diagnostics=False, score_mode="full"):
        if cached is None:
            ids, inverse = torch.unique(torch.cat((items, history_ids.flatten())), return_inverse=True)
            encoded = self.encode_items(ids)
            target = encoded[inverse[:len(items)]]
            history = encoded[inverse[len(items):]].reshape(*history_ids.shape, -1)
        else:
            target, history = cached[items], cached[history_ids]
        valid = history_ids.ne(0)
        if self.native == "naml":
            pool = self.native_pool
            logits = (torch.tanh(history @ pool.W + pool.b) @ pool.q).squeeze(-1)
            weight = logits.masked_fill(~valid, -1e4).softmax(-1) * valid
            raw = (target * (weight.unsqueeze(-1) * history).sum(1)).sum(1)
        elif self.native == "din":
            from q90_e2e_comparators import mapped
            raw = self.din.din_from_vectors(target, history, valid, mapped(user, self.din.user_index))
            weight = valid.float() / valid.sum(1, keepdim=True).clamp_min(1)
        else:
            count = valid.sum(1, keepdim=True)
            mean = history.sum(1) / count.clamp_min(1)
            expanded = mean.unsqueeze(1).expand_as(history)
            position = torch.linspace(-1, 0, history.shape[1], device=history.device)
            position = position.view(1, -1, 1).expand(len(items), -1, -1)
            logits = self.prior(torch.cat((history, expanded, history * expanded, position), dim=-1)).squeeze(-1)
            weight = (logits.sigmoid() + 1e-5) * valid
            weight = weight / weight.sum(1, keepdim=True).clamp_min(1e-12)
            user_vector = (weight.unsqueeze(-1) * history).sum(1)
            raw = self.relevance(torch.cat((target, user_vector, target * user_vector,
                                           (target - user_vector).abs()), dim=1)).squeeze(-1)
        if self.mode == "base":
            return raw
        if self.native:
            target, history = F.normalize(target, dim=-1, eps=1e-6), F.normalize(history, dim=-1, eps=1e-6)
            refs = F.normalize(refs, dim=-1, eps=1e-6)

        with torch.no_grad():
            eligible = user.unsqueeze(1).ne(ref_users)
            count_ref = eligible.sum(1, keepdim=True)
            matches = (target.detach() @ refs.T).masked_fill(~eligible, -torch.inf)
            descending = matches.sort(1, descending=True).values
            position = (count_ref - 1) * .1
            lo, hi = position.floor().long(), position.ceil().long()
            threshold = descending.gather(1, lo).lerp(descending.gather(1, hi), position.frac())
            if score_mode != "q90" and self.mode in ("centered", "single"):
                ref_mean = (eligible.float() @ refs) / count_ref
        excess = ((history * target.unsqueeze(1)).sum(-1) - threshold).relu() * valid
        evidence = excess * weight
        if score_mode == "q90":
            return raw + F.softplus(self.excess_scale) * evidence.sum(1)
        if return_components or return_diagnostics:
            q90_only = raw + F.softplus(self.excess_scale) * evidence.sum(1)
        gate = None
        if self.mode != "q90":
            x = self.relationship(history)
            if self.mode != "uncentered":
                x = x - self.relationship(ref_mean).unsqueeze(1)
            weighted = weight.unsqueeze(2) * x
            partners = x if self.mode == "single" else weighted.sum(1, keepdim=True) - weighted
            interaction = (x * partners * self.condition(target).unsqueeze(1)).sum(-1) / 4
            gate = 1 + .5 * interaction.tanh()
            evidence = evidence * gate
        full = raw + F.softplus(self.excess_scale) * evidence.sum(1)
        if return_diagnostics:
            return raw, q90_only, full, excess, valid, gate if gate is not None else torch.ones_like(excess)
        return (raw, q90_only, full) if return_components else full


def make_panel(data):
    # The common panel geometry is shared with the published metric implementation.
    sizes = len(data["items"])
    return Panel({**data, "base": np.zeros(sizes, dtype=np.float32)}, "labels" in data)


def rows(panel, index, device):
    groups = panel.groups[index]
    return tuple(torch.as_tensor(array, dtype=torch.long, device=device) for array in
                 (panel.items[index], panel.history[groups], panel.users[groups]))


@torch.no_grad()
def reference_vectors(model, ref_ids, chunk=256):
    encoder = model.din if model.native == "din" else model.encoder
    training = encoder.training
    encoder.eval()
    try:
        return torch.cat([model.encode_items(ids) for ids in ref_ids.split(chunk)])
    finally:
        encoder.train(training)


@torch.inference_mode()
def predict(model, panel, ref_ids, ref_users, item_count, batch_size, device, score_mode="full"):
    model.eval()
    if isinstance(model, Recommender):
        all_items = torch.arange(item_count, device=device)
        cache = reference_vectors(model, all_items)
        refs = cache[ref_ids] if model.mode != "base" else None
    else:
        cache, refs = None, None
        model.refresh_item_cache()
    scores = np.empty(len(panel.items), dtype=np.float32)
    q90_scores = np.empty_like(scores) if score_mode == "both" else None
    for start in range(0, len(scores), batch_size):
        stop = min(start + batch_size, len(scores))
        batch = rows(panel, np.arange(start, stop), device)
        result = (model(*batch, refs, ref_users, cached=cache, score_mode=score_mode,
                        return_components=score_mode == "both") if isinstance(model, Recommender)
                  else model(*batch))
        if q90_scores is not None:
            _, q90, result = result
            q90_scores[start:stop] = q90.cpu().numpy()
        scores[start:stop] = result.cpu().numpy()
    if not isinstance(model, Recommender):
        model.clear_item_cache()
    if not np.isfinite(scores).all() or (q90_scores is not None and not np.isfinite(q90_scores).all()):
        raise ValueError("Invalid score after recommendation model inference.")
    return (scores, q90_scores) if q90_scores is not None else scores


def train(args):
    torch.set_num_threads(1)
    device = torch.device("cuda")
    started = perf_counter()
    print(f"{args.dataset} {args.stage} started on {torch.cuda.get_device_name()}", flush=True)
    adapter = ADAPTERS[args.dataset]
    if args.dataset == "mind" and os.environ.get("MIND_TRAIN_DIR") and os.environ.get("MIND_DEV_DIR"):
        adapter = "q90_e2e_mind_raw"
    data = importlib.import_module(adapter).prepare(args.seed)
    fit, valid, test = [make_panel(data[key]) for key in ("fit", "valid", "test")]
    print(f"Candidates FIT={len(fit.items):,} VALID={len(valid.items):,} TEST={len(test.items):,}", flush=True)
    if not all(panel.users is not None for panel in (fit, valid, test)):
        raise ValueError("User IDs are required for same-reader reference exclusion.")
    ref_ids = torch.as_tensor(data["ref_items"], dtype=torch.long, device=device)
    ref_users = torch.as_tensor(data["ref_users"], dtype=torch.long, device=device)
    if len(ref_ids) < 2 or not ref_ids.ne(0).all() or ref_users.unique().numel() != ref_users.numel():
        raise ValueError("The FIT bank requires at least two distinct readers and non-padding items.")
    item_count = len(data["item_category"])
    output = ROOT / "q90_e2e_results" / args.dataset / f"seed_{args.seed}" / args.stage
    output.mkdir(parents=True, exist_ok=True)
    sampler = fit.pair_sampler()
    rng = np.random.default_rng(args.seed)
    pairs = [sampler(rng, args.max_pairs) for _ in range(args.epochs)]
    valid_rank = Ranking(valid, valid.labels, "mind" if args.dataset == "mind" else "kuairec")
    all_scores, summaries = {}, {}
    modes = PRIMARY if args.stage == "primary" else COMPARATORS[args.dataset]
    if args.stage == "ablation":
        modes = ("uncentered", "single")
    elif args.stage == "naml_control":
        if args.dataset != "mind":
            raise ValueError("The matched NAML controls currently use MIND news inputs.")
        modes = ("naml", "naml_q90", "naml_centered")
    elif args.stage == "naml_ablation":
        if args.dataset != "mind":
            raise ValueError("The matched NAML ablations require MIND.")
        modes = ("naml_uncentered", "naml_single")
    elif args.stage == "din_control":
        if args.dataset != "kuairec":
            raise ValueError("The matched DIN controls currently use KuaiRec video inputs.")
        modes = ("din_q90", "din_centered")
    elif args.stage == "dual_selection":
        backbone = "naml" if args.dataset == "mind" else "din"
        modes = (f"{backbone}_centered", f"{backbone}_q90")
    for mode in modes:
        torch.manual_seed(args.seed)
        if mode in (*PRIMARY, "uncentered", "single") or mode.startswith(("naml_", "din_")):
            model = Recommender(data, item_count, args.dim, mode).to(device)
        else:
            from q90_e2e_comparators import FullBaseline
            model = FullBaseline(data, mode, dim=args.dim).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
        model_started = perf_counter()
        dual = args.stage == "dual_selection" and mode.endswith("_centered")
        score_modes = ("full", "q90") if dual else ("full",)
        best = {key: (-float("inf"), 0, None) for key in score_modes}
        curves = {key: [] for key in score_modes}
        for epoch, (positive, negative) in enumerate(pairs, start=1):
            model.train()
            for step, start in enumerate(range(0, len(positive), args.batch_size)):
                pos, neg = positive[start:start + args.batch_size], negative[start:start + args.batch_size]
                if step % args.reference_refresh == 0 and isinstance(model, Recommender) and mode != "base":
                    refs = reference_vectors(model, ref_ids)
                batch = rows(fit, np.r_[pos, neg], device)
                scores = model(*batch, refs if mode != "base" else None, ref_users) if isinstance(
                    model, Recommender) else model(*batch)
                a, b = scores.chunk(2)
                loss = (.1 - a + b).relu().square().mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                if epoch == 1 and step == 0:
                    print(f"{mode} first train step loss={loss.item():.6f}", flush=True)
            scores = predict(model, valid, ref_ids, ref_users, item_count, args.eval_batch_size, device,
                             score_mode="both" if dual else "full")
            by_mode = scores if dual else (scores,)
            for score_key, values in zip(score_modes, by_mode, strict=True):
                metric = valid_rank.measure(values)["ndcg10"]
                curves[score_key].append(metric)
                print(f"{mode} {score_key} epoch {epoch}/{args.epochs} pairs={len(positive):,} "
                      f"VALID NDCG@10={metric:.8f}", flush=True)
                if metric > best[score_key][0]:
                    best[score_key] = (metric, epoch, {key: value.detach().cpu().clone()
                                                      for key, value in model.state_dict().items()})
        for score_key in score_modes:
            _, selected_epoch, state = best[score_key]
            variant = mode if score_key == "full" else f"{mode}_q90_infer"
            checkpoint = f"{variant}.pt"
            model.load_state_dict(state)
            torch.save(state, output / checkpoint)
            score = predict(model, test, ref_ids, ref_users, item_count, args.eval_batch_size, device,
                            score_mode="both" if dual and score_key == "full" else score_key)
            if dual and score_key == "full":
                score, q90_at_full_epoch = score
                same = f"{mode}_q90_at_gate_epoch"
                all_scores[same] = q90_at_full_epoch
                summaries[same] = dict(epoch=selected_epoch, selection="full", inference="q90",
                                       checkpoint=checkpoint, diagnostic=True,
                                       prediction_sha256=sha256(memoryview(q90_at_full_epoch)).hexdigest())
            all_scores[variant] = score
            summaries[variant] = dict(epoch=selected_epoch, validation_ndcg10=curves[score_key],
                                      selection=score_key, inference=score_key, checkpoint=checkpoint,
                                      prediction_sha256=sha256(memoryview(score)).hexdigest(),
                                      seconds=round(perf_counter() - model_started, 1))
            print(f"{variant} selected epoch {selected_epoch}, TEST predictions frozen", flush=True)
        del model, optimizer
    freeze = dict(protocol=data["protocol"], seed=args.seed, stage=args.stage, models=summaries,
                  epochs=args.epochs, embedding_dim=args.dim, pairs_per_epoch=[len(pos) for pos, _ in pairs],
                  panels={name: {"candidates": len(panel.items), "lists": len(panel.lengths)}
                          for name, panel in (("fit", fit), ("valid", valid), ("test", test))},
                  reference_refresh_steps=args.reference_refresh, encoder_jointly_trained=True,
                  test_labels_opened=False)
    save_json(output / "FREEZE.json", freeze)
    test_rank = Ranking(test, data["open_test_labels"](), "mind" if args.dataset == "mind" else "kuairec")
    metrics = {mode: test_rank.measure(scores, full=True) for mode, scores in all_scores.items()}
    save_json(output / "RESULT.json", dict(freeze, test_labels_opened=True, test=metrics,
                                         seconds=round(perf_counter() - started, 1)))
    for mode, values in metrics.items():
        print(f"{mode} TEST {values}", flush=True)
    if (ROOT / "q90_study_document.py").is_file():
        try:
            from q90_study_document import publish
            publish()
        except OSError as exc:
            print(f"Results saved. Research document update needs a retry: {exc}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=ADAPTERS)
    parser.add_argument("--stage", choices=("primary", "comparators", "ablation", "naml_control",
                                            "naml_ablation", "din_control", "dual_selection"), default="primary")
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--max-pairs", type=int, default=60000)
    parser.add_argument("--dim", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--eval-batch-size", type=int, default=768)
    parser.add_argument("--learning-rate", type=float, default=.002)
    parser.add_argument("--reference-refresh", type=int, default=16)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
