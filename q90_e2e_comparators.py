"""From-scratch recommendation baselines under the shared exposure protocol."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from math import sqrt

import numpy as np
import torch
from torch import nn


NEWS_MODES = ("naml", "nrms")
MODES = NEWS_MODES + ("din", "neumf")
NATIVE = Path(__file__).resolve().parents[1] / "baseline_study/fit_study/native_models.py"
if not NATIVE.is_file():
    NATIVE = Path(__file__).with_name("native_models.py")
_spec = spec_from_file_location("q90_comparator_native_news", NATIVE)
_native = module_from_spec(_spec)
_spec.loader.exec_module(_native)


def masked_pool(pool, values, valid):
    logits = (torch.tanh(values @ pool.W + pool.b) @ pool.q).squeeze(-1)
    weights = logits.masked_fill(~valid, -1e4).softmax(-1) * valid
    return (weights.unsqueeze(-1) * values).sum(-2)


def masked_attention(attention, values, valid):
    shape = (*values.shape[:-1], attention.heads, attention.head_dim)
    q, k, v = [(values @ kernel).reshape(shape).transpose(1, 2)
               for kernel in (attention.WQ, attention.WK, attention.WV)]
    logits = (q @ k.transpose(-1, -2)) / sqrt(attention.head_dim)
    weights = logits.masked_fill(~valid[:, None, None, :], -1e4).softmax(-1)
    encoded = (weights @ v).transpose(1, 2).reshape_as(values)
    return encoded * valid.unsqueeze(-1)


def fit_index(values, size):
    """IDs unseen in supervised FIT map to index zero."""
    index = np.zeros(size, dtype=np.int64)
    index[values] = np.arange(1, len(values) + 1)
    return torch.from_numpy(index)


def mapped(ids, index):
    safe = ids.clamp(0, len(index) - 1).long()
    return index[safe] * ((ids >= 0) & (ids < len(index)))


def embedding(size, dim):
    table = nn.Embedding(size, dim, padding_idx=0)
    with torch.no_grad():
        table.weight.normal_(std=.05)
        table.weight[0].zero_()
    return table


class NewsFields(nn.Module):
    """Use the repository's NAML/NRMS article encoders with fresh weights."""

    def __init__(self, data, mode, dim):
        super().__init__()
        title = np.asarray(data["item_tokens"])
        abstract = np.asarray(data.get("item_abstract", np.zeros((len(title), 1), dtype=np.int32)))
        category = np.asarray(data.get("item_category", np.zeros(len(title), dtype=np.int32))).reshape(-1)
        subcategory = np.asarray(data.get("item_subcategory", np.zeros(len(title), dtype=np.int32))).reshape(-1)
        n_tokens = max(int(title.max()), int(abstract.max())) + 1
        heads = 4 if dim % 4 == 0 else 1
        config = dict(
            title_size=title.shape[1], body_size=abstract.shape[1], word_emb_dim=dim, filter_num=dim,
            window_size=3, attention_hidden_dim=dim, dropout=.2, cnn_activation="relu",
            dense_activation="relu", vert_num=int(category.max()) + 1,
            subvert_num=int(subcategory.max()) + 1, vert_emb_dim=dim, subvert_emb_dim=dim,
            head_num=heads, head_dim=dim // heads,
        )
        if mode == "naml":
            packed = np.column_stack((title, abstract, category, subcategory)).astype(np.int32, copy=False)
            self.encoder = _native.NAMLNews(n_tokens, config)
        else:
            packed = np.array(title, dtype=np.int32, copy=True)
            self.encoder = _native.NRMSNews(n_tokens, config)
        self.encoder.words = embedding(n_tokens, dim)
        self.register_buffer("features", torch.from_numpy(packed), persistent=False)

    def forward(self, ids):
        return self.encoder(self.features[ids].long())


class VideoFields(nn.Module):
    """Fit-only video IDs and category fields for the news model adaptations."""

    def __init__(self, categories, item_index, dim, use_view_pool):
        super().__init__()
        self.items = embedding(int(item_index.max()) + 1, dim)
        self.category = embedding(int(categories.max()) + 1, dim)
        self.view_pool = _native.NativePool(dim, dim) if use_view_pool else None
        self.register_buffer("categories", categories, persistent=False)
        self.register_buffer("item_index", item_index, persistent=False)

    def forward(self, ids):
        identity = self.items(self.item_index[ids])
        category = self.category(self.categories[ids])
        if self.view_pool is None:
            return identity + category
        return self.view_pool(torch.stack((identity, category), dim=1))


class FullBaseline(nn.Module):
    """Train native model families independently on the same candidate slates."""

    def __init__(self, data, mode, dim=32):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"Unknown comparator {mode!r}. Use one of {MODES}.")
        self.mode = mode
        fit = data["fit"]
        fit_items = np.union1d(fit["items"], fit["history"].ravel())
        fit_items = fit_items[fit_items > 0]
        features = data["item_tokens"] if "item_tokens" in data else data["item_category"]
        self.n_items = len(features)
        self.register_buffer("item_cache", None, persistent=False)

        if mode in NEWS_MODES:
            if "item_tokens" in data:
                self.encoder = NewsFields(data, mode, dim)
            else:
                categories = torch.tensor(data["item_category"], dtype=torch.long).reshape(-1)
                self.encoder = VideoFields(categories, fit_index(fit_items, self.n_items), dim, mode == "naml")
            self.user_pool = _native.NativePool(dim, dim)
            if mode == "nrms":
                heads = 4 if dim % 4 == 0 else 1
                self.user_attention = _native.NativeSelfAttention(dim, heads, dim // heads)
        else:
            fit_users = np.unique(fit["users"])
            self.register_buffer("user_index", fit_index(fit_users, int(fit_users[-1]) + 1), persistent=False)
            self.register_buffer("item_index", fit_index(fit_items, self.n_items), persistent=False)
            self.users = embedding(len(fit_users) + 1, dim)
            self.items = embedding(len(fit_items) + 1, dim)
            if mode == "din":
                categories = torch.tensor(data["item_category"], dtype=torch.long).reshape(-1)
                self.register_buffer("categories", categories, persistent=False)
                self.category = embedding(int(categories.max()) + 1, dim)
                self.activation = nn.Sequential(nn.Linear(dim * 4, dim * 2), nn.PReLU(), nn.Linear(dim * 2, 1))
                self.score = nn.Sequential(nn.Linear(dim * 3, dim * 2), nn.PReLU(), nn.Linear(dim * 2, 1))
            else:
                self.mlp_users = embedding(len(fit_users) + 1, dim)
                self.mlp_items = embedding(len(fit_items) + 1, dim)
                self.deep = nn.Sequential(nn.Linear(dim * 2, dim * 2), nn.ReLU(), nn.Linear(dim * 2, dim), nn.ReLU())
                self.score = nn.Linear(dim * 2, 1)

    @torch.no_grad()
    def refresh_item_cache(self, chunk=256):
        """Re-encode the catalog using current evaluation weights."""
        if self.mode in NEWS_MODES:
            if self.training:
                raise ValueError("Item cache is only valid for evaluation.")
            ids = torch.arange(self.n_items, device=self.user_pool.W.device)
            self.item_cache = torch.cat([self.encoder(batch) for batch in ids.split(chunk)])

    def clear_item_cache(self):
        self.item_cache = None

    def news_score(self, targets, history):
        valid = history.ne(0)
        if not self.training and self.item_cache is not None:
            candidate, seen = self.item_cache[targets], self.item_cache[history]
        else:
            ids, positions = torch.unique(torch.cat((targets, history.reshape(-1))), return_inverse=True)
            values = self.encoder(ids)
            candidate = values[positions[:len(targets)]]
            seen = values[positions[len(targets):]].reshape(*history.shape, -1)
        if self.mode == "nrms":
            seen = masked_attention(self.user_attention, seen, valid)
        return (candidate * masked_pool(self.user_pool, seen, valid)).sum(-1)

    def din_score(self, targets, history, users):
        valid = history.ne(0)
        return self.din_from_vectors(self.din_item_vectors(targets), self.din_item_vectors(history), valid, users)

    def din_item_vectors(self, items):
        return self.items(self.item_index[items]) + self.category(self.categories[items])

    def din_from_vectors(self, query, seen, valid, users):
        candidate = query[:, None].expand_as(seen)
        terms = torch.cat((seen, candidate, seen - candidate, seen * candidate), dim=-1)
        relevance = self.activation(terms).squeeze(-1) * valid
        interest = (relevance.unsqueeze(-1) * seen).sum(1)
        return self.score(torch.cat((query, interest, self.users(users)), dim=-1)).squeeze(-1)

    def forward(self, target_ids, history_ids, user_ids):
        if self.mode in NEWS_MODES:
            return self.news_score(target_ids, history_ids)
        users = mapped(user_ids, self.user_index)
        if self.mode == "din":
            return self.din_score(target_ids, history_ids, users)
        items = self.item_index[target_ids]
        gmf = self.users(users) * self.items(items)
        deep = self.deep(torch.cat((self.mlp_users(users), self.mlp_items(items)), dim=-1))
        return self.score(torch.cat((gmf, deep), dim=-1)).squeeze(-1)
