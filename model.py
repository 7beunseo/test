"""Metadata-only ERPR and matched recommendation backbones."""

from dataclasses import dataclass
import hashlib
from math import sqrt
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

DIM = 40
FOLDS = 5
TAU = 8.
LAPLACE = 1.
FIT_BLOCK_SLATES = 4096
MODELS = ("naml_pool", "nrms_pool", "din", "gru4rec")
POOLING = {"naml_pool": "naml", "nrms_pool": "nrms"}

# Native attention parameters are adapted from Recommenders, commit
# cc47866b0599721f8544d1cc850a5a1db091acb3. See THIRD_PARTY_LICENSE.txt.


def glorot(parameter):
    nn.init.xavier_uniform_(parameter)

class NativePool(nn.Module):
    def __init__(self, dimension, hidden):
        super().__init__()
        self.W = nn.Parameter(torch.empty(dimension, hidden))
        self.b = nn.Parameter(torch.zeros(hidden))
        self.q = nn.Parameter(torch.empty(hidden, 1))
        glorot(self.W)
        glorot(self.q)

    def forward(self, x):
        # The original uses exp/sum with Keras epsilon, not a masked softmax.
        weight = (torch.tanh(x @ self.W + self.b) @ self.q).squeeze(-1).exp()
        weight = weight / (weight.sum(-1, keepdim=True) + 1e-7)
        return (x * weight[..., None]).sum(-2)

class NativeSelfAttention(nn.Module):
    def __init__(self, dimension, heads, head_dim):
        super().__init__()
        self.heads, self.head_dim = heads, head_dim
        self.WQ = nn.Parameter(torch.empty(dimension, heads * head_dim))
        self.WK = nn.Parameter(torch.empty(dimension, heads * head_dim))
        self.WV = nn.Parameter(torch.empty(dimension, heads * head_dim))
        for parameter in (self.WQ, self.WK, self.WV):
            glorot(parameter)

    def forward(self, x):
        shape = (*x.shape[:-1], self.heads, self.head_dim)
        q, k, v = [(x @ weight).reshape(shape).transpose(1, 2)
                   for weight in (self.WQ, self.WK, self.WV)]
        attention = (q @ k.transpose(-1, -2) / math.sqrt(self.head_dim)).softmax(-1)
        return (attention @ v).transpose(1, 2).reshape(x.shape[0], x.shape[1], -1)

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

def embedding(size, dim):
    table = nn.Embedding(size, dim, padding_idx=0)
    with torch.no_grad():
        table.weight.normal_(std=.05)
        table.weight[0].zero_()
    return table

def fingerprint(*arrays):
    sha = hashlib.sha256()
    for array in arrays:
        values = np.ascontiguousarray(array)
        sha.update(str((values.shape, values.dtype.str)).encode("ascii"))
        sha.update(memoryview(values))
    return sha.hexdigest()

def owners_fold(users):
    return ((np.asarray(users, dtype=np.uint64) * 2654435761) & 0xffffffff) % FOLDS

def masked_weights(logits, present):
    masked = logits.float().masked_fill(~present, -1e9)
    return masked.softmax(-1).to(logits.dtype) * present


@dataclass(frozen=True)
class ChildPrevalence:
    values: np.ndarray
    item_codes: np.ndarray
    code_parents: np.ndarray
    diagnostics: dict

def _catalog(data):
    coarse, fine = (np.asarray(data[name], dtype=np.int64) for name in ("item_category", "item_subcategory"))
    if (coarse.ndim != 1 or not len(coarse) or fine.shape != coarse.shape or coarse[0] or fine[0]
            or np.any(coarse < 0) or np.any(fine < 0)
            or int(coarse.max()) >= np.iinfo(np.int64).max // (int(fine.max()) + 1)):
        raise ValueError("Expected aligned nonnegative primary and secondary item categories.")
    return coarse, fine

def _block_opportunity(panel, start, stop, coarse, item_codes, reader_fold, code_count, parent_width):
    rows = slice(panel.offsets[start], panel.offsets[stop])
    items, slates = panel.items[rows], panel.groups[rows] - start
    parents, codes = coarse[items], item_codes[items]
    parent_cells = slates * parent_width + parents
    known = codes > 0
    mixed_cells, index, slate_offers = np.unique(parent_cells[known], return_inverse=True, return_counts=True)
    clicked = parent_cells[(panel.labels[rows] > 0) & (parents > 0)]
    target = np.searchsorted(mixed_cells, clicked)
    valid = np.flatnonzero(target < len(mixed_cells))
    valid = valid[mixed_cells[target[valid]] == clicked[valid]]
    click_mass = np.bincount(target[valid], minlength=len(mixed_cells))
    expected = (click_mass / slate_offers)[index]
    keys = reader_fold[slates[known] + start] * code_count + codes[known]
    counts = np.bincount(keys, weights=expected, minlength=FOLDS * code_count).reshape(FOLDS, code_count)
    if not np.isclose(counts.sum(), len(valid), rtol=1e-12, atol=1e-12):
        raise ValueError("Uniform ERPR expected child mass did not preserve available primary clicks.")
    return counts, len(clicked), len(valid)

def fit_child_prevalence(data, fit_panel):
    """Estimate fold-excluded exposure expectation q(child | primary) on FIT.

    Each slate's clicked mass under a known primary is spread uniformly over
    the offered candidates with known children under that primary. Repeated
    offers count as occurrences. Only positive expected mass receives the
    fixed add-one smoothing. Unsupported cells have exactly zero rate.
    """
    coarse, fine = _catalog(data)
    known = (coarse > 0) & (fine > 0)
    width = int(fine.max()) + 1
    keys, index = np.unique(coarse[known] * width + fine[known], return_inverse=True)
    item_codes = np.zeros(coarse.shape, dtype=np.int64)
    item_codes[known] = index + 1
    code_parents = np.r_[np.int64(0), keys // width]
    parent_codes = np.unique(code_parents, return_inverse=True)[1]
    code_count = len(code_parents)
    parent_width = int(coarse.max()) + 1
    by_fold = np.zeros((FOLDS, code_count), dtype=np.float64)
    reader_fold = owners_fold(fit_panel.users).astype(np.int64)
    known_clicks, eligible_clicks = 0, 0
    for start in range(0, len(reader_fold), FIT_BLOCK_SLATES):
        stop = min(start + FIT_BLOCK_SLATES, len(reader_fold))
        counts, seen, eligible = _block_opportunity(
            fit_panel, start, stop, coarse, item_codes, reader_fold, code_count, parent_width)
        by_fold += counts
        known_clicks += seen
        eligible_clicks += eligible

    values = np.zeros(by_fold.shape, dtype=np.float32)
    expected_masses = []
    for held in range(FOLDS):
        expected = by_fold[np.arange(FOLDS) != held].sum(axis=0)
        smoothed = np.where(expected > 0., expected + LAPLACE, 0.)
        denominator = np.bincount(parent_codes, weights=smoothed)[parent_codes]
        values[held] = np.divide(smoothed, denominator, out=np.zeros_like(smoothed), where=denominator > 0.)
        expected_masses.append(float(expected.sum()))
    diagnostics = dict(
        tau=TAU, laplace=LAPLACE, fit_reader_folds=FOLDS,
        primary_click_rows=known_clicks, eligible_primary_click_rows=eligible_clicks,
        known_child_codes=code_count - 1,
        positive_child_codes_by_fold=np.count_nonzero(values, axis=1).tolist(),
        expected_click_mass_by_fold=expected_masses,
        catalogue_sha256=fingerprint(coarse, fine), child_prevalence_sha256=fingerprint(values, item_codes, code_parents),
    )
    return ChildPrevalence(values, item_codes, code_parents, diagnostics)

def _reader_folds(users):
    # The negative representative is congruent modulo 2**32 and cannot
    # overflow int64 after clearing the upper bits of each input reader ID.
    lower_bits = users.to(torch.long).bitwise_and(0xFFFFFFFF)
    return (lower_bits * -1640531535).bitwise_and(0xFFFFFFFF).remainder(FOLDS)

class MetadataRecommender(nn.Module):
    """Use shared ID tables in each scorer, with an optional learned ERPR residual."""

    def strength(self):
        if self.mode == "base":
            return next(self.parameters()).new_zeros(())
        return F.softplus(self.raw_strength)

    def _evidence(self, history, items, users, mask, clicked, candidates):
        history_codes, candidate_codes = self.item_child_codes[history], self.item_child_codes[items]
        history_parents = self.child_parents[history_codes]
        candidate_parents = self.child_parents[candidate_codes]
        same_parent = (candidate_parents.unsqueeze(-1) == history_parents.unsqueeze(1)) & (history_codes[:, None] > 0)
        same_child = same_parent & (candidate_codes.unsqueeze(-1) == history_codes.unsqueeze(1))
        if self.mode == "erpr":
            logits = torch.bmm(self.query(candidates), self.key(clicked).transpose(1, 2)) * self.projection_scale
            gate = 2. * torch.sigmoid(logits)
            parent_mass = (gate * same_parent).sum(dim=-1)
            child_mass = (gate * same_child).sum(dim=-1)
        else:
            parent_mass = same_parent.sum(dim=-1).to(candidates.dtype)
            child_mass = same_child.sum(dim=-1).to(candidates.dtype)
        prior = self.child_rates[_reader_folds(users)[:, None], candidate_codes]
        supported = mask & prior.gt(0.) & parent_mass.gt(0.)
        denominator = torch.where(supported, prior, 1.)
        evidence = torch.log1p(child_mass / (TAU * denominator)) - torch.log1p(parent_mass / TAU)
        return evidence.masked_fill(~supported, 0.), supported

    def history_pool(self, history, visible):
        if self.name == "nrms":
            history = masked_attention(self.attention, history, visible)
        logits = (torch.tanh(history @ self.pool.W + self.pool.b) @ self.pool.q).squeeze(-1)
        return history, masked_weights(logits, visible)

    @torch.no_grad()
    def prepare_cache(self):
        device = next(self.parameters()).device
        chunks = torch.arange(self.size, device=device).split(256)
        self.cache = torch.cat([self.article_encoder(ids) for ids in chunks])
        self.cache[0].zero_()
        return self.cache

    def encode_batch(self, history, items):
        if self.cache is not None and not self.training:
            return self.cache[history], self.cache[items]
        ids, inverse = torch.unique(torch.cat((history.reshape(-1), items.reshape(-1))), return_inverse=True)
        values = self.article_encoder(ids)
        return values[inverse[:history.numel()]].reshape(*history.shape, DIM), values[inverse[history.numel():]].reshape(*items.shape, DIM)

    def __init__(self, inputs, architecture, rates=None, *, mode="base", projection_dim=12, initial_strength=.05):
        super().__init__()
        if architecture not in MODELS or mode not in ("base", "erpr", "erpr_fixed"):
            raise ValueError("Unknown registered metadata-only architecture or ablation.")
        if mode != "base" and rates is None:
            raise ValueError("ERPR needs the fold-excluded uniform FIT opportunity table.")
        coarse = np.asarray(inputs["item_category"], dtype=np.int64)
        fine = np.asarray(inputs["item_subcategory"], dtype=np.int64)
        fitted = np.asarray(inputs["seen_items"], dtype=np.int64)
        self.name = POOLING.get(architecture, architecture)
        self.mode = mode
        self.size = len(coarse)
        self.cache = None
        self.register_buffer("item_index", fit_index(fitted, self.size), persistent=False)
        self.register_buffer("primary_index", torch.from_numpy(coarse), persistent=False)
        self.register_buffer("secondary_index", torch.from_numpy(fine), persistent=False)
        self.items = embedding(len(fitted) + 1, DIM)
        self.primary = embedding(int(coarse.max()) + 1, DIM)
        self.secondary = embedding(int(fine.max()) + 1, DIM)
        if architecture in POOLING:
            self.pool = NativePool(DIM, DIM)
            if self.name == "nrms":
                self.attention = NativeSelfAttention(DIM, 20, DIM // 20)
        elif self.name == "gru4rec":
            self.gru = nn.GRU(DIM, DIM, batch_first=True, bias=False)
        elif self.name == "din":
            self.activation = nn.Sequential(nn.Linear(DIM * 4, DIM * 2), nn.PReLU(), nn.Linear(DIM * 2, 1))
            self.scorer = nn.Sequential(nn.Linear(DIM * 2, DIM * 2), nn.PReLU(), nn.Linear(DIM * 2, 1))
        if mode != "base":
            self.register_buffer("child_rates", torch.tensor(rates.values), persistent=False)
            self.register_buffer("item_child_codes", torch.tensor(rates.item_codes), persistent=False)
            self.register_buffer("child_parents", torch.tensor(rates.code_parents), persistent=False)
            self.raw_strength = nn.Parameter(torch.expm1(torch.tensor(initial_strength)).log())
        if mode == "erpr":
            with torch.random.fork_rng(devices=[]):
                self.query = nn.Linear(DIM, projection_dim, bias=False)
                self.key = nn.Linear(DIM, projection_dim, bias=False)
                nn.init.zeros_(self.query.weight)
            self.projection_scale = projection_dim ** -.5

    def article_encoder(self, ids):
        return self.items(self.item_index[ids]) + self.primary(self.primary_index[ids]) + self.secondary(self.secondary_index[ids])

    def forward(self, history, items, users, mask, weights=False, *, disabled=False):
        clicked, candidate = self.encode_batch(history, items)
        visible = history.ne(0)
        attention = None
        if self.name == "din":
            seen = clicked[:, None].expand(-1, items.shape[1], -1, -1)
            query = candidate[:, :, None].expand_as(seen)
            terms = torch.cat((seen, query, seen - query, seen * query), dim=-1)
            attention = self.activation(terms).squeeze(-1) * visible[:, None]
            profile = (attention[..., None] * seen).sum(dim=2)
            score = self.scorer(torch.cat((candidate, profile), dim=-1)).squeeze(-1)
        elif self.name == "gru4rec":
            _, state = self.gru(clicked)
            score = (candidate * state[-1, :, None]).sum(-1)
        else:
            encoded, pool = self.history_pool(clicked, visible)
            profile = (encoded * pool[..., None]).sum(1)
            score = (candidate * profile[:, None]).sum(-1)
            attention = pool[:, None].expand(-1, items.shape[1], -1)
        if self.mode != "base" and not disabled:
            evidence, supported = self._evidence(history, items, users, mask, clicked, candidate)
            score = torch.where(supported, score + self.strength() * evidence, score)
        if weights and attention is None:
            raise ValueError("GRU4Rec does not have attention weights.")
        return score.masked_fill(~mask, 0.), attention if weights else None
