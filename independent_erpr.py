"""Independent metadata recommendation with causal history and ERPR decoding."""

from math import log, sqrt

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


WIDTH = 40
DILATIONS = (1, 3)
BOUNDARIES = (.5, 1., 2.)
STATE_PRIOR = (.25, .5, .25)
GAIN_INITIAL = .05
MODES = ("base", "erpr", "ssl_base", "ssl_erpr")


class ItemFields(nn.Module):
    """Combine learned item identity and the two levels of item taxonomy."""

    def __init__(self, inputs, width):
        super().__init__()
        expected = {"item_category", "item_subcategory", "seen_items"}
        if set(inputs) != expected:
            raise ValueError("The independent item encoder accepts numeric metadata only.")
        primary, child = (np.asarray(inputs[key]) for key in ("item_category", "item_subcategory"))
        seen = np.asarray(inputs["seen_items"])
        if (any(v.dtype != np.int64 or v.ndim != 1 for v in (primary, child, seen))
                or not len(primary) or primary.shape != child.shape or primary[0] or child[0]
                or min(primary.min(), child.min()) < 0
                or (len(seen) and (seen.min() <= 0 or seen.max() >= len(primary)
                                  or not np.all(seen[1:] > seen[:-1])))):
            raise ValueError("Item and topic IDs must correspond to the authenticated FIT catalogue.")

        identity = np.zeros(len(primary), dtype=np.int64)
        identity[seen] = np.arange(1, len(seen) + 1)
        self.register_buffer("identity", torch.from_numpy(identity), persistent=False)
        self.register_buffer("primary_codes", torch.from_numpy(primary), persistent=False)
        self.register_buffer("child_codes", torch.from_numpy(child), persistent=False)
        self.item = nn.Embedding(len(seen) + 1, width, padding_idx=0)
        self.topic = nn.Embedding(int(primary.max()) + 1, width, padding_idx=0)
        self.child = nn.Embedding(int(child.max()) + 1, width, padding_idx=0)
        self.fusion = nn.Linear(3 * width, 2 * width, bias=False)
        self.norm = nn.LayerNorm(width)
        for table in (self.item, self.topic, self.child):
            nn.init.normal_(table.weight, std=.05)
            with torch.no_grad():
                table.weight[0].zero_()

    def forward(self, items):
        identity = self.item(self.identity[items])
        primary = self.topic(self.primary_codes[items])
        child = self.child(self.child_codes[items])
        fused = F.glu(self.fusion(torch.cat((identity, primary, child), dim=-1)))
        return self.norm(fused + primary).masked_fill(items.eq(0).unsqueeze(-1), 0.)


class CausalBlock(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.left = 2 * dilation
        self.temporal = nn.Conv1d(width, width, kernel_size=3, dilation=dilation, groups=width)
        self.mix = nn.Linear(width, 2 * width)
        self.norm = nn.LayerNorm(width)

    def forward(self, states, visible):
        signal = self.temporal(F.pad(states.transpose(1, 2), (self.left, 0))).transpose(1, 2)
        return self.norm(states + F.glu(self.mix(signal))).masked_fill(~visible.unsqueeze(-1), 0.)


class HistoryEncoder(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layers = nn.ModuleList(CausalBlock(width, dilation) for dilation in DILATIONS)

    def forward(self, embedded, visible):
        # Some source tapes align clicks at the right. Pack them left before the
        # convolutions so any combination of padding leaves click spacing intact.
        order = torch.arange(visible.size(1), device=visible.device)
        perm = torch.argsort(order + (~visible) * visible.size(1), dim=1)
        packed = visible.gather(1, perm)
        states = embedded.gather(1, perm.unsqueeze(-1).expand_as(embedded))
        for layer in self.layers:
            states = layer(states, packed)
        return torch.zeros_like(states).scatter(1, perm.unsqueeze(-1).expand_as(states), states)


class OpportunityPosterior(nn.Module):
    """Infer low, typical or high affinity from weighted topic observations."""

    def __init__(self, rates):
        super().__init__()
        table = torch.as_tensor(rates.values, dtype=torch.float32)
        if (table.ndim != 2 or not torch.isfinite(table).all() or table.min() < 0 or table.max() > 1):
            raise ValueError("ERPR opportunity must consist of FIT probabilities.")
        self.num_folds = int(table.shape[0])
        supported = table.gt(0.) & table.lt(1.)
        logits = torch.logit(torch.where(supported, table, .5))
        states = logits.unsqueeze(-1) + torch.tensor(BOUNDARIES).log()
        for key, value in {
            "codes": torch.as_tensor(rates.item_codes, dtype=torch.long),
            "parents": torch.as_tensor(rates.code_parents, dtype=torch.long),
            "supported": supported,
            "log_hit": F.logsigmoid(states),
            "log_miss": F.logsigmoid(-states),
            "log_state_prior": torch.tensor(STATE_PRIOR).log(),
        }.items():
            self.register_buffer(key, value, persistent=False)
        self.raw_gain = nn.Parameter(torch.tensor(log(np.expm1(GAIN_INITIAL))))

    def strength(self):
        return F.softplus(self.raw_gain)

    def forward(self, history, candidates, users, visible, attention):
        seen = self.codes[history]
        offered = self.codes[candidates]
        parent = self.parents[offered]
        same_parent = (parent.unsqueeze(-1) == self.parents[seen].unsqueeze(1)) & seen[:, None].gt(0)
        same_child = same_parent & (offered.unsqueeze(-1) == seen.unsqueeze(1))
        # Uniform history attention gives each real click one unit of evidence.
        # The decoder can instead move that mass toward more relevant history.
        mass = attention * visible.sum(dim=1)[:, None, None]
        hits = (mass * same_child).sum(-1)
        misses = (mass * (same_parent & ~same_child)).sum(-1)
        lower_bits = users.bitwise_and(0xFFFFFFFF)
        fold = (lower_bits * -1640531535).bitwise_and(0xFFFFFFFF).remainder(self.num_folds)
        idx = (fold[:, None], offered)
        log_hit, log_miss = self.log_hit[idx], self.log_miss[idx]
        log_posterior = F.log_softmax(
            self.log_state_prior + hits.unsqueeze(-1) * log_hit + misses.unsqueeze(-1) * log_miss,
            dim=-1,
        )
        anchor = torch.logsumexp(self.log_state_prior + log_hit, dim=-1)
        predicted = torch.logsumexp(log_posterior + log_hit, dim=-1)
        return torch.where(self.supported[idx] & (hits + misses).gt(0.), predicted - anchor, 0.)


class IndependentERPR(nn.Module):
    """Train item fields, causal click states and the candidate decoder jointly."""

    name = "independent_erpr"

    def __init__(self, inputs, rates=None, *, mode="erpr"):
        super().__init__()
        if mode not in MODES or ((rates is not None) != mode.endswith("erpr")):
            raise ValueError("ERPR opportunity is required exactly for the registered correction arms.")
        self.items = ItemFields(inputs, WIDTH)
        self.history = HistoryEncoder(WIDTH)
        self.query = nn.Linear(WIDTH, WIDTH, bias=False)
        self.key = nn.Linear(WIDTH, WIDTH, bias=False)
        self.value = nn.Linear(WIDTH, WIDTH, bias=False)
        self.item_logit = nn.Linear(WIDTH, 1, bias=False)
        self.erpr = None if rates is None else OpportunityPosterior(rates)
        self.topic_head = nn.Linear(WIDTH, self.items.topic.num_embeddings - 1) if mode.startswith("ssl_") else None

    def prepare_cache(self):
        """Use the same streaming item encoder at FIT, VALID and TEST."""

    def history_states(self, history):
        return self.history(self.items(history), history.ne(0))

    def forward(self, history, items, users, mask, weights=False):
        visible = history.ne(0)
        clicked, candidates = self.history_states(history), self.items(items)
        query = self.query(candidates)
        compatibility = torch.bmm(query, self.key(clicked).transpose(1, 2)) / sqrt(WIDTH)
        compatibility = compatibility.masked_fill(~visible[:, None], torch.finfo(compatibility.dtype).min)
        attention = F.softmax(compatibility, dim=-1) * visible[:, None]
        context = torch.bmm(attention, self.value(clicked))
        scores = (query * context).sum(dim=-1) / sqrt(WIDTH) + self.item_logit(candidates).squeeze(-1)
        if self.erpr is not None:
            scores = scores + self.erpr.strength() * self.erpr(history, items, users, visible, attention)
        scores = scores.masked_fill(~mask, 0.)
        return scores, attention.masked_fill(~mask.unsqueeze(-1), 0.) if weights else None

    def auxiliary(self, history):
        if self.topic_head is None:
            return self.item_logit.weight.new_zeros(()), 0
        pos = torch.arange(history.size(1), device=history.device)
        last = torch.where(history.ne(0), pos, -1).amax(dim=1)
        target = self.items.primary_codes[history.gather(1, last.clamp_min(0)[:, None]).squeeze(1)]
        prefix = (pos < last[:, None]) & self.items.identity[history].ne(0)
        eligible = target.gt(0) & (prefix.sum(dim=1) >= 2)
        rows = history.masked_fill(~prefix, 0)[eligible]
        if not rows.size(0):
            return self.item_logit.weight.new_zeros(()), 0
        previous = torch.where(rows.ne(0), pos, -1).amax(dim=1)
        states = self.history_states(rows)
        vectors = states[torch.arange(len(rows), device=rows.device), previous]
        return F.cross_entropy(self.topic_head(vectors), target[eligible] - 1), len(rows)
