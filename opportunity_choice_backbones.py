"""Published recommender architectures adapted to the common numeric slate objective.

All weights start from scratch. The input encoder is the same numeric
parameterization as in OpportunityChoice, with separate parameters per fit.
The comparison preserves each method's history mechanism and score head;
training targets use the matched FIT slates instead of the original papers'
losses and extra features. DIEN uses GRU extraction and AUGRU evolution
under that objective.
"""

from math import sqrt

import torch
from torch import nn
from torch.nn import functional as F

from opportunity_choice import ItemEncoder, WIDTH


MODELS = ("gru4rec", "sasrec", "din", "dien")
PAPERS = {
    "gru4rec": "https://arxiv.org/abs/1511.06939",
    "sasrec": "https://arxiv.org/abs/1808.09781",
    "din": "https://arxiv.org/abs/1706.06978",
    "dien": "https://arxiv.org/abs/1809.03672",
}
MAX_POSITION = 512
ATTENTION_DROPOUT = .1


def packed_history(embedded, present):
    positions = torch.arange(present.size(1), device=present.device)
    order = (positions + (~present).long() * present.size(1)).argsort(dim=1)
    mask = present.gather(dim=1, index=order)
    return embedded.gather(1, order.unsqueeze(-1).expand_as(embedded)), mask, order


def last_state(states, present):
    positions = torch.arange(present.size(1), device=present.device)
    index = torch.where(present, positions, -1).amax(dim=1)
    state = states.gather(1, index[:, None, None].clamp_min(0).expand(-1, 1, states.size(-1))).squeeze(1)
    return state.masked_fill(index[:, None].lt(0), 0.), index


class GRU4Rec(nn.Module):
    """A recurrent session state and a next-item score head."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.GRU(WIDTH, WIDTH, batch_first=True)
        self.bias = nn.Linear(WIDTH, 1, bias=False)

    def forward(self, history, recent, candidates, weights):
        packed, present, _ = packed_history(history, recent)
        if packed.size(1):
            profile, _ = last_state(self.encoder(packed)[0], present)
        else:
            profile = candidates.new_zeros((candidates.size(0), WIDTH))
        logits = torch.bmm(candidates, profile.unsqueeze(-1)).squeeze(-1) / sqrt(WIDTH) + self.bias(candidates).squeeze(-1)
        attention = None
        if weights:
            # The terminal GRU state represents the whole prefix. It has no
            # separate learned per-click attention weights.
            attention = candidates.new_zeros((*candidates.shape[:2], recent.size(1)))
        return logits, attention


class SelfAttentionBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Linear(WIDTH, WIDTH)
        self.key = nn.Linear(WIDTH, WIDTH)
        self.value = nn.Linear(WIDTH, WIDTH)
        self.before_attention = nn.LayerNorm(WIDTH)
        self.before_ffn = nn.LayerNorm(WIDTH)
        self.ffn = nn.Sequential(nn.Linear(WIDTH, 2 * WIDTH), nn.ReLU(),
                                 nn.Dropout(ATTENTION_DROPOUT), nn.Linear(2 * WIDTH, WIDTH))
        self.dropout = nn.Dropout(ATTENTION_DROPOUT)

    def forward(self, history, attended, present):
        normalized = self.before_attention(history)
        compatibility = torch.bmm(self.query(normalized), self.key(normalized).transpose(1, 2)) / sqrt(WIDTH)
        compatibility = compatibility.masked_fill(~attended, torch.finfo(compatibility.dtype).min)
        attention = compatibility.softmax(dim=-1).masked_fill(~attended, 0.)
        context = torch.bmm(self.dropout(attention), self.value(normalized))
        residual = history + self.dropout(context)
        updated = (residual + self.dropout(self.ffn(self.before_ffn(residual)))).masked_fill(~present[..., None], 0.)
        return updated, attention


class SASRec(nn.Module):
    """Two causal self-attention blocks with learned click positions."""

    def __init__(self):
        super().__init__()
        self.positions = nn.Embedding(MAX_POSITION + 1, WIDTH, padding_idx=0)
        self.blocks = nn.ModuleList((SelfAttentionBlock(), SelfAttentionBlock()))
        self.norm = nn.LayerNorm(WIDTH)
        self.dropout = nn.Dropout(ATTENTION_DROPOUT)
        self.bias = nn.Linear(WIDTH, 1, bias=False)

    def forward(self, history, present, candidates, weights):
        length = history.size(1)
        if length > MAX_POSITION:
            raise ValueError(f"SASRec supports at most {MAX_POSITION} click positions.")
        weight = None
        if length:
            positions = present.long().cumsum(1).masked_fill(~present, 0)
            hidden = self.dropout(history + self.positions(positions))
            causal = torch.ones((length, length), device=history.device, dtype=torch.bool).tril()
            attended = causal & present[:, None] & present[:, :, None]
            for block in self.blocks:
                hidden, attention = block(hidden, attended, present)
            profile, index = last_state(self.norm(hidden), present)
            if weights:
                last = attention.gather(1, index.clamp_min(0)[:, None, None].expand(-1, 1, length))
                weight = last.expand(-1, candidates.size(1), -1)
        else:
            profile = candidates.new_zeros((candidates.size(0), WIDTH))
            if weights:
                weight = candidates.new_zeros((*candidates.shape[:2], 0))
        logits = torch.bmm(candidates, profile.unsqueeze(-1)).squeeze(-1) / sqrt(WIDTH) + self.bias(candidates).squeeze(-1)
        return logits, weight


class LocalActivation(nn.Module):
    """An MLP on the candidate, history and their elementwise interaction."""

    def __init__(self):
        super().__init__()
        hidden = WIDTH // 2
        self.target = nn.Linear(WIDTH, hidden)
        self.history = nn.Linear(WIDTH, hidden, bias=False)
        self.product = nn.Linear(WIDTH, hidden, bias=False)
        self.score = nn.Sequential(nn.PReLU(), nn.Linear(hidden, hidden // 2),
                                   nn.PReLU(), nn.Linear(hidden // 2, 1))

    def forward(self, candidates, history):
        interaction = candidates[:, :, None] * history[:, None]
        represented = self.target(candidates)[:, :, None] + self.history(history)[:, None] + self.product(interaction)
        return self.score(represented).squeeze(-1)


class ClickTower(nn.Module):
    def __init__(self):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(4 * WIDTH, 2 * WIDTH), nn.PReLU(), nn.Linear(2 * WIDTH, WIDTH),
                                   nn.PReLU(), nn.Linear(WIDTH, 1))

    def forward(self, target, user):
        return self.score(torch.cat((target, user, target - user, target * user), dim=-1)).squeeze(-1)


class DIN(nn.Module):
    """Candidate-conditioned local activation and unnormalized history pooling."""

    def __init__(self):
        super().__init__()
        self.local = LocalActivation()
        self.tower = ClickTower()

    def forward(self, history, present, candidates, weights):
        attention = self.local(candidates, history).masked_fill(~present[:, None], 0.)
        profile = torch.bmm(attention, history)
        return self.tower(candidates, profile), attention if weights else None


class AttentionalUpdateGRU(nn.Module):
    """AUGRU with a candidate-specific scalar attention on each update gate."""

    def __init__(self):
        super().__init__()
        self.click_gates = nn.Linear(WIDTH, 3 * WIDTH)
        self.state_gates = nn.Linear(WIDTH, 2 * WIDTH, bias=False)
        self.state_candidate = nn.Linear(WIDTH, WIDTH, bias=False)

    def forward(self, interests, attention):
        state = interests.new_zeros((*attention.shape[:2], WIDTH))
        gates = self.click_gates(interests)
        for step in range(interests.size(1)):
            xr, xu, xn = gates[:, step, None].chunk(3, dim=-1)
            hr, hu = self.state_gates(state).chunk(2, dim=-1)
            reset = (xr + hr).sigmoid()
            update = (xu + hu).sigmoid() * attention[:, :, step, None]
            candidate = torch.tanh(xn + self.state_candidate(reset * state))
            state = (1. - update) * state + update * candidate
        return state


class DIEN(nn.Module):
    """Extract GRU interests and evolve them separately for each candidate."""

    def __init__(self):
        super().__init__()
        self.extract = nn.GRU(WIDTH, WIDTH, batch_first=True)
        self.local = LocalActivation()
        self.evolve = AttentionalUpdateGRU()
        self.tower = ClickTower()

    def forward(self, history, recent, candidates, weights):
        packed, present, order = packed_history(history, recent)
        if packed.size(1):
            interests = self.extract(packed)[0]
            raw_attention = self.local(candidates, interests)
            raw_attention = raw_attention.masked_fill(~present[:, None], torch.finfo(raw_attention.dtype).min)
            attention = raw_attention.softmax(-1).masked_fill(~present[:, None], 0.)
            profile = self.evolve(interests, attention)
        else:
            profile = torch.zeros_like(candidates)
            attention = candidates.new_zeros((*candidates.shape[:2], 0))
        if weights:
            original_order = order.argsort(dim=1)[:, None].expand_as(attention)
            return self.tower(candidates, profile), attention.gather(2, original_order)
        return self.tower(candidates, profile), None


class PaperBackbone(nn.Module):
    """Common predictor interface for separately initialized paper adaptations."""

    def __init__(self, inputs, name):
        super().__init__()
        if name not in MODELS:
            raise ValueError(f"Unregistered numeric comparison model: {name}")
        self.name = name
        self.items = ItemEncoder(inputs, WIDTH)
        self.scorer = {"gru4rec": GRU4Rec, "sasrec": SASRec, "din": DIN, "dien": DIEN}[name]()

    def prepare_cache(self):
        """Reuse the regular numeric embedding path at inference."""

    def forward(self, history, items, users, mask, weights=False):
        scores, attention = self.scorer(self.items(history), history.ne(0), self.items(items), weights)
        present = mask.bool() & items.ne(0)
        if attention is not None:
            attention = attention.masked_fill(~present.unsqueeze(-1), 0.)
        return scores.masked_fill(~present, 0.), attention
