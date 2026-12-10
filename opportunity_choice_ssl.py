"""Opportunity-conditioned latent choice, trained jointly from numeric clicks."""

from math import sqrt

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


WIDTH = 48
STATES = 4
ANGULAR_SCALE = 4.
SSL_WEIGHT = .1
SSL_MIN_PREFIX = 2


def deterministic_prefix_sum(values, dim=-1):
    """Inclusive floating-point scan with the same fixed addition tree on every run."""
    prefix = values.movedim(dim, -1)
    stride = 1
    while stride < prefix.size(-1):
        shifted = torch.cat((torch.zeros_like(prefix[..., :stride]), prefix[..., :-stride]), dim=-1)
        prefix = prefix + shifted
        stride *= 2
    return prefix.movedim(-1, dim)


def masked_history_prefix(history, identity_codes, topic_targets):
    """Mask the last FIT-known topic click and all later history positions."""
    if not history.size(1):
        return history[:0], history.new_empty((0,))
    columns = torch.arange(history.size(1), device=history.device)
    known_items = identity_codes[history].gt(0)
    labels = topic_targets[history]
    eligible_target = known_items & labels.ge(0)
    last = torch.where(eligible_target, columns, -1).amax(dim=1)
    target = labels.gather(1, last.clamp_min(0)[:, None]).squeeze(1)
    earlier = known_items & (columns < last[:, None])
    keep = (last >= 0) & (earlier.sum(1) >= SSL_MIN_PREFIX)
    return history.masked_fill(~earlier, 0)[keep], target[keep]


class ItemEncoder(nn.Module):
    """Represent seen identities and shared taxonomy, including unseen items."""

    def __init__(self, inputs, width):
        super().__init__()
        fields = ("item_category", "item_subcategory", "seen_items")
        if set(inputs) != set(fields):
            raise ValueError("OpportunityChoice only accepts the authenticated numeric catalog.")
        category, subtype, seen = (np.asarray(inputs[field]) for field in fields)
        if (any(array.dtype != np.int64 or array.ndim != 1 for array in (category, subtype, seen))
                or not category.size or category.shape != subtype.shape or category[0] or subtype[0]
                or min(category.min(), subtype.min()) < 0
                or (seen.size and (seen[0] <= 0 or seen[-1] >= category.size
                                   or not np.all(seen[1:] > seen[:-1])))):
            raise ValueError("The numeric taxonomy, padding item or FIT identity list is invalid.")
        identity = np.zeros(category.size, dtype=np.int64)
        identity[seen] = np.arange(1, seen.size + 1)
        self.register_buffer("identity_codes", torch.from_numpy(identity), persistent=False)
        self.register_buffer("category_codes", torch.from_numpy(category), persistent=False)
        self.register_buffer("subtype_codes", torch.from_numpy(subtype), persistent=False)
        self.identity = nn.Embedding(seen.size + 1, width, padding_idx=0)
        self.category = nn.Embedding(int(category.max()) + 1, width)
        self.subtype = nn.Embedding(int(subtype.max()) + 1, width)
        self.metadata = nn.Linear(2 * width, width)
        self.identity_gate = nn.Linear(width, width)
        self.norm = nn.LayerNorm(width)
        nn.init.normal_(self.identity.weight, std=.15)
        nn.init.normal_(self.category.weight, std=.15)
        nn.init.normal_(self.subtype.weight, std=.15)
        with torch.no_grad():
            self.identity.weight[0].zero_()

    def forward(self, items):
        metadata = torch.cat((self.category(self.category_codes[items]), self.subtype(self.subtype_codes[items])), -1)
        metadata = F.gelu(self.metadata(metadata))
        identity = self.identity(self.identity_codes[items]) * torch.sigmoid(self.identity_gate(metadata))
        return self.norm(metadata + identity).masked_fill(items.eq(0).unsqueeze(-1), 0.)


class HistoryStates(nn.Module):
    """Update a learned state prior with causal click evidence."""

    def __init__(self, width):
        super().__init__()
        self.state_vectors = nn.Parameter(torch.empty(STATES, width))
        nn.init.normal_(self.state_vectors, std=.3)
        self.prior_logits = nn.Parameter(torch.zeros(STATES))
        self.prefix = nn.Linear(2 * width, width)
        self.token_norm = nn.LayerNorm(width)
        self.evidence = nn.Linear(width, width, bias=False)
        self.state_norm = nn.LayerNorm(width)
        self.evidence_scale = sqrt(width)

    def click_tokens(self, embedded, present):
        count = present.cumsum(dim=1).clamp_min(1).unsqueeze(-1)
        prefix_mean = deterministic_prefix_sum(embedded, dim=1) / count
        transition = F.gelu(self.prefix(torch.cat((embedded, prefix_mean), dim=-1)))
        return self.token_norm(embedded + transition).masked_fill(~present.unsqueeze(-1), 0.)

    def forward(self, embedded, present):
        tokens = self.click_tokens(embedded, present)
        age = present.flip(1).cumsum(dim=1).flip(1).clamp_min(1)
        recency = age.to(tokens.dtype).rsqrt()
        evidence = torch.matmul(self.evidence(tokens), self.state_vectors.T).transpose(1, 2) / self.evidence_scale
        log_posterior = F.log_softmax(self.prior_logits + (evidence * (recency * present)[:, None]).sum(-1), -1)
        logits = (evidence + recency.log()[:, None]).masked_fill(~present[:, None], torch.finfo(evidence.dtype).min)
        attention = logits.softmax(dim=-1) * present[:, None]
        state = self.state_norm(self.state_vectors + torch.bmm(attention, tokens))
        return log_posterior, state, attention


def within_category(logits, categories, present):
    """Return item log probabilities within category and log opportunity counts."""
    sorted_categories, order = categories.sort(dim=-1, stable=True)
    start = torch.searchsorted(sorted_categories, categories)
    end = torch.searchsorted(sorted_categories, categories, right=True)
    log_count = (end - start).clamp_min(1).to(logits.dtype).log()

    # Group totals from the same stable sort and prefix sum give each duplicate
    # category the same denominator without a dense candidate-by-category map
    # or nondeterministic floating-point scatter additions on CUDA.
    ordered = logits.masked_fill(~present[:, None], -torch.inf).gather(
        dim=2, index=order[:, None].expand_as(logits))
    mass = deterministic_prefix_sum(ordered.double().exp())
    cumulative = torch.cat((torch.zeros_like(mass[..., :1]), mass), dim=-1)
    starts = start[:, None].expand_as(logits)
    ends = end[:, None].expand_as(logits)
    total = cumulative.gather(2, ends) - cumulative.gather(2, starts)
    denominator = torch.where(present[:, None], total, 1.)
    return logits - denominator.log().to(logits.dtype), log_count


class OpportunityChoice(nn.Module):
    """Rank with a single exposure-conditioned mixture of choice distributions.

    For a slate A with offered count n_c in category c, state z and causal
    history H, the decoder implements

      q(z | H) = normalize_z(prior_z * product_t exp(r_t * evidence_tz))
      P(c | z,H,A) = n_c exp(category_utility_zc)
                     / sum_d n_d exp(category_utility_zd)
      P(i | c,z,H,A) = exp(item_utility_zi)
                       / sum_{j in A : category_j = c} exp(item_utility_zj)
      P(i | H,A) = sum_z q(z | H) P(c_i | z,H,A) P(i | c_i,z,H,A).

    The prior, evidence and utilities share the jointly fitted item and
    history representation. Opportunity refers to actual candidate
    occurrences supplied to the likelihood. Invalid slots have no mass.
    """

    name = "opportunity_choice"

    def __init__(self, inputs):
        super().__init__()
        self.items = ItemEncoder(inputs, WIDTH)
        self.history = HistoryStates(WIDTH)
        self.category_choice = nn.Linear(WIDTH, WIDTH, bias=False)
        self.item_choice = nn.Linear(WIDTH, WIDTH, bias=False)
        known = self.items.identity_codes.gt(0) & self.items.category_codes.gt(0)
        categories = torch.unique(self.items.category_codes[known], sorted=True)
        category_targets = torch.full((self.items.category.num_embeddings,), -1, dtype=torch.long)
        category_targets[categories] = torch.arange(len(categories))
        self.register_buffer("ssl_categories", categories, persistent=False)
        self.register_buffer("ssl_topic_targets", category_targets[self.items.category_codes], persistent=False)

    def prepare_cache(self):
        """All embeddings are looked up only for present items."""

    def auxiliary(self, history):
        """Predict the hidden click's topic with shared history and category decoder weights."""
        prefix, targets = masked_history_prefix(history, self.items.identity_codes, self.ssl_topic_targets)
        if not targets.numel():
            return self.category_choice.weight.new_zeros(()), 0
        log_posterior, state, _ = self.history(self.items(prefix), prefix.ne(0))
        query = F.normalize(self.category_choice(state), dim=-1)
        topics = F.normalize(self.items.category(self.ssl_categories), dim=-1)
        utility = ANGULAR_SCALE * torch.matmul(query, topics.T)
        state_log_topic = F.log_softmax(utility, dim=-1)
        log_topic = torch.logsumexp(log_posterior[:, :, None] + state_log_topic, dim=1)
        target_log_prob = log_topic.gather(1, targets[:, None])
        return -target_log_prob.mean(), targets.numel()

    def forward(self, history, items, users, mask, weights=False):
        present = mask.bool() & items.ne(0)
        if not items.size(1):
            scores = self.category_choice.weight.new_zeros(items.shape)
            attention = scores.new_zeros((*items.shape, history.size(1))) if weights else None
            return scores, attention

        log_posterior, state, state_attention = self.history(self.items(history), history.ne(0))
        category = self.items.category_codes[items]
        utility_c = ANGULAR_SCALE * torch.bmm(F.normalize(self.category_choice(state), dim=-1),
                                             F.normalize(self.items.category(category), dim=-1).transpose(1, 2))
        utility_i = ANGULAR_SCALE * torch.bmm(F.normalize(self.item_choice(state), dim=-1),
                                             F.normalize(self.items(items), dim=-1).transpose(1, 2))
        grouping = category.masked_fill(~present, self.items.category.num_embeddings)
        item_log_prob, log_count = within_category(utility_i, grouping, present)

        unnormalized = utility_c.masked_fill(~present[:, None], torch.finfo(utility_c.dtype).min)
        log_category_prob = F.log_softmax(unnormalized, dim=-1) + log_count[:, None]
        components = log_posterior[:, :, None] + log_category_prob + item_log_prob
        scores = torch.logsumexp(components, dim=1)
        attention = None
        if weights:
            responsibility = (components - scores[:, None]).exp().masked_fill(~present[:, None], 0.)
            attention = torch.bmm(responsibility.transpose(1, 2), state_attention)
        return scores.masked_fill(~present, 0.), attention
