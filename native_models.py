"""PyTorch execution of the pinned official NAML/NRMS graphs.

Parameters retain TensorFlow kernel layouts for independent transfer/gradient
audits. Native padding semantics are preserved. No pretrained model is used.
"""
# Adapted from recommenders-team/recommenders, commit cc47866b0599721f8544d1cc850a5a1db091acb3.
# Copyright (c) Recommenders contributors. Licensed under the MIT License.
# See licenses/recommenders_LICENSE.txt and BASELINE_READINESS.json for provenance.
import math
import torch
from torch import nn
from torch.nn import functional as F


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


class NativeTextCNN(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config['window_size'] % 2 == 1
        assert config['cnn_activation'] == 'relu'
        self.kernel = nn.Parameter(torch.empty(config['window_size'], config['word_emb_dim'], config['filter_num']))
        self.bias = nn.Parameter(torch.zeros(config['filter_num']))
        self.dropout = nn.Dropout(config['dropout'])
        self.pool = NativePool(config['filter_num'], config['attention_hidden_dim'])
        glorot(self.kernel)

    def forward(self, words):
        x = self.dropout(words).transpose(1, 2)
        x = F.conv1d(x, self.kernel.permute(2, 1, 0), self.bias, padding=self.kernel.shape[0] // 2)
        return self.pool(self.dropout(F.relu(x).transpose(1, 2)))


class NativeCategory(nn.Module):
    def __init__(self, categories, dimension, output):
        super().__init__()
        self.embedding = nn.Parameter(torch.empty(categories, dimension))
        self.W = nn.Parameter(torch.empty(dimension, output))
        self.b = nn.Parameter(torch.zeros(output))
        nn.init.uniform_(self.embedding, -.05, .05)
        glorot(self.W)

    def forward(self, ids):
        return F.relu(F.embedding(ids, self.embedding) @ self.W + self.b)


class NAMLNews(nn.Module):
    def __init__(self, vocab_size, config):
        super().__init__()
        assert config['dense_activation'] == 'relu'
        self.title_size, self.body_size = config['title_size'], config['body_size']
        self.words = nn.Embedding(vocab_size, config['word_emb_dim'])
        self.title = NativeTextCNN(config)
        self.abstract = NativeTextCNN(config)
        self.category = NativeCategory(config['vert_num'], config['vert_emb_dim'], config['filter_num'])
        self.subcategory = NativeCategory(config['subvert_num'], config['subvert_emb_dim'], config['filter_num'])
        self.pool = NativePool(config['filter_num'], config['attention_hidden_dim'])

    def forward(self, packed):
        t, a = self.title_size, self.body_size
        assert packed.shape[1] == t + a + 2
        fields = [self.title(self.words(packed[:, :t])),
                  self.abstract(self.words(packed[:, t:t+a])),
                  self.category(packed[:, t+a]), self.subcategory(packed[:, t+a+1])]
        return self.pool(torch.stack(fields, 1))


class NRMSNews(nn.Module):
    def __init__(self, vocab_size, config):
        super().__init__()
        self.title_size = config['title_size']
        self.words = nn.Embedding(vocab_size, config['word_emb_dim'])
        self.attention = NativeSelfAttention(config['word_emb_dim'], config['head_num'], config['head_dim'])
        self.pool = NativePool(config['head_num']*config['head_dim'], config['attention_hidden_dim'])
        self.dropout = nn.Dropout(config['dropout'])

    def forward(self, packed):
        title = packed[:, :self.title_size]
        return self.pool(self.dropout(self.attention(self.dropout(self.words(title)))))


class NativeModel(nn.Module):
    def __init__(self, name, vocab_size, config, news_chunk=64):
        super().__init__()
        assert name in ('NAML', 'NRMS')
        self.name = self.mode = name
        self.config = dict(config)
        self.news_chunk = news_chunk
        if name == 'NAML':
            self.news = NAMLNews(vocab_size, config)
            self.dimension = config['filter_num']
            self.user_attention = None
        else:
            self.news = NRMSNews(vocab_size, config)
            self.dimension = config['head_num']*config['head_dim']
            self.user_attention = NativeSelfAttention(self.dimension, config['head_num'], config['head_dim'])
        self.user_pool = NativePool(self.dimension, config['attention_hidden_dim'])
        self.news_cache_shape = (self.dimension,)

    def encode_news(self, packed):
        return self.news(packed)

    def encode_user_vectors(self, history):
        # Padding is deliberately included, matching the pinned official graph.
        if self.user_attention is not None:
            history = self.user_attention(history)
        return self.user_pool(history)

    def forward_fields(self, history_fields, candidate_fields):
        b, h, width = history_fields.shape
        n = candidate_fields.shape[1]
        packed = torch.cat([history_fields.reshape(-1, width), candidate_fields.reshape(-1, width)])
        z = torch.cat([self.encode_news(chunk) for chunk in packed.split(self.news_chunk)])
        history = z[:b*h].reshape(b, h, self.dimension)
        candidates = z[b*h:].reshape(b, n, self.dimension)
        return torch.einsum('bnd,bd->bn', candidates, self.encode_user_vectors(history))

    def forward(self, titles, history_ids, candidate_ids, candidate_mask):
        scores = self.forward_fields(titles[history_ids], titles[candidate_ids.masked_fill(~candidate_mask, 0)])
        return dict(scores=scores.float()*candidate_mask)

    def cached(self, cache, history_ids, candidate_ids, candidate_mask):
        # Caller must encode article row 0 too: its native representation can be nonzero.
        user = self.encode_user_vectors(cache[history_ids])
        candidates = cache[candidate_ids.masked_fill(~candidate_mask, 0)]
        return dict(scores=torch.einsum('bnd,bd->bn', candidates, user).float()*candidate_mask)

    def load_reference(self, arrays):
        state = self.state_dict()
        assert set(state) == set(arrays), (set(state)-set(arrays), set(arrays)-set(state))
        for key, value in state.items():
            assert tuple(arrays[key].shape) == tuple(value.shape), key
        self.load_state_dict({key: torch.from_numpy(arrays[key].copy()) for key in state})
