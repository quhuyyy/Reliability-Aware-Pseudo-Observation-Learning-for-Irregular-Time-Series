"""mTAN variational encoder / decoder (multi-time attention)."""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# Original mTAN model blocks from mTAN/src/models.py.
# Only device placement is made runtime-safe for current PyTorch.
class multiTimeAttention(nn.Module):
    def __init__(self, input_dim, nhidden=16, embed_time=16, num_heads=1):
        super(multiTimeAttention, self).__init__()
        assert embed_time % num_heads == 0
        self.embed_time = embed_time
        self.embed_time_k = embed_time // num_heads
        self.h = num_heads
        self.dim = input_dim
        self.nhidden = nhidden
        self.linears = nn.ModuleList(
            [
                nn.Linear(embed_time, embed_time),
                nn.Linear(embed_time, embed_time),
                nn.Linear(input_dim * num_heads, nhidden),
            ]
        )

    def attention(self, query, key, value, mask=None, dropout=None):
        dim = value.size(-1)
        d_k = query.size(-1)
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
        scores = scores.unsqueeze(-1).repeat_interleave(dim, dim=-1)
        if mask is not None:
            scores = scores.masked_fill(
                mask.unsqueeze(-3) == 0,
                torch.finfo(scores.dtype).min,
            )
        p_attn = F.softmax(scores, dim=-2)
        if dropout is not None:
            p_attn = dropout(p_attn)
        return torch.sum(p_attn * value.unsqueeze(-3), -2), p_attn

    def forward(self, query, key, value, mask=None, dropout=None):
        batch, _, dim = value.size()
        if mask is not None:
            mask = mask.unsqueeze(1)
        value = value.unsqueeze(1)
        query, key = [
            layer(x)
            .view(x.size(0), -1, self.h, self.embed_time_k)
            .transpose(1, 2)
            for layer, x in zip(self.linears, (query, key))
        ]
        x, _ = self.attention(query, key, value, mask, dropout)
        x = x.transpose(1, 2).contiguous().view(batch, -1, self.h * dim)
        return self.linears[-1](x)


class enc_mtan_rnn(nn.Module):
    def __init__(
        self, input_dim, query, latent_dim=2, nhidden=16,
        embed_time=16, num_heads=1, learn_emb=False,
    ):
        super(enc_mtan_rnn, self).__init__()
        self.embed_time = embed_time
        self.dim = input_dim
        self.nhidden = nhidden
        self.register_buffer("query", query)
        self.learn_emb = learn_emb
        self.att = multiTimeAttention(
            2 * input_dim, nhidden, embed_time, num_heads
        )
        self.gru_rnn = nn.GRU(
            nhidden, nhidden, bidirectional=True, batch_first=True
        )
        self.hiddens_to_z0 = nn.Sequential(
            nn.Linear(2 * nhidden, 50),
            nn.ReLU(),
            nn.Linear(50, latent_dim * 2),
        )
        if learn_emb:
            self.periodic = nn.Linear(1, embed_time - 1)
            self.linear = nn.Linear(1, 1)

    def learn_time_embedding(self, time_steps):
        time_steps = time_steps.unsqueeze(-1)
        return torch.cat(
            [self.linear(time_steps), torch.sin(self.periodic(time_steps))],
            dim=-1,
        )

    def fixed_time_embedding(self, positions):
        encoding = torch.zeros(
            positions.shape[0], positions.shape[1], self.embed_time,
            device=positions.device,
        )
        position = 48.0 * positions.unsqueeze(2)
        div_term = torch.exp(
            torch.arange(0, self.embed_time, 2, device=positions.device)
            * -(np.log(10.0) / self.embed_time)
        )
        encoding[:, :, 0::2] = torch.sin(position * div_term)
        encoding[:, :, 1::2] = torch.cos(position * div_term)
        return encoding

    def forward(self, x, time_steps):
        mask = x[:, :, self.dim:]
        mask = torch.cat((mask, mask), dim=2)
        if self.learn_emb:
            key = self.learn_time_embedding(time_steps)
            query = self.learn_time_embedding(self.query.unsqueeze(0))
        else:
            key = self.fixed_time_embedding(time_steps)
            query = self.fixed_time_embedding(self.query.unsqueeze(0))
        output = self.att(query, key, x, mask)
        output, _ = self.gru_rnn(output)
        return self.hiddens_to_z0(output)


class dec_mtan_rnn(nn.Module):
    def __init__(
        self, input_dim, query, latent_dim=2, nhidden=16,
        embed_time=16, num_heads=1, learn_emb=False,
    ):
        super(dec_mtan_rnn, self).__init__()
        self.embed_time = embed_time
        self.dim = input_dim
        self.nhidden = nhidden
        self.register_buffer("query", query)
        self.learn_emb = learn_emb
        self.att = multiTimeAttention(
            2 * nhidden, 2 * nhidden, embed_time, num_heads
        )
        self.gru_rnn = nn.GRU(
            latent_dim, nhidden, bidirectional=True, batch_first=True
        )
        self.z0_to_obs = nn.Sequential(
            nn.Linear(2 * nhidden, 50),
            nn.ReLU(),
            nn.Linear(50, input_dim),
        )
        if learn_emb:
            self.periodic = nn.Linear(1, embed_time - 1)
            self.linear = nn.Linear(1, 1)

    def learn_time_embedding(self, time_steps):
        time_steps = time_steps.unsqueeze(-1)
        return torch.cat(
            [self.linear(time_steps), torch.sin(self.periodic(time_steps))],
            dim=-1,
        )

    def fixed_time_embedding(self, positions):
        encoding = torch.zeros(
            positions.shape[0], positions.shape[1], self.embed_time,
            device=positions.device,
        )
        position = 48.0 * positions.unsqueeze(2)
        div_term = torch.exp(
            torch.arange(0, self.embed_time, 2, device=positions.device)
            * -(np.log(10.0) / self.embed_time)
        )
        encoding[:, :, 0::2] = torch.sin(position * div_term)
        encoding[:, :, 1::2] = torch.cos(position * div_term)
        return encoding

    def forward(self, z, time_steps):
        output, _ = self.gru_rnn(z)
        if self.learn_emb:
            query = self.learn_time_embedding(time_steps)
            key = self.learn_time_embedding(self.query.unsqueeze(0))
        else:
            query = self.fixed_time_embedding(time_steps)
            key = self.fixed_time_embedding(self.query.unsqueeze(0))
        output = self.att(query, key, output)
        return self.z0_to_obs(output)
