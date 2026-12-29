"""Two encoders trained so that a picture and its sentence land close together, and every other pair far apart.

This is contrastive language-image pre-training (Radford et al., 2021) at a size that trains in two minutes: a
small convolutional network for pictures, a two-layer transformer for sentences, and one shared space of 64
numbers in which closeness is the cosine of the angle between two vectors.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import data

WIDTH = 64


class Pictures(nn.Module):
    def __init__(self, width=WIDTH):
        super().__init__()
        def block(cin, cout, stride):
            return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1), nn.GroupNorm(8, cout), nn.ReLU())
        self.layers = nn.Sequential(block(3, 32, 1), block(32, 64, 2), block(64, 96, 2), block(96, 128, 2))     # 32 -> 4 pixels a side
        self.out = nn.Linear(128 * 4 * 4, width)        # the 4 x 4 grid is kept, not averaged away, so that position survives

    def forward(self, x):
        return self.out(self.layers(x).flatten(1))


class Sentences(nn.Module):
    def __init__(self, width=WIDTH, layers=2, heads=4):
        super().__init__()
        self.words = nn.Embedding(len(data.WORDS), width)
        self.places = nn.Parameter(0.02 * torch.randn(data.LENGTH, width))
        layer = nn.TransformerEncoderLayer(width, heads, 2 * width, dropout=0.0, batch_first=True, norm_first=True)
        self.layers = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm, self.out = nn.LayerNorm(width), nn.Linear(width, width)

    def forward(self, tokens):
        x = self.layers(self.words(tokens) + self.places, src_key_padding_mask=tokens == 0)
        return self.out(self.norm(x[:, 0]))             # the sentence is read off at <start>


class Clip(nn.Module):
    def __init__(self, temperature=0.07, learn_temperature=True):
        super().__init__()
        self.pictures, self.sentences = Pictures(), Sentences()
        self.sharpness = nn.Parameter(torch.tensor(math.log(1 / temperature)), requires_grad=learn_temperature)

    def embed_pictures(self, pictures):
        return F.normalize(self.pictures(pictures.permute(0, 3, 1, 2).contiguous()), dim=1)

    def embed_sentences(self, tokens):
        return F.normalize(self.sentences(tokens), dim=1)

    def scale(self):
        return self.sharpness.exp().clamp(max=100.0)

    def loss(self, pictures, tokens, extra=None):
        """Each picture should pick its own sentence out of all the sentences in the batch, and each sentence its
        own picture. `extra` holds more sentences that match no picture: wrong answers for the pictures to refuse."""
        seen, said = self.embed_pictures(pictures), self.embed_sentences(tokens)
        choices = said if extra is None else torch.cat([said, self.embed_sentences(extra)])
        own = torch.arange(len(seen), device=seen.device)
        return 0.5 * (F.cross_entropy(self.scale() * seen @ choices.T, own) + F.cross_entropy(self.scale() * said @ seen.T, own))


def save(model, path, **extra):
    torch.save({"state": model.state_dict(), **extra}, path)


def load(path, device="cpu"):
    stored = torch.load(path, map_location="cpu", weights_only=True)
    model = Clip()
    model.load_state_dict(stored["state"])
    return model.to(device).eval(), stored
