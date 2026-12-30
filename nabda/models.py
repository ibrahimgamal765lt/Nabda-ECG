"""The networks: a CNN baseline, a lead-aware transformer, and its masked autoencoder."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .labels import CLASSES

N_LEADS = 8
PATCH = 50      # 0.5 seconds
MAX_T = 16      # training windows are 800 samples = 16 patches


def normalize(x):
    """Microvolts in, zero-centred and roughly unit-sized values out.

    We do not divide by each record's own size, because the height of the waves
    is itself a sign of disease (for example in a thickened heart).
    """
    x = x / 250.0
    return (x - x.mean(-1, keepdim=True)).clamp(-12, 12)


# ---------------------------------------------------------------- transformer
class Block(nn.Module):
    def __init__(self, d, heads, mlp=3, drop=0.0):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.up, self.down = nn.Linear(d, mlp * d), nn.Linear(mlp * d, d)
        self.drop = drop  # stochastic depth: skip this block for some samples
        # Each head starts with its own taste for nearby moments, from "same half
        # second only" to "anywhere". Learnable, one number per head.
        self.near = nn.Parameter(torch.tensor([4.0, 2.0, 1.0, 0.5, 0.0, 0.0][:heads]))

    def _path(self, h):
        if not self.training or self.drop == 0:
            return h
        keep = 1 - self.drop
        return h * torch.empty(h.shape[0], 1, 1, device=h.device).bernoulli_(keep) / keep

    def forward(self, x, dt):
        """dt: distance in time between every two tokens, (N, N) or (B, 1, N, N)."""
        B, N, D = x.shape
        bias = -self.near[:, None, None] * dt
        q, k, v = self.qkv(self.n1(x)).reshape(B, N, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        h = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype)).transpose(1, 2).reshape(B, N, D)
        x = x + self._path(self.proj(h))
        return x + self._path(self.down(F.gelu(self.up(self.n2(x)), approximate="tanh")))


class PerLead(nn.Module):
    """A separate linear layer for each lead.

    The same heartbeat has a different shape in every lead. With one shared layer
    the network must learn "lead x shape" products inside its MLPs, and the masked
    autoencoder got stuck predicting the average. One matrix per lead fixes that.
    """

    def __init__(self, i, o):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(N_LEADS, o, i) / i ** 0.5)
        self.bias = nn.Parameter(torch.zeros(N_LEADS, o))

    def forward(self, x, leads):        # (B, L, T, i) -> (B, L, T, o)
        return x @ self.weight[leads].transpose(1, 2) + self.bias[leads][:, None]


class Encoder(nn.Module):
    """One token = one lead for half a second. Any subset of leads works."""

    def __init__(self, d=192, depth=6, heads=6, drop=0.0):
        super().__init__()
        self.d = d
        self.patch = PerLead(PATCH, d)      # its bias also tells the network which lead it is
        self.time_emb = nn.Parameter(torch.randn(MAX_T, d) * 0.5)
        self.blocks = nn.ModuleList(Block(d, heads, drop=drop * i / max(depth - 1, 1)) for i in range(depth))
        self.norm = nn.LayerNorm(d)

    def tokens(self, x, leads):
        """x: (B, L, 800) normalised; leads: (L,) indices of the leads present."""
        B, L, T = x.shape
        t = self.patch(x.reshape(B, L, T // PATCH, PATCH), leads) + self.time_emb[: T // PATCH]
        return t.reshape(B, -1, self.d)

    def forward(self, x, leads):
        t = self.tokens(x, leads)
        when = torch.arange(x.shape[2] // PATCH, device=x.device).repeat(x.shape[1]).float()
        dt = (when[:, None] - when[None]).abs()
        for b in self.blocks:
            t = b(t, dt)
        return self.norm(t)


class ECGTransformer(nn.Module):
    def __init__(self, n_out=len(CLASSES), **kw):
        super().__init__()
        self.enc = Encoder(**kw)
        self.head = nn.Linear(self.enc.d, n_out)

    def forward(self, x, leads=None):
        if leads is None:
            leads = torch.arange(x.shape[1], device=x.device)
        return self.head(self.enc(normalize(x), leads).mean(1))


class MaskedAutoencoder(nn.Module):
    """Hide 75% of the tokens and learn to redraw them. No labels needed."""

    def __init__(self, enc, d_dec=128, depth=2, mask=0.75):
        super().__init__()
        self.enc, self.mask = enc, mask
        self.to_dec = nn.Linear(enc.d, d_dec)
        self.mask_token = nn.Parameter(torch.zeros(d_dec))
        self.pos = nn.Parameter(torch.randn(N_LEADS * MAX_T, d_dec) * 0.5)
        self.blocks = nn.ModuleList(Block(d_dec, 4) for _ in range(depth))
        self.norm, self.out = nn.LayerNorm(d_dec), PerLead(d_dec, PATCH)
        nn.init.zeros_(self.out.weight)     # start by predicting a flat line

    def forward(self, x):
        x = normalize(x)
        B, L, T = x.shape
        N = L * (T // PATCH)
        order = torch.rand(B, N, device=x.device).argsort(1)
        keep, hidden = order[:, : int(N * (1 - self.mask))], order[:, int(N * (1 - self.mask)):]
        take = lambda t, i: t.gather(1, i[..., None].expand(-1, -1, t.shape[-1]))
        leads = torch.arange(L, device=x.device)
        h = take(self.enc.tokens(x, leads), keep)  # encoder sees only 25%
        when = torch.arange(T // PATCH, device=x.device).repeat(L).float()
        wk = when[keep]
        dt = (wk[:, :, None] - wk[:, None]).abs()[:, None]
        for b in self.enc.blocks:
            h = b(h, dt)
        h = self.to_dec(self.enc.norm(h))
        full = self.mask_token.to(h.dtype).expand(B, N, -1).scatter(1, keep[..., None].expand(-1, -1, h.shape[-1]), h)
        full = full + self.pos
        dt = (when[:, None] - when[None]).abs()
        for b in self.blocks:
            full = b(full, dt)
        full = self.out(self.norm(full).reshape(B, L, T // PATCH, -1), leads).reshape(B, N, PATCH)
        pred = take(full, hidden).float()
        target = take(x.reshape(B, N, PATCH), hidden)
        return F.smooth_l1_loss(pred, target)


# ---------------------------------------------------------------- CNN baseline
class ResBlock(nn.Module):
    def __init__(self, ci, co, stride):
        super().__init__()
        self.c1 = nn.Conv1d(ci, co, 5, stride, 2, bias=False)
        self.c2 = nn.Conv1d(co, co, 3, 1, 1, bias=False)
        self.b1, self.b2 = nn.BatchNorm1d(co), nn.BatchNorm1d(co)
        self.skip = nn.Identity() if ci == co and stride == 1 else nn.Sequential(
            nn.Conv1d(ci, co, 1, stride, bias=False), nn.BatchNorm1d(co))

    def forward(self, x):
        return F.relu(self.b2(self.c2(F.relu(self.b1(self.c1(x))))) + self.skip(x))


class ResNet1d(nn.Module):
    """Residual 1D CNN, in the style of resnet1d_wang from the PTB-XL benchmark."""

    def __init__(self, n_out=len(CLASSES), w=128):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(N_LEADS, w, 7, 2, 3, bias=False), nn.BatchNorm1d(w), nn.ReLU())
        self.body = nn.Sequential(ResBlock(w, w, 1), ResBlock(w, w, 2), ResBlock(w, w, 2))
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(2 * w, n_out))

    def forward(self, x, leads=None):
        if leads is not None and len(leads) < N_LEADS:      # missing leads become flat lines
            full = x.new_zeros(x.shape[0], N_LEADS, x.shape[2])
            full[:, leads] = x
            x = full
        h = self.body(self.stem(normalize(x)))
        return self.head(torch.cat([h.mean(-1), h.amax(-1)], 1))


def build(name):
    return {"cnn": ResNet1d, "vit": lambda: ECGTransformer(drop=0.1)}[name]()


def predict_record(model, x, leads=None):
    """Average the prediction over three 8-second windows of a 10-second record."""
    return sum(model(x[..., s:s + 800], leads) for s in (0, 100, 200)) / 3


def explain_record(model, x, leads):
    """Scores plus where they come from.

    The transformer's score is the average of one score per token (lead x half
    second), so splitting it back into tokens is exact arithmetic. Tokens do share
    information through attention, so read the map as a guide and not as proof;
    `python -m nabda.faithful` measures how good a guide it is.
    Returns scores (B, C) and a map (B, L, 20, C) in the same units.
    """
    B, L = x.shape[0], x.shape[1]
    total, count = 0, 0
    scores = 0
    for w in (0, 2, 4):                                 # window start, in patches
        h = model.head(model.enc(normalize(x[..., w * PATCH:w * PATCH + 800]), leads))
        h = h.reshape(B, L, MAX_T, -1)
        scores = scores + h.mean((1, 2)) / 3
        total = total + F.pad(h, (0, 0, w, 4 - w))
        count = count + F.pad(torch.ones(1, 1, MAX_T, 1, device=x.device), (0, 0, w, 4 - w))
    return scores, total / count
