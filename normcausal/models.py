"""Backbones and the input encodings being compared."""
import numpy as np
import torch
from torch import nn

# "revin" computes the loss on the normalised target; "revin-denorm" after de-normalising, as the RevIN and PatchTST code does.
ARMS = ("global", "instance", "revin", "revin-denorm", "instance+stats")


def window_stats(x):
    m = x[:, :, 0].mean(1)
    return m, x[:, :, 0].std(1) + 1e-6 * (np.abs(m) + 1e-6)


class Encoder:
    """Fits on training data only. Channel 0 is normalised; other channels pass through."""

    def __init__(self, arm, x):
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.gm, self.gs = x[:, :, 0].mean(), x[:, :, 0].std()
        st = self._raw_stats(x)
        self.sm, self.ss = st.mean(0), st.std(0) + 1e-8

    @staticmethod
    def _raw_stats(x):
        m, s = window_stats(x)
        return np.stack([m, np.log(s)], 1)

    def __call__(self, x):
        out = x.copy()
        if self.arm == "global":
            out[:, :, 0] = (x[:, :, 0] - self.gm) / self.gs
        else:
            m, s = window_stats(x)
            out[:, :, 0] = (x[:, :, 0] - m[:, None]) / s[:, None]
        ctx = (self._raw_stats(x) - self.sm) / self.ss
        if self.arm != "instance+stats":
            ctx = np.zeros_like(ctx)             # same parameter count in every arm
        return torch.tensor(out, dtype=torch.float32), torch.tensor(ctx, dtype=torch.float32)


class _Reverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -g


class CRNStyle(nn.Module):
    """One-step, CRN-style baseline (Bica et al. 2020): LSTM, small balanced representation,
    adversarial treatment head with gradient reversal. Our re-implementation, not the authors'
    code: fixed adversarial weight, no hyperparameter search, one output per action."""
    ALPHA = 0.01

    def __init__(self, channels, n_out, hidden=32, br=16):
        super().__init__()
        self.enc = nn.LSTM(channels, hidden, batch_first=True)
        self.br = nn.Sequential(nn.Linear(hidden + 2, br), nn.ELU())
        self.head = nn.Sequential(nn.Linear(br, 64), nn.ELU(), nn.Linear(64, n_out))
        self.treat = nn.Sequential(nn.Linear(br, 32), nn.ELU(), nn.Linear(32, max(2, n_out)))

    def rep(self, x, ctx):
        return self.br(torch.cat([self.enc(x)[0][:, -1], ctx], 1))

    def forward(self, x, ctx):
        return self.head(self.rep(x, ctx))

    def outcome_loss(self, x, ctx, a, y):
        r = self.rep(x, ctx)
        mse = ((self.head(r).gather(1, a[:, None])[:, 0] - y) ** 2).mean()
        adv = nn.functional.cross_entropy(self.treat(_Reverse.apply(r)), a)
        return mse + self.ALPHA * adv if self.training else mse


class Net(nn.Module):
    """History encoder with one output per action."""

    def __init__(self, backbone, channels, T, n_out, hidden=32):
        super().__init__()
        self.backbone = backbone
        if backbone == "gru":
            self.enc = nn.GRU(channels, hidden, batch_first=True)
        elif backbone == "transformer":
            self.proj = nn.Linear(channels, hidden)
            self.pos = nn.Parameter(torch.randn(1, T, hidden) * 0.02)
            layer = nn.TransformerEncoderLayer(hidden, 4, 64, dropout=0.0, batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        else:
            raise ValueError(backbone)
        self.head = nn.Sequential(nn.Linear(hidden + 2, 64), nn.ReLU(), nn.Linear(64, n_out))

    def forward(self, x, ctx):
        h = self.enc(x)[0][:, -1] if self.backbone == "gru" else self.enc(self.proj(x) + self.pos)[:, -1]
        return self.head(torch.cat([h, ctx], 1))


def _train(net, inputs, loss_fn, seed, epochs, lr=3e-3, batch=256):
    """Adam with a held-out fifth for model selection."""
    n = len(inputs[0])
    gen = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=gen)
    va, tr = perm[: n // 5], perm[n // 5:]
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best, state = float("inf"), None
    for _ in range(epochs):
        net.train()
        for b in tr[torch.randperm(len(tr), generator=gen)].split(batch):
            opt.zero_grad()
            loss_fn(net, b).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        sched.step()
        net.eval()
        with torch.no_grad():
            v = loss_fn(net, va).item()
        if v < best:
            best, state = v, {k: t.clone() for k, t in net.state_dict().items()}
    if state is None:
        raise RuntimeError("training diverged")
    net.load_state_dict(state)
    return net.eval()


def fit_outcome(arm, backbone, d, idx, n_actions, seed, epochs=30):
    torch.manual_seed(seed)
    x, a, y = d.x[idx], torch.tensor(d.a[idx]), d.y[idx]
    enc = Encoder(arm, x)
    xi, ci = enc(x)
    ym, ys = y.mean(), y.std()
    revin, weight = arm.startswith("revin"), torch.ones(len(y))
    if revin:
        m, s = window_stats(x)
        r = (y - m) / s
        if arm == "revin-denorm":
            weight = torch.tensor(s ** 2 / (s ** 2).mean(), dtype=torch.float32)
        rs = r.std()
        target = torch.tensor(r / rs, dtype=torch.float32)
    else:
        target = torch.tensor((y - ym) / ys, dtype=torch.float32)
    if backbone == "crn":
        if arm == "revin-denorm":
            raise NotImplementedError("the CRN-style loss is unweighted")
        net = CRNStyle(x.shape[2], n_actions)
        loss = lambda _, b: net.outcome_loss(xi[b], ci[b], a[b], target[b])
    else:
        net = Net(backbone, x.shape[2], x.shape[1], n_actions)
        rows = lambda b: net(xi[b], ci[b]).gather(1, a[b, None])[:, 0]
        loss = lambda _, b: (weight[b] * (rows(b) - target[b]) ** 2).mean()
    _train(net, (xi,), loss, seed, epochs)

    def predict(xn):
        with torch.no_grad():
            p = net(*enc(xn)).double().numpy()
        if revin:
            m, s = window_stats(xn)
            return m[:, None] + s[:, None] * p * rs
        return p * ys + ym
    return predict


def fit_propensity(arm, backbone, d, idx, seed, epochs=20):
    torch.manual_seed(seed + 1)
    x, a = d.x[idx], torch.tensor(d.a[idx], dtype=torch.float32)
    enc = Encoder("instance" if arm.startswith("revin") else arm, x)
    xi, ci = enc(x)
    net = Net("gru" if backbone == "crn" else backbone, x.shape[2], x.shape[1], 1)
    bce = nn.BCEWithLogitsLoss()
    _train(net, (xi,), lambda _, b: bce(net(xi[b], ci[b])[:, 0], a[b]), seed, epochs)

    def predict(xn):
        with torch.no_grad():
            return torch.sigmoid(net(*enc(xn))[:, 0]).double().numpy()
    return predict


def aipw(y, a, mu, e, clip=0.02):
    e = np.clip(e, clip, 1 - clip)
    return mu[:, 1] - mu[:, 0] + a * (y - mu[:, 1]) / e - (1 - a) * (y - mu[:, 0]) / (1 - e)
