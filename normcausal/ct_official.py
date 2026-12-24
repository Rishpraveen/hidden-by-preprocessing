"""Causal Transformer (Melnychuk et al. 2022) using the authors' own network modules.

Imports TransformerMultiInputBlock, relative positional encodings and BRTreatmentOutcomeHead from a
checkout of github.com/Valentyn1997/CausalTransformer (MIT), path in CT_REPO. Hyperparameters are the
authors' tumour settings for coefficient 4. The training loop is ours: windows with one decision
point, domain confusion with the same alpha and exponential ramp, no weight averaging.
Window statistics enter through the static-feature input (zeros in the other arms).
"""
import argparse
import os
import sys
import time
import types
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import torch
from torch import nn

from .models import Encoder, window_stats
from .sims import ACTIONS, tumour

CT_REPO = os.path.expanduser(os.environ.get("CT_REPO", "~/research/external/CausalTransformer"))


def _modules():
    """The network files import Lightning only for logging helpers; stub those names."""
    pkg = lambda n, **k: sys.modules.setdefault(n, types.ModuleType(n)).__dict__.update(k)
    pkg("pytorch_lightning"); pkg("pytorch_lightning.callbacks", Callback=object)
    pkg("pytorch_lightning.loggers", MLFlowLogger=object)
    pkg("pytorch_lightning.utilities", rank_zero_only=lambda f: f)
    import importlib.util
    out = []
    for f in ("utils_transformer", "utils"):
        sp = importlib.util.spec_from_file_location("ct_" + f, f"{CT_REPO}/src/models/{f}.py")
        m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); out.append(m)
    return out


class CT(nn.Module):
    H, HEADS, BR, FC, DROP, MAXREL, ALPHA = 12, 2, 16, 48, 0.1, 15, 0.01

    def __init__(self):
        super().__init__()
        T, U = _modules()
        k, v = (T.RelativePositionalEncoding(self.MAXREL, self.H // self.HEADS, True) for _ in range(2))
        self.ft, self.fo, self.fs = nn.Linear(2, self.H), nn.Linear(1, self.H), nn.Linear(2, self.H)
        self.block = T.TransformerMultiInputBlock(self.H, self.HEADS, self.H // self.HEADS, self.H * 4, self.DROP,
                                                  self.DROP, self_positional_encoding_k=k, self_positional_encoding_v=v)
        self.drop = nn.Dropout(self.DROP)
        self.top = U.BRTreatmentOutcomeHead(self.H, self.BR, self.FC, 2, 1, self.ALPHA, True, "domain_confusion")

    def rep(self, x, ctx):
        t, o = self.block((self.ft(x[:, :, 1:]), self.fo(x[:, :, :1])), self.fs(ctx[:, None]), torch.ones(*x.shape[:2], 1))
        return self.top.build_br(self.drop((t + o) / 2))[:, -1]

    def outcome(self, r, act):
        return self.top.build_outcome(r, act)[:, 0]


def fit(arm, d, seed, epochs, lr=0.01, batch=128):
    torch.manual_seed(seed)
    enc = Encoder(arm, d.x)
    x, c = enc(d.x)
    acts = torch.tensor(ACTIONS, dtype=torch.float32)
    A = acts[torch.tensor(d.a)]
    m, s = window_stats(d.x)
    raw = (d.y - m) / s if arm == "revin" else d.y
    c0, c1 = (0.0, raw.std()) if arm == "revin" else (raw.mean(), raw.std())
    y = torch.tensor((raw - c0) / c1, dtype=torch.float32)
    net, bce = CT(), nn.functional.binary_cross_entropy_with_logits
    treat = [p for n, p in net.named_parameters() if n.split(".")[1] in net.top.treatment_head_params]
    rest = [p for n, p in net.named_parameters() if n.split(".")[1] not in net.top.treatment_head_params]
    assert len(treat) == 4
    o1, o2 = torch.optim.Adam(rest, lr=lr), torch.optim.Adam(treat, lr=lr)
    perm = torch.randperm(len(y)); va, tr = perm[:len(y) // 5], perm[len(y) // 5:]
    best, state = np.inf, None
    for ep in range(epochs):
        net.train()
        alpha = (2 / (1 + np.exp(-10 * (ep + 1) / epochs)) - 1) * CT.ALPHA
        for b in tr[torch.randperm(len(tr))].split(batch):
            r = net.rep(x[b], c[b]); logit = net.top.build_treatment(r)
            loss = ((net.outcome(r, A[b]) - y[b]) ** 2).mean() + alpha * bce(logit, torch.full_like(logit, .5))
            o1.zero_grad(); loss.backward(); o1.step()
            o2.zero_grad(); (alpha * bce(net.top.build_treatment(net.rep(x[b], c[b]), True), A[b])).backward(); o2.step()
        net.eval()
        with torch.no_grad():
            v = ((net.outcome(net.rep(x[va], c[va]), A[va]) - y[va]) ** 2).mean().item()
        if v < best:
            best, state = v, {k: q.clone() for k, q in net.state_dict().items()}
    net.load_state_dict(state); net.eval()

    def predict(q):
        with torch.no_grad():
            r = net.rep(*enc(q))
            p = torch.stack([net.outcome(r, a.expand(len(r), 2)) for a in acts], 1).double().numpy() * c1 + c0
        if arm == "revin":
            mm, ss = window_stats(q)
            p = mm[:, None] + ss[:, None] * p
        return p
    return predict


def one(cfg):
    torch.set_num_threads(1)
    gamma, arm, seed, epochs = cfg
    tr, te = tumour(4000, gamma, seed=2000 + seed), tumour(2000, gamma, seed=9000 + seed)
    t0 = time.time()
    p, vmax = fit(arm, tr, seed, epochs)(te.x), np.pi / 6 * 13 ** 3
    err = (p - te.y_cf) / vmax * 100
    eff = err[:, 1:] - err[:, :1]
    i = np.arange(len(te.a)), te.a
    q = lambda e: np.sqrt((e ** 2).mean())
    return dict(gamma=gamma, backbone="ct_official", seed=seed, n=4000, arm=arm, rmse_factual=q(err[i]), rmse_cf=q(err),
                rmse_effect=q(eff), ate_bias_both=eff[:, 2].mean(),
                true_ate_both=(te.y_cf[:, 3] - te.y_cf[:, 0]).mean() / vmax * 100), time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--smoke", action="store_true")
    o = ap.parse_args()
    jobs = [(g, a, s, o.epochs) for s in range(5) for g in (0, 4, 8) for a in ("global", "instance", "revin", "instance+stats")]
    if o.smoke:
        jobs = [(8, a, 77, o.epochs) for a in ("global", "instance", "revin", "instance+stats")]
    with ProcessPoolExecutor(o.workers) as ex:
        r = list(ex.map(one, jobs))
    t = pd.DataFrame([k for k, _ in r])
    print(t.round(3).to_string(), "\nseconds per fit", np.mean([s for _, s in r]).round(1))
    if not o.smoke:
        t.to_csv("results/tumour_ct_official.csv", index=False)


if __name__ == "__main__":
    main()
