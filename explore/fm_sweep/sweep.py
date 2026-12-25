"""Do pretrained time-series models, as a class, hide level and scale?

  sweep.py embed NAME...   invariance + recoverability for each model -> results/sweep.csv (one row per model x dataset)
  sweep.py full NAME...    embeddings of all 200,039 X5 customers (for the effect-bias test) -> data/fm_sweep/full/NAME.npy
  sweep.py bias NAME...    normcausal.x5.one, unchanged, with those embeddings -> results/bias.csv

One rule for every model: take the last hidden states before the forecasting head (the model's own embed() where it has
one). Up to 4 tokens are concatenated; with more, mean and last token are concatenated. Float32, no per-model tuning.
"""
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STORE = ROOT / "data/fm_sweep"
os.environ.setdefault("HF_HOME", str(STORE / "hf"))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
SRC = STORE / "src"
sys.path[:0] = [str(ROOT)]

import numpy as np
import pandas as pd
import torch

torch.set_num_threads(3)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
RES = HERE / "results"
RES.mkdir(exist_ok=True)


# ---------- model wrappers: name -> function(x: float32 tensor B x T on DEV) -> B x tokens x d (or B x d) ----------
class Tap:
    """Captures a module's input (pre=True) or output."""

    def __init__(self, module, pre=True):
        self.v = None
        if pre:
            module.register_forward_pre_hook(lambda m, a: self._set(a[0]))
        else:
            module.register_forward_hook(lambda m, a, o: self._set(o))

    def _set(self, v):
        self.v = v[0] if isinstance(v, tuple) else v


def leftpad(x, n, value=0.0):
    p = n - x.shape[1]
    y = torch.nn.functional.pad(x, (p, 0), value=value)
    m = torch.ones_like(y, dtype=torch.bool)
    m[:, :p] = False
    return y, m


def up(x, k):
    return -(-x.shape[1] // k) * k


def znorm(x, eps=1e-5):
    return (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True, unbiased=False) + eps)


def chronos(repo):
    from chronos import BaseChronosPipeline
    p = BaseChronosPipeline.from_pretrained(repo, device_map=DEV, dtype=torch.float32)

    def f(x):
        if "chronos-2" in repo or "chronos-3" in repo:
            return torch.cat(p.embed(x[:, None].cpu(), batch_size=len(x))[0])
        return p.embed(x.cpu())[0]
    return f


def timesfm25():
    from transformers import TimesFm2_5ModelForPrediction
    m = TimesFm2_5ModelForPrediction.from_pretrained("google/timesfm-2.5-200m-transformers", dtype=torch.float32).to(DEV).eval()
    t = Tap(m.model, pre=False)
    grab = {}
    m.model.register_forward_hook(lambda mod, a, o: grab.__setitem__("h", o.last_hidden_state))

    def f(x):
        m(past_values=list(x), forecast_context_len=32)
        return grab["h"][:len(x)]
    return f


def moirai2():
    sys.path.insert(0, str(SRC / "uni2ts/src"))
    from uni2ts.model.moirai2.module import Moirai2Module
    m = Moirai2Module.from_pretrained("Salesforce/moirai-2.0-R-small").to(DEV).eval()
    t = Tap(m.out_proj)

    def f(x):
        y, k = leftpad(x, up(x, 16))
        y, k = y.unflatten(1, (-1, 16)), k.unflatten(1, (-1, 16))
        o = torch.ones(y.shape[:2], dtype=torch.long, device=x.device)
        m(y, k, o, torch.arange(y.shape[1], device=x.device).expand_as(o), o * 0, torch.zeros_like(o, dtype=torch.bool))
        return t.v
    return f


def moirai11():
    import jaxtyping
    jaxtyping.PyTree = type("PyTree", (), {"__class_getitem__": classmethod(lambda c, k: c)})   # only an annotation; avoids jax
    sys.path.insert(0, str(SRC / "uni2ts/src"))
    from uni2ts.model.moirai.module import MoiraiModule
    m = MoiraiModule.from_pretrained("Salesforce/moirai-1.1-R-small").to(DEV).eval()
    t = Tap(m.param_proj)
    P = max(m.patch_sizes)

    def f(x, ps=8):
        y = x.unflatten(1, (-1, ps))
        k = torch.ones_like(y, dtype=torch.bool)
        y, k = (torch.nn.functional.pad(v, (0, P - ps)) for v in (y, k))
        o = torch.ones(y.shape[:2], dtype=torch.long, device=x.device)
        try:
            m(y, k, o, torch.arange(y.shape[1], device=x.device).expand_as(o), o * 0, torch.zeros_like(o, dtype=torch.bool), o * ps)
        except Exception:                                 # the distribution head is not needed
            if t.v is None:
                raise
        return t.v
    return f


def moment(size):
    sys.path.insert(0, str(SRC / "moment"))
    from momentfm import MOMENTPipeline
    m = MOMENTPipeline.from_pretrained(f"AutonLab/MOMENT-1-{size}", model_kwargs={"task_name": "embedding"})
    m.init()
    m = m.to(DEV).eval()

    def f(x):
        y, k = leftpad(x, 512)
        return m(x_enc=y[:, None], input_mask=k.float()).embeddings
    return f


def tirex2():
    from tirex2 import load_model
    m = load_model("NX-AI/TiRex-2", device="cpu", cuda_graphs=False)
    m = getattr(m, "model", m).to(DEV).eval()
    t = Tap(m.output_patch_embedding)

    def f(x):
        p = m.input_patch_size
        y, _ = leftpad(x, up(x, p), float("nan"))
        n = y.shape[1] // p
        m({"x": torch.nn.functional.pad(y, (0, m.future_len), value=float("nan")),
           "group_vector": torch.arange(len(x), device=x.device), "target_mask": torch.ones(len(x), dtype=torch.bool, device=x.device)})
        return t.v[:, :n + 1]                             # context patches and the first forecast patch
    return f


def ttm(pad):
    sys.path.insert(0, str(SRC / "granite-tsfm"))
    from tsfm_public.models.tinytimemixer import TinyTimeMixerForPrediction
    m = TinyTimeMixerForPrediction.from_pretrained("ibm-granite/granite-timeseries-ttm-r2").to(DEV).eval()

    def f(x):
        y, k = leftpad(x, 512)
        if pad == "mean":
            y = torch.where(k, y, x.mean(1, keepdim=True))
        return m.backbone(y[..., None], past_observed_mask=k[..., None].float(), return_dict=True).last_hidden_state.flatten(1, 2)
    return f


def tspulse():
    sys.path.insert(0, str(SRC / "granite-tsfm"))
    from tsfm_public.models.tspulse import TSPulseForReconstruction
    m = TSPulseForReconstruction.from_pretrained("ibm-granite/granite-timeseries-tspulse-r1", mask_ratio=0.0).to(DEV).eval()

    def f(x):
        y = torch.nn.functional.interpolate(x[:, None], size=512, mode="linear", align_corners=False)[:, 0]
        return m.backbone(y[..., None], return_dict=True, enable_masking=False).last_hidden_state.flatten(1, 2)
    return f


def flowstate():
    sys.path.insert(0, str(SRC / "granite-tsfm"))
    from tsfm_public.models.flowstate import FlowStateForPrediction
    m = FlowStateForPrediction.from_pretrained("ibm-granite/granite-timeseries-flowstate-r1").to(DEV).eval()
    net = getattr(m, "model", None) or m.backbone
    grab = {}
    net.encoder.register_forward_hook(lambda a, b, o: grab.__setitem__("h", o[0] if isinstance(o, tuple) else o.last_hidden_state))

    def f(x):
        net(x[..., None], batch_first=True, scale_factor=1.0, min_context=0)
        h = grab["h"]
        return h.transpose(0, 1) if h.shape[0] != len(x) else h
    return f


def lagllama():
    sys.path.insert(0, str(SRC / "lag-llama"))
    from gluonts.time_feature import get_lags_for_frequency, time_features_from_frequency_str
    from gluonts.torch.distributions import StudentTOutput
    from huggingface_hub import hf_hub_download
    from lag_llama.model.module import LagLlamaModel
    from safetensors.torch import load_file
    lags = sorted({lag - 1 for q in ("QE", "ME", "W", "D", "h", "min", "s") for lag in get_lags_for_frequency(q, num_default_lags=1)})
    m = LagLlamaModel(context_length=32, max_context_length=2048, scaling="robust", input_size=1, n_layer=8,
                      n_embd_per_head=16, n_head=9, lags_seq=lags, distr_output=StudentTOutput(), time_feat=True)
    s = load_file(hf_hub_download("time-series-foundation-models/Lag-Llama", "model.safetensors"))
    names = {"parameter_projection.": "param_proj.", "model.embed_inputs.": "transformer.wte.", "model.norm.weight": "transformer.ln_f.scale",
             "model.layers.": "transformer.h.", "input_layernorm.weight": "rms_1.scale", "post_attention_layernorm.weight": "rms_2.scale",
             "self_attn.q_proj": "attn.q_proj", "self_attn.o_proj": "attn.c_proj", "mlp.gate_proj": "mlp.c_fc1", "mlp.up_proj": "mlp.c_fc2", "mlp.down_proj": "mlp.c_proj"}
    for i in range(8):
        q = f"model.layers.{i}.self_attn."
        s[f"transformer.h.{i}.attn.kv_proj.weight"] = torch.cat([s.pop(q + "k_proj.weight"), s.pop(q + "v_proj.weight")])
    for old, new in names.items():
        s = {k.replace(old, new): v for k, v in s.items()}
    m.load_state_dict(s, strict=True)
    m = m.to(DEV).eval()
    t = Tap(m.param_proj)

    def f(x):
        T, L = x.shape[1], max(lags)
        y, k = leftpad(x, 32 + L)
        d = pd.date_range("2018-11-26", periods=33, freq="W-MON")[:33]
        tf = np.stack([g(d) for g in time_features_from_frequency_str("s")], 1)
        tf = torch.tensor(tf, dtype=torch.float32, device=x.device)
        past = torch.cat([tf[:1].expand(L, -1), tf[:32]]).expand(len(x), -1, -1)
        m(y, k.float(), past_time_feat=past, future_time_feat=tf[None, :1].expand(len(x), -1, -1))
        return t.v[:, -min(T, 32):]
    return f


def toto2(size):
    sys.path.insert(0, str(SRC / "toto/toto2"))
    from toto2 import Toto2Model
    m = Toto2Model.from_pretrained(f"Datadog/Toto-2.0-{size}").to(DEV).eval()
    t = Tap(m.output_head)

    def f(x):
        y, k = leftpad(x, up(x, m.config.patch_size))
        m(y[:, None], k[:, None], torch.ones_like(k[:, None]), torch.zeros(len(x), 1, dtype=torch.long, device=x.device))
        return t.v[:, 0]
    return f


def timestral(size):
    sys.path.insert(0, str(SRC / "timestral/src"))
    from timestral import TimestralForecaster
    m = TimestralForecaster.from_pretrained(f"mistralai/Timestral-{size}")
    m = getattr(m, "model", m).to(DEV).float().eval()
    t = Tap(m.transformer, pre=False)

    def f(x):
        y, k = leftpad(x, up(x, 32))
        m.predict_block(y, k, torch.arange(len(x), device=x.device), 1)
        return t.v
    return f


def t0():
    from t0 import T0Forecaster
    m = T0Forecaster.from_pretrained("theforecastingcompany/t0-alpha").to(DEV).eval()
    t = Tap(m.transformer, pre=False)

    def f(x):
        m.predict(x, horizon=1)
        return t.v
    return f


def mantis():
    sys.path.insert(0, str(SRC / "mantis/src"))
    from mantis.architecture import MantisV1
    m = MantisV1(device=DEV).from_pretrained("paris-noah/Mantis-8M").to(DEV).eval()
    return lambda x: m(torch.nn.functional.interpolate(x[:, None], size=512, mode="linear", align_corners=False))


def remote(folder, repo, cls, norm):
    """Model code from the hub, read before use and imported from a local copy (no trust_remote_code)."""
    import importlib

    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    sys.path.insert(0, str(STORE / "remote"))
    mod, conf, name = cls
    C = getattr(importlib.import_module(f"{folder}.{conf[0]}"), conf[1])
    M = getattr(importlib.import_module(f"{folder}.{mod}"), name)
    # built from the config and loaded strictly: from_pretrained in transformers 5 leaves the rotary buffers uninitialised
    c = C.from_pretrained(repo)
    c._attn_implementation = "eager"
    m = M(c)
    m.load_state_dict(load_file(hf_hub_download(repo, "model.safetensors")), strict=True)
    m = m.to(DEV).float().eval()
    assert all(b[0] == 1 for n, b in m.named_buffers() if n.endswith("inv_freq"))
    k = getattr(m.config, "input_token_len", 1)

    def f(x):
        y = znorm(x) if norm else x                       # generate() does this by default in Timer and Sundial
        if k > 1:                                         # patch models: pad on the left with the mean
            y = leftpad(y, up(y, k))[0]
        return m.model(input_ids=y[..., None] if folder == "time_moe" else y, use_cache=False, return_dict=True).last_hidden_state
    return f


MODELS = {
    "chronos-bolt-tiny": lambda: chronos("amazon/chronos-bolt-tiny"),
    "chronos-bolt-small": lambda: chronos("amazon/chronos-bolt-small"),
    "chronos-bolt-base": lambda: chronos("amazon/chronos-bolt-base"),
    "chronos-t5-small": lambda: chronos("amazon/chronos-t5-small"),
    "chronos-2": lambda: chronos("amazon/chronos-2"),
    "chronos-3-tiny": lambda: chronos("amazon/chronos-3-tiny"),
    "chronos-3-small": lambda: chronos("amazon/chronos-3-small"),
    "timesfm-2.5-200m": timesfm25,
    "moirai-2.0-small": moirai2,
    "moirai-1.1-small": moirai11,
    "moment-1-small": lambda: moment("small"),
    "moment-1-base": lambda: moment("base"),
    "tirex-2": tirex2,
    "ttm-r2 (zero pad)": lambda: ttm("zero"),
    "ttm-r2 (mean pad)": lambda: ttm("mean"),
    "tspulse-r1": tspulse,
    "flowstate-r1": flowstate,
    "lag-llama": lagllama,
    "toto-2.0-4m": lambda: toto2("4m"),
    "toto-2.0-22m": lambda: toto2("22m"),
    "timestral-5m": lambda: timestral("5M"),
    "timestral-28m": lambda: timestral("28M"),
    "t0-alpha": t0,
    "mantis-8m": mantis,
    "timer-84m": lambda: remote("timer", "thuml/timer-base-84m", ("modeling_timer", ("configuration_timer", "TimerConfig"), "TimerForPrediction"), True),
    "sundial-128m": lambda: remote("sundial", "thuml/sundial-base-128m", ("modeling_sundial", ("configuration_sundial", "SundialConfig"), "SundialForPrediction"), True),
    "time-moe-50m (z-scored, as documented)": lambda: remote("time_moe", "Maple728/TimeMoE-50M", ("modeling_time_moe", ("configuration_time_moe", "TimeMoeConfig"), "TimeMoeForPrediction"), True),
    "time-moe-50m (raw input)": lambda: remote("time_moe", "Maple728/TimeMoE-50M", ("modeling_time_moe", ("configuration_time_moe", "TimeMoeConfig"), "TimeMoeForPrediction"), False),
}


def run(f, X, batch):
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            h = f(torch.tensor(X[i:i + batch], dtype=torch.float32, device=DEV)).float()
            if h.ndim == 3:
                h = h.flatten(1) if h.shape[1] <= 4 else torch.cat([h.mean(1), h[:, -1]], 1)
            out.append(h.cpu().numpy())
    return np.concatenate(out)


# ---------- data ----------
def subset(name, n=20000):
    if name == "x5":
        X = np.load(ROOT / "data/x5/weekly.npz")["X"]
        g = np.arange(len(X))
    else:
        z = np.load(ROOT / "data/retail_windows.npz")
        X, g = z["X"], z["P"]
    i = np.sort(np.random.default_rng(0).permutation(len(X))[:n])      # same rows as normcausal.leakage.x5_embeddings
    X, g = X[i], g[i]
    if name == "x5":
        return X, np.random.default_rng(1).random(n) < 0.7
    return X, (np.random.default_rng(1).random(g.max() + 1) < 0.7)[g]  # split by product


def shuffled(X):
    """Same windows, but each gets the (mean, SD) of another: shape says nothing about level or scale."""
    j = np.random.default_rng(2).permutation(len(X))
    m, s = X.mean(1, keepdims=True), X.std(1, keepdims=True)
    return (X - m) / s * s[j] + m[j]


# ---------- measurements ----------
SHIFTS = {"shift +1": (1, 1), "shift +10": (1, 10), "shift +100": (1, 100), "scale x0.1": (.1, 0), "scale x10": (10, 0), "scale x100": (100, 0), "both 10x+10": (10, 10)}


def rel(E, F):
    """Median change, relative to the typical distance between two different series in the same embedding."""
    j = np.random.default_rng(3).permutation(len(E))
    return np.median(np.linalg.norm(F - E, axis=1)) / np.median(np.linalg.norm(E - E[j], axis=1))


def relnorm(E, F):
    return np.median(np.linalg.norm(F - E, axis=1) / np.linalg.norm(E, axis=1))


def probe(E, t, tr):
    """Held-out R2: ridge on all features (as in normcausal.leakage) and boosted trees on 64 components.

    Noise of 0.1% of each feature's SD is added first. Without it the trees read level off float32 rounding error:
    the z-scored window, which cannot contain it, then scores R2 = 0.31 on the shuffled control."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge
    from sklearn.metrics import r2_score

    from normcausal.retail import compress
    E = E + 1e-3 * E[tr].std(0) * np.random.default_rng(4).standard_normal(E.shape, dtype=np.float32)
    Z = (E - E[tr].mean(0)) / (E[tr].std(0) + 1e-6)
    pc = compress(E, np.flatnonzero(tr), min(64, E.shape[1]))
    t = np.stack(t, 1)
    R = Ridge(100).fit(Z[tr], t[tr]).predict(Z[~tr])
    out = []
    for k in range(t.shape[1]):
        b = np.nan                                        # trees for level and log SD only; the shape checks use ridge
        if k < 2:
            b = r2_score(t[~tr, k], HistGradientBoostingRegressor(max_iter=300, random_state=0).fit(pc[tr], t[tr, k]).predict(pc[~tr]))
        out.append((r2_score(t[~tr, k], R[:, k]), b))
    return out


def targets(X):
    m, s = X.mean(1), X.std(1)
    z = (X - m[:, None]) / s[:, None]
    return [m, np.log(s), z[:, -1], z.max(1)]                          # two hidden quantities, two shape checks


def measure(name, f, batch):
    rows = []
    for data in ("x5", "retail"):
        X, tr = subset(data)
        t0_ = time.time()
        E = run(f, X, batch)
        dt = time.time() - t0_
        assert np.isfinite(E).all(), f"{np.mean(~np.isfinite(E))} non-finite"
        r = dict(model=name, data=data, dim=E.shape[1], seconds=round(dt, 1))
        for k, (a, b) in SHIFTS.items():
            F = run(f, a * X[:2000] + b, batch)
            r[k], r[k + " (rel. norm)"] = rel(E[:2000], F), relnorm(E[:2000], F)
        for lab, D, V in (("", E, X), (" | shuffled", None, shuffled(X))):
            D = run(f, V, batch) if D is None else D
            for q, (ri, bo) in zip(("level", "logsd", "last z", "max z"), probe(D, targets(V), tr)):
                r[f"R2 {q} ridge{lab}"], r[f"R2 {q} boosted{lab}"] = ri, bo
        rows.append(r)
        print({k: (round(v, 7) if isinstance(v, float) else v) for k, v in r.items() if "rel. norm" not in k}, flush=True)
    return rows


def save(rows, path, keys):
    d = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path)
        new = set(map(tuple, d[keys].astype(str).to_numpy()))
        d = pd.concat([old[[tuple(k) not in new for k in old[keys].astype(str).to_numpy()]], d])
    d.to_csv(path, index=False)


REFERENCE = {"z-scored window (no model)": lambda x: znorm(x, 0.0), "raw window (no model)": lambda x: x}


def bias_job(c):
    name, gamma, seed, n, epochs = c
    import normcausal.x5 as x5
    os.chdir(ROOT)
    x5.EMB = str(STORE / "full" / (slug(name) + ".npy"))
    return [dict(r, model=name) for r in x5.one(("chronos", gamma, seed, n, epochs))]


def sixteen(name):
    """Level and log SD from the 16 components the effect estimator actually sees (split and trees as in normcausal.leakage)."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.metrics import r2_score

    from normcausal.retail import compress
    X, tr = subset("x5")
    i = np.sort(np.random.default_rng(0).permutation(200039)[:20000])
    pc = compress(np.load(STORE / "full" / (slug(name) + ".npy"), mmap_mode="r")[i], np.flatnonzero(tr), 16)
    r = [r2_score(v[~tr], HistGradientBoostingRegressor(max_iter=300, random_state=0).fit(pc[tr], v[tr]).predict(pc[~tr])) for v in targets(X)[:2]]
    save([dict(model=name, r2_level_16=r[0], r2_logsd_16=r[1])], RES / "sixteen.csv", ["model"])


def slug(s):
    return "".join(c if c.isalnum() or c in ".-" else "_" for c in s)


def main():
    cmd, names = sys.argv[1], sys.argv[2:]
    batch = int(os.environ.get("BATCH", 500))
    if cmd == "bias":
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        seeds = range(int(os.environ.get("SEEDS", 10)))
        with ProcessPoolExecutor(int(os.environ.get("WORKERS", 3)), mp_context=mp.get_context("spawn")) as ex:
            for name in names:
                t = time.time()
                sixteen(name)
                rows = sum(ex.map(bias_job, [(name, 1.0, s, 80000, 20) for s in seeds]), [])
                save(rows, RES / "bias.csv", ["model", "seed", "gamma"])
                print(name, round(time.time() - t), "s", flush=True)
        return
    for name in names or MODELS:
        try:
            f = (REFERENCE | MODELS)[name]
            f = f if name in REFERENCE else f()
            if cmd == "embed":
                save(measure(name, f, batch), RES / "sweep.csv", ["model", "data"])
            elif cmd == "shape":
                for T in (16, 32):
                    x = torch.tensor(subset("x5" if T == 16 else "retail")[0][:8], dtype=torch.float32, device=DEV)
                    with torch.no_grad():
                        print(name, T, tuple(f(x).shape), flush=True)
            elif cmd == "full":
                (STORE / "full").mkdir(exist_ok=True)
                X = np.load(ROOT / "data/x5/weekly.npz")["X"]
                E = run(f, X, batch)
                np.save(STORE / "full" / (slug(name) + ".npy"), E)
                print(name, E.shape, flush=True)
        except Exception as e:
            import traceback
            traceback.print_exc()
            print("FAILED", name, type(e).__name__, str(e)[:300], flush=True)
        f = None
        import gc
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
