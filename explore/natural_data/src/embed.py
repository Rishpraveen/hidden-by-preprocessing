"""Frozen Chronos-Bolt tiny embeddings for a window matrix. Run with the repository's venv (read only)."""
import sys, os
os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["OMP_NUM_THREADS"] = "2"
import numpy as np, pandas as pd, torch
from chronos import BaseChronosPipeline
src, out = sys.argv[1:]
torch.set_num_threads(2)
d = pd.read_parquet(src); X = d[sorted(c for c in d if len(c) == 3 and c[0] == "x")].to_numpy(np.float32)
p = BaseChronosPipeline.from_pretrained("amazon/chronos-bolt-tiny", device_map="cpu")
with torch.no_grad():
    f = lambda q: np.concatenate([p.embed(torch.tensor(b))[0].flatten(1).numpy() for b in np.array_split(q, 1 + len(q) // 1000)])
    E = f(X); print(E.shape, "max change under shift and scale", np.abs(f(3 * X[:500] + 7) - E[:500]).max())
np.save(out, E)
