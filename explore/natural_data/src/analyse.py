"""Pre-stated analysis (see DESIGN.md). Usage: analyse.py {A|A_local|A_aspublished|B|selftest} data_root out_dir"""
import os, sys, warnings
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[k] = "1"
import numpy as np, pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings("ignore")
SPLITS, K = 5, 5
ARMS = ("none", "raw", "z", "z+stats", "revin", "emb", "emb+stats")
CON = (("z", "z+stats"), ("z", "raw"), ("emb", "emb+stats"), ("z", "revin"))

def learner(kind):
    if kind == "linear": return make_pipeline(StandardScaler(), RidgeCV(np.logspace(-2, 3, 12)))
    return HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, max_leaf_nodes=8, min_samples_leaf=20, random_state=0)

def folds(groups, seed):
    return [te for _, te in GroupKFold(K, shuffle=True, random_state=seed).split(groups, groups=groups)]

def feats(arm, X, st, z, E, tr):
    if arm.startswith("emb"):
        sc = StandardScaler().fit(E[tr]); F = PCA(16, random_state=0).fit(sc.transform(E[tr])).transform(sc.transform(E))
        return np.c_[F, st] if arm == "emb+stats" else F
    return {"raw": X, "z": z, "revin": z, "z+stats": np.c_[z, st]}[arm]

def oof(arm, kind, X, st, z, E, T, per, fs):
    """Out-of-fold prediction of each column of T, fitted within period."""
    P = np.zeros_like(T)
    for te in fs:
        mte = np.zeros(len(T), bool); mte[te] = True
        for p in np.unique(per):
            tr, q = np.flatnonzero(~mte & (per == p)), np.flatnonzero(mte & (per == p))
            if len(q) == 0: continue
            if arm == "none": P[q] = T[tr].mean(0); continue
            F = feats(arm, X[per == p], st[per == p], z[per == p], None if E is None else E[per == p], np.searchsorted(np.flatnonzero(per == p), tr))
            pos = np.searchsorted(np.flatnonzero(per == p), q); ptr = np.searchsorted(np.flatnonzero(per == p), tr)
            for j in range(T.shape[1]):
                P[q, j] = learner(kind).fit(F[ptr], T[tr, j]).predict(F[pos])
    return P

def ci(th, psi, g):
    c = pd.Series(psi).groupby(g).sum().to_numpy(); G = len(c); se = np.sqrt(G / (G - 1) * (c ** 2).sum()); t = stats.t.ppf(.975, G - 1)
    return dict(est=th, se=se, lo=th - t * se, hi=th + t * se)

def run(name, X, a, Y, per, grp, E, revin_ok, out):
    """Y: dict of outcomes. Rows must be sorted by nothing in particular."""
    m, s = X.mean(1), X.std(1); z = (X - m[:, None]) / s[:, None]; st = np.c_[m, np.log(s)]
    a = a.astype(float); ys = list(Y); rows, psis, leak = [], {}, []
    for kind in ("linear", "boosted"):
        for arm in ARMS:
            if E is None and arm.startswith("emb"): continue
            cols = [y for y in ys if arm != "revin" or y in revin_ok]
            th, ps, ess = {y: [] for y in cols}, {y: [] for y in cols}, []
            for sd in range(SPLITS):
                fs = folds(grp, sd)
                T = np.c_[a, np.stack([(Y[y] - m) / s if arm == "revin" else Y[y] for y in cols], 1)]
                P = oof(arm, kind, X, st, z, E, T, per, fs)
                ra = a - P[:, 0]; ess.append((ra ** 2).mean())
                for j, y in enumerate(cols):
                    g = m + s * P[:, j + 1] if arm == "revin" else P[:, j + 1]
                    ry = Y[y] - g; t = (ra * ry).sum() / (ra ** 2).sum()
                    th[y].append(t); ps[y].append(ra * (ry - t * ra) / (ra ** 2).sum())
            for y in cols:
                psis[kind, arm, y] = (np.mean(th[y]), np.mean(ps[y], 0))
                rows.append(dict(study=name, outcome=y, learner=kind, kind="estimate", arm=arm, n=len(a), treated=int(a.sum()), resid_var_a=np.mean(ess), **ci(*psis[kind, arm, y], grp)))
            print(name, kind, arm, "done", flush=True)
        for y in ys:
            for p, q in CON:
                if (kind, p, y) in psis and (kind, q, y) in psis:
                    (t1, f1), (t2, f2) = psis[kind, p, y], psis[kind, q, y]
                    rows.append(dict(study=name, outcome=y, learner=kind, kind="contrast", arm=f"{p} minus {q}", n=len(a), treated=int(a.sum()), **ci(t1 - t2, f1 - f2, grp)))
        for arm in ("z", "emb"):
            if E is None and arm == "emb": continue
            P = oof(arm, kind, X, st, z, E, m[:, None], per, folds(grp, 0))[:, 0]
            r2 = 1 - ((m - P) ** 2).sum() / sum(((m[per == p] - m[per == p].mean()) ** 2).sum() for p in np.unique(per))
            rows.append(dict(study=name, outcome="level", learner=kind, kind="R2 of level", arm=arm, n=len(a), est=r2))
    # Theory check, linear: beta * Delta, using unlisted units only for beta.
    num = den = 0.; rb = {y: [0., 0.] for y in ys}
    for p in np.unique(per):
        i = per == p; Q = np.c_[np.ones(i.sum()), z[i][:, :-2]]; res = lambda v, Q=Q: v - Q @ np.linalg.lstsq(Q, v, rcond=None)[0]
        ra, rm = res(a[i]), res(m[i]); num += ra @ rm; den += ra @ ra
        c = i & (a == 0); Qc = np.c_[np.ones(c.sum()), z[c][:, :-2], np.log(s[c])]; rc = lambda v: v - Qc @ np.linalg.lstsq(Qc, v, rcond=None)[0]
        mm = rc(m[c])
        for y in ys: rb[y][0] += mm @ Y[y][c]; rb[y][1] += mm @ mm
    for y in ys:
        b = rb[y][0] / rb[y][1]
        rows.append(dict(study=name, outcome=y, learner="linear", kind="theory", arm="predicted z bias", n=len(a), est=b * num / den)); rows.append(dict(study=name, outcome=y, learner="linear", kind="theory", arm="beta", n=len(a), est=b))
    r = pd.DataFrame(rows); r.to_csv(f"{out}/results_{name}.csv", index=False); return r

def xcols(d): return d[sorted(c for c in d if len(c) == 3 and c[0] == "x")].to_numpy(float)

if __name__ == "__main__":
    what, root, out = sys.argv[1:4]
    if what == "selftest":
        rng = np.random.default_rng(0); n = 1500; per = np.repeat([0, 1], n); lev = rng.normal(6, 2, 2 * n)
        X = lev[:, None] + rng.normal(0, .5, (2 * n, 24)); g = rng.integers(0, 40, 2 * n)
        a = (X.mean(1) + rng.normal(0, .3, 2 * n) > 6.5).astype(int)
        r = run("selftest", X, a, {"y": X.mean(1) + rng.normal(0, .5, 2 * n), "real_effect_1": .5 * X.mean(1) + a + rng.normal(0, .5, 2 * n)}, per, g, None, {"y"}, out)
    elif what.startswith("A"):
        d = pd.read_parquet(f"{root}/lsa/panel.parquet"); E = np.load(f"{root}/lsa/emb.npy"); X = xcols(d)
        ok = d[["y1", "pov", "inc"]].notna().all(axis=1).to_numpy()
        if what != "A_aspublished": ok = ok & ~((d.fy == 2023) | ((d.fy == 2018) & (d.fips.str[:2] == "48"))).to_numpy()   # DESIGN.md log 1
        if what == "A_local": ok = ok & (np.abs(X.mean(1) - d.thr.to_numpy()) <= 2)
        d, E, X = d[ok], E[ok], X[ok]
        Y = {"Y1 unemployment": d.y1.to_numpy(), "Y2 poverty": d["pov"].to_numpy(), "Y3 100 log income": 100 * np.log(d.inc.to_numpy())}
        r = run(what, X, d.a.to_numpy(), Y, d.fy.to_numpy(), d.fips.str[:2].to_numpy(), E, {"Y1 unemployment", "Y2 poverty"}, out)
    else:
        d = pd.read_parquet(f"{root}/cj/panel.parquet"); E = np.load(f"{root}/cj/emb.npy"); X = xcols(d)
        r = run("B", X, d.a.to_numpy(), {"log spend": d.ylog.to_numpy(), "dollars": d.ydol.to_numpy()}, d.campaign.to_numpy(), d.hh.to_numpy(), E, {"log spend"}, out)
    print(r.drop(columns=["study"]).round(3).to_string())
