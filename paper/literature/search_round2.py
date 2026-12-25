"""Second round: forward citations of papers found in round 1, and wording learned from them. Writes hits_round2.csv, queries_round2.csv."""
import datetime
import sys

import pandas as pd

sys.path.insert(0, "paper/literature")
import search as s

SEEDS = {"Schulte2025": ("Adjustment for Confounding using Pre-Trained Representations", None),
         "BeWary2026": ("Be Wary of Your Time Series Preprocessing", None),
         "Huang2024": ("An Empirical Examination of Balancing Strategy for Counterfactual Estimation on Time Series", None),
         "RICB_all": ("Bounds on Representation-Induced Confounding Bias for Treatment Effect Estimation", None),
         "NonstationaryTransformers": ("Non-stationary Transformers: Exploring the Stationarity in Time Series Forecasting", '"treatment effect" OR counterfactual OR "causal effect" OR confounding OR confounder')}
s.OA = ['("pre-trained representations" OR "pretrained representations" OR "pre-trained embeddings" OR "foundation model embeddings") AND (confounding OR confounder OR "treatment effect")',
        '(normalization OR normalisation) AND ("strips" OR "discards" OR "removes" OR "erases") AND (level OR magnitude OR scale) AND "time series" AND (causal OR treatment OR confounding)',
        '("absolute level" OR "absolute values" OR "baseline level") AND normalization AND ("treatment effect" OR confounding) AND (patient OR longitudinal OR "time series")',
        '("counterfactual" OR "treatment effect") AND "over time" AND (normalization OR scaling OR standardization) AND (transformer OR recurrent OR "neural network")',
        '("collapsing" OR "coarsening" OR "discretization" OR "categorization") AND confounder AND "residual confounding" AND (bias) AND (continuous)',
        '("pre-processing" OR preprocessing) AND ("induced confounding" OR "induces confounding" OR "introduces confounding" OR "residual confounding")',
        '("foundation model" OR "foundation models") AND "time series" AND embeddings AND ("causal inference" OR "treatment effect" OR confounding)']


def cites(name):
    t, flt = SEEDS[name]
    d = s.json.loads(s.get("https://api.openalex.org/works?" + s.urllib.parse.urlencode({"filter": "title.search:" + t.replace(":", " ").replace(",", " "), "per-page": 10})))
    ids = [w["id"].split("/")[-1] for w in d["results"] if (w["title"] or "").lower()[:35] == t.lower()[:35]]
    if not ids:
        return "cites:" + name, "seed not found", 0, []
    return s.openalex("cites:" + name, f"cites:{'|'.join(ids)}" + (f",title_and_abstract.search:{flt}" if flt else ""), flt or "all citing works")


with s.ThreadPoolExecutor(3) as ex:
    jobs = [ex.submit(s.openalex, "openalex", "title_and_abstract.search:" + q, q) for q in s.OA] + [ex.submit(cites, n) for n in SEEDS]
    res, fail = [], []
    for j in jobs:
        try:
            res.append(j.result())
        except Exception as e:
            fail.append(str(e))
pd.DataFrame([(datetime.date.today(), a, q, t, len(o)) for a, q, t, o in res], columns=["date", "source", "query", "total_hits", "retrieved"]).to_csv(s.OUT + "queries_round2.csv", index=False)
h = pd.DataFrame([r for *_, o in res for r in o])
h["key"] = h.title.str.lower().str.replace(r"[^a-z0-9]", "", regex=True)
h = h.drop_duplicates("key")
old = set(pd.read_csv(s.OUT + "hits.csv").key)
h["new"] = ~h.key.isin(old)
h.drop(columns="abstract").to_csv(s.OUT + "hits_round2.csv", index=False)
print([(a, t, len(o)) for a, q, t, o in res], "failures", fail, "unique", len(h), "new", int(h.new.sum()))
x = (h.title + " " + h.abstract.fillna("")).str.lower()
k = h[x.str.contains(r"confound|treatment effect|causal|counterfactual") & x.str.contains(r"time.series|longitudinal|sequen|pre-?trained|representation|foundation") & x.str.contains(r"normali[sz]|scaling|pre-?process|representation|embedding|foundation")]
for r in k.sort_values(["source", "year"], ascending=False).itertuples():
    print(r.year, r.source[:22], "|", r.title[:115], "|", r.doi or r.id)
