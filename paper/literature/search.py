"""Reproducible search: OpenAlex, arXiv, and forward citations. Writes hits.csv and queries.csv.
Queries name the idea in several fields' vocabulary; no author names are used as search terms."""
import datetime
import json
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

OUT = "paper/literature/"
OA = [  # OpenAlex title-and-abstract boolean queries
    '("instance normalization" OR "reversible instance normalization" OR RevIN) AND ("treatment effect" OR counterfactual OR "causal effect" OR confounding OR confounder)',
    '("window normalization" OR "per-window normalization" OR "series-wise normalization" OR "local normalization") AND ("treatment effect" OR "causal effect" OR confounding)',
    '(normalization OR standardization OR preprocessing) AND "time series" AND ("confounding bias" OR "omitted variable bias" OR "hidden confounding")',
    '(preprocessing OR "feature scaling" OR normalization) AND ("treatment effect estimation" OR "causal effect estimation") AND (bias OR identifiability)',
    '(ipsatization OR "within-person standardization" OR "within-subject standardization" OR "person-mean centering") AND (confounding OR "causal effect")',
    '("within-person centering" OR "group mean centering" OR "cluster mean centering") AND ("time-varying confounding" OR confounder)',
    '("representation-induced confounding" OR "confounding information loss" OR "loss of confounding information")',
    '("time series foundation model" OR "time-series foundation model" OR "pretrained forecasting model") AND ("treatment effect" OR "causal effect" OR counterfactual OR intervention)',
    '(scale-invariant OR "scale invariance" OR "affine invariant") AND ("treatment effect" OR "causal inference") AND ("time series" OR longitudinal)',
    '("batch effect correction" OR "global signal regression" OR "library size normalization") AND confounding AND ("causal inference" OR "treatment effect")',
    '(embedding OR embeddings OR "pretrained representation") AND "sufficient" AND confounding AND "treatment effect" AND ("time series" OR longitudinal OR text)',
    '("difference-in-differences" OR "fixed effects") AND ("lagged outcome" OR "lagged dependent variable") AND "selection on" AND outcome AND (bias OR bracketing)',
    '(normalisation OR standardisation) AND ("treatment effect" OR "causal effect") AND ("time series" OR "panel data")',
]
AX = ['abs:"instance normalization" AND (abs:"treatment effect" OR abs:counterfactual OR abs:confounding OR abs:confounder)',
      'abs:RevIN AND (abs:causal OR abs:intervention OR abs:counterfactual OR abs:covariate)',
      'abs:normalization AND abs:"time series" AND (abs:confounding OR abs:confounder OR abs:"treatment effect")',
      'abs:preprocessing AND (abs:"treatment effect" OR abs:"causal effect") AND (abs:bias OR abs:confounding)',
      'abs:"foundation model" AND abs:"time series" AND (abs:"treatment effect" OR abs:"causal effect" OR abs:interventional)',
      'abs:standardization AND abs:confounding AND (abs:longitudinal OR abs:"time series")',
      'abs:"representation" AND abs:"confounding bias" AND (abs:"treatment effect" OR abs:CATE)',
      'abs:"scale information" AND abs:"time series" AND abs:normalization',
      'abs:"over-stationarization" OR abs:"over-stationary"']
CITES = {"RevIN": "Reversible Instance Normalization for Accurate Time-Series Forecasting against Distribution Shift",
         "RICB": "Bounds on Representation-Induced Confounding Bias for Treatment Effect Estimation",
         "CausalTransformer": "Causal Transformer for Estimating Counterfactual Outcomes"}
CITE_FILTER = {"RevIN": '"treatment effect" OR counterfactual OR "causal effect" OR confounding OR confounder OR interventional',
               "RICB": '"time series" OR longitudinal OR normalization OR preprocessing OR sequence',
               "CausalTransformer": 'normalization OR scaling OR preprocessing OR "foundation model" OR pretrained'}


def get(url, tries=4):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "literature-search/1.0"}), timeout=40) as r:
                return r.read()
        except Exception as e:
            err = e
            time.sleep(4 * (i + 1))
    raise RuntimeError(f"{url[:120]}: {err}")


def row(w, src, q):
    inv = w.get("abstract_inverted_index") or {}
    words = sorted((p, k) for k, ps in inv.items() for p in ps)
    return dict(source=src, query=q, title=w.get("title") or "", year=w.get("publication_year"), cited=w.get("cited_by_count"),
                doi=w.get("doi") or "", id=w["id"], abstract=" ".join(k for _, k in words))


def openalex(src, flt, q, pages=2):
    out, total = [], None
    for p in range(1, pages + 1):
        sort = "relevance_score:desc" if ".search:" in flt else "publication_date:desc"
        u = "https://api.openalex.org/works?" + urllib.parse.urlencode({"filter": flt, "per-page": 100, "page": p, "sort": sort})
        d = json.loads(get(u))
        total = d["meta"]["count"]
        out += [row(w, src, q) for w in d["results"]]
        if p * 100 >= total:
            break
    return src, q, total, out


def seed_cites(name):
    t = CITES[name].replace(",", " ").replace(":", " ")
    d = json.loads(get("https://api.openalex.org/works?" + urllib.parse.urlencode({"filter": f"title.search:{t}", "per-page": 10})))
    ids = [w["id"].split("/")[-1] for w in d["results"] if (w["title"] or "").lower()[:40] == CITES[name].lower()[:40]]
    if not ids:
        return "cites:" + name, "seed not found", 0, []
    return openalex("cites:" + name, f"cites:{'|'.join(ids)},title_and_abstract.search:{CITE_FILTER[name]}", CITE_FILTER[name])


def arxiv():
    ns, res = {"a": "http://www.w3.org/2005/Atom", "o": "http://a9.com/-/spec/opensearch/1.1/"}, []
    for q in AX:
        x = ET.fromstring(get("https://export.arxiv.org/api/query?" + urllib.parse.urlencode({"search_query": q, "max_results": 100})))
        o = [dict(source="arxiv", query=q, title=" ".join(e.find("a:title", ns).text.split()), year=int(e.find("a:published", ns).text[:4]),
                  cited=None, doi="", id=e.find("a:id", ns).text, abstract=" ".join(e.find("a:summary", ns).text.split())) for e in x.findall("a:entry", ns)]
        res.append(("arxiv", q, int(x.find("o:totalResults", ns).text), o))
        time.sleep(3)
    return res


def main():
    with ThreadPoolExecutor(3) as ex:
        ax = ex.submit(arxiv)
        jobs = [ex.submit(openalex, "openalex", "title_and_abstract.search:" + q, q) for q in OA] + [ex.submit(seed_cites, n) for n in CITES]
        res, fail = [], []
        for j in jobs:
            try:
                res.append(j.result())
            except Exception as e:
                fail.append(str(e))
        try:
            res += ax.result()
        except Exception as e:
            fail.append(str(e))
    pd.DataFrame([(datetime.date.today(), s, q, t, len(o)) for s, q, t, o in res],
                 columns=["date", "source", "query", "total_hits", "retrieved"]).to_csv(OUT + "queries.csv", index=False)
    h = pd.DataFrame([r for *_, o in res for r in o])
    h["key"] = h.title.str.lower().str.replace(r"[^a-z0-9]", "", regex=True)
    h = h.groupby("key", as_index=False).agg(title=("title", "first"), year=("year", "min"), cited=("cited", "max"), doi=("doi", "max"), id=("id", "first"),
                                            n_queries=("query", "nunique"), sources=("source", lambda v: ";".join(sorted(set(v)))), abstract=("abstract", "max"))
    h.drop(columns="abstract").to_csv(OUT + "hits.csv", index=False)
    print(pd.read_csv(OUT + "queries.csv")[["source", "total_hits", "retrieved", "query"]].to_string(max_colwidth=90))
    print("unique works", len(h), "| failures", fail)


if __name__ == "__main__":
    main()
