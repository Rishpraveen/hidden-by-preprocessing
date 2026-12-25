"""Download monthly county unemployment rates (BLS LAUS) from the DBnomics public API into one parquet file."""
import json, sys, time, urllib.parse, urllib.request
import pandas as pd
out = sys.argv[1]
dims = json.dumps({"area_type": ["F"], "measure": ["03"], "seasonal": ["U"]})
rows, off, n = [], 0, 1
while off < n:
    q = urllib.parse.urlencode(dict(dimensions=dims, observations=1, limit=150, offset=off))
    for t in range(4):
        try:
            r = urllib.request.Request("https://api.db.nomics.world/v22/series/BLS/la?" + q, headers={"User-Agent": "research-data-client/1.0"})
            d = json.load(urllib.request.urlopen(r, timeout=120))["series"]; break
        except Exception as e:
            print("retry", off, e, flush=True); time.sleep(5)
    else: raise SystemExit("failed")
    n = d["num_found"]
    for s in d["docs"]:
        if "period" not in s: print("no observations:", s["series_code"], s["series_name"]); continue
        area = s["dimensions"]["area"]
        for p, v in zip(s["period"], s["value"]):
            if p >= "2010": rows.append((area[2:7], s["series_name"].split(" – ")[0], p, v))
    off += len(d["docs"]); print(off, n, flush=True); time.sleep(1)
x = pd.DataFrame(rows, columns=["fips", "name", "period", "ur"]); x["ur"] = pd.to_numeric(x.ur, errors="coerce")
x.to_parquet(out); print(x.shape, x.fips.nunique(), x.period.min(), x.period.max(), x.ur.isna().mean())
