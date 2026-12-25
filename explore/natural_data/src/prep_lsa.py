"""Build the county x fiscal-year table for design A. Prints only history/treatment checks, never outcomes."""
import re, sys
import numpy as np, pandas as pd
R = sys.argv[1]                      # data/natural/lsa
FILES = {2017: "2017_LSA_List.xlsx", 2018: "2017-2018_LSA_list.xlsx", 2019: "2019_LSA_List.xlsx", 2020: "2020_LSA_List.xlsx",
         2021: "Final-2021-LSA-List.xlsx", 2022: "Corrected_LSA_November_15-2021_BLS_verified.xlsx",
         2023: "LSA_List_FY_2023_Final.xlsx", 2024: "2024-FINAL-LSA.xlsx", 2025: "FY2025_LSAList_FINAL.xlsx"}
# (column of area name, column of parent civil jurisdiction)
COLS = {2017: (2, 3), 2018: (2, 3), 2019: (2, 3), 2020: (2, 3), 2021: (4, 5), 2022: (1, 2), 2023: (2, 3), 2024: (3, 4), 2025: (2, 4)}
# Qualifying rates printed in the Federal Register notices (data/natural/lsa/fr); used for the local version and the rule check only.
THR = {2017: 6.93, 2018: 6.1453, 2019: 6.0, 2020: 6.0, 2021: 6.0, 2022: 7.03, 2023: 8.05, 2024: 6.0, 2025: 6.0}
NE = {"09", "23", "25", "33", "44", "50"}

# Names in the lists that differ from the BLS county names.
ALIAS = {"augusta-richmond county (consolidated) city, ga": "richmond county, ga", "columbus (consolidated) city, ga": "muscogee county, ga", "new orleans city, la": "orleans parish, la", "macon-bibb county, ga": "bibb county, ga", "district of columbia, dc": "district of columbia", "washington city, dc": "district of columbia"}

def key(s):
    s = re.sub(r"\s*\(CN\d+\)", "", re.sub(r"\s+", " ", str(s))).strip().lower().replace(".", "").replace("'", "")
    s = ALIAS.get(s, s)
    return re.sub(r"\s*,\s*", ", ", s)

ur = pd.read_parquet(f"{R}/laus/county_ur.parquet")
ur = ur[~ur.fips.str[:2].isin(NE | {"72"})]
names = ur.groupby("fips").name.last()
w = ur.pivot_table(index="fips", columns="period", values="ur")
k2f = {key(n): f for f, n in names.items()}
print("counties", len(names), "duplicate names", len(names) - len(k2f))
sai = {}
for y in range(2015, 2024):
    x = pd.read_excel(f"{R}/saipe/est{y % 100}all.xls", header=None, dtype=str, engine="xlrd")
    h = next(i for i in range(8) if str(x.iloc[i, 0]).startswith("State FIPS"))
    c = {str(v).strip(): j for j, v in enumerate(x.iloc[h])}
    pov = next(j for v, j in c.items() if v.startswith("Poverty Percent, All Ages")); inc = next(j for v, j in c.items() if v.startswith("Median Household Income"))
    b = x.iloc[h + 1:]
    f = b[0].str.zfill(2) + b[1].str.zfill(3)
    sai[y] = pd.DataFrame({"fips": f, "pov": pd.to_numeric(b[pov], errors="coerce"), "inc": pd.to_numeric(b[inc], errors="coerce")}).dropna(subset=["fips"]).set_index("fips")
rows, miss = [], []
for fy, fn in FILES.items():
    x = pd.read_excel(f"{R}/raw/{fn}", header=None, dtype=str).iloc[1:]
    a, c = COLS[fy]
    area, civ = x[a].map(key), x[c].map(key)
    area = area.map(lambda n: re.sub(r", tx$", " county, tx", n) if fy == 2018 and n != "de witt, tx" and re.sub(r", tx$", " county, tx", n) in k2f else n)
    area = area.replace("de witt, tx", "dewitt county, tx")
    whole = {k2f[n] for n in area if n in k2f}
    # partially listed: a parent county named on a row whose area is not itself a county
    part = set()
    for n, p in zip(area, civ):
        if n in k2f: continue
        base = n.replace("balance of ", "")
        hits = [k2f[q] for q in {base, p} if q in k2f]
        m = re.match(r"(.+?) counties, (\w\w)$", p)
        if m: hits += [k2f[q] for q in (f"{z.strip()} county, {m[2]}" for z in m[1].split("/")) if q in k2f]
        part |= set(hits)
        if not hits and not re.search(r", (pr|ct|me|ma|nh|ri|vt)$", n): miss.append((fy, n, p))
    win = [f"{y}-{m:02d}" for y in (fy - 3, fy - 2) for m in range(1, 13)]
    gap = [f"{fy - 1}-{m:02d}" for m in range(1, 7)]
    d = w[win].copy(); d.columns = [f"x{i:02d}" for i in range(24)]
    d["y1"] = w[gap].mean(axis=1, skipna=False)
    d = d.join(sai[fy - 2])
    d["a"] = d.index.isin(whole).astype(int); d["partial"] = d.index.isin(part) & ~d.index.isin(whole)
    d["fy"], d["thr"] = fy, THR[fy]
    rows.append(d.reset_index())
d = pd.concat(rows); X = d[[f"x{i:02d}" for i in range(24)]]
print("unmatched non-county rows:", len(miss)); print(pd.DataFrame(miss).drop_duplicates(1).to_string())
print("dropped partial", int(d.partial.sum()), "| incomplete window", int(X.isna().any(axis=1).sum()))
d = d[~d.partial & X.notna().all(axis=1)].reset_index(drop=True)
for c in ("y1", "pov", "inc"): print("missing", c, int(d[c].isna().sum()))
m = d.filter(regex=r"^x\d\d$").mean(axis=1); s = d.filter(regex=r"^x\d\d$").std(axis=1, ddof=0)
d["rule"] = (m >= d.thr).astype(int)
g = d.assign(m=m, agree=d.a == d.rule, local=(m - d.thr).abs() <= 2).groupby("fy")
print(g.agg(n=("a", "size"), listed=("a", "sum"), rule=("rule", "sum"), agree=("agree", "mean"), local=("local", "sum")).round(3).to_string())
print("smallest window sd", s.min(), "share sd<0.2", (s < .2).mean(), "states", d.fips.str[:2].nunique(), "counties", d.fips.nunique())
d.to_parquet(f"{R}/panel.parquet")
