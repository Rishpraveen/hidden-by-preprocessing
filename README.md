# Hidden by preprocessing

When does instance normalisation (per-window z-score, RevIN) turn an observed confounder into a hidden one in causal sequence models?

Paper draft: [paper/main.pdf](paper/main.pdf). Scope and open items: [PLAN.md](PLAN.md).

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m pytest -q
.venv/bin/python -m normcausal.run controlled --backbone gru --seeds 5 --workers 5
.venv/bin/python -m normcausal.run tumour --backbone gru --seeds 5 --workers 5
.venv/bin/python -m normcausal.run controlled --denorm --backbone gru --seeds 5 --workers 5    # RevIN with the usual loss; also tumour, transformer
.venv/bin/python -m normcausal.tumour_control                         # final decision by policy or at random
.venv/bin/python -m normcausal.sequence --seeds 5 --workers 6         # plans of several decisions
.venv/bin/python -m normcausal.motivation                             # opening example
.venv/bin/python -m normcausal.placebo                                # placebo check
.venv/bin/python -m normcausal.retail --build && .venv/bin/python -m normcausal.retail --encoder chronos   # needs data/retail.parquet
.venv/bin/python -m normcausal.nsw                                    # needs data/nsw/*.txt
.venv/bin/python -m normcausal.x5_prepare && .venv/bin/python -m normcausal.x5 --embed
.venv/bin/python -m normcausal.x5 --encoder chronos --n 80000 --seeds 10
.venv/bin/python -m normcausal.x5 --encoder gru --n 40000 --seeds 5 --workers 6
.venv/bin/python -m normcausal.ct_official --epochs 40                # needs CT_REPO checkout
.venv/bin/python -m normcausal.leakage
.venv/bin/python -m normcausal.x5_randomisation
.venv/bin/python -m normcausal.lsa_check                              # needs explore/natural_data/src/{get_laus,prep_lsa}.py first
.venv/bin/python -m normcausal.analyse && .venv/bin/python -m normcausal.paper_tables
cd paper && tectonic main.tex
```

The question came from the TCMN prototype (github.com/Reyaz20/TemporalCausalMemoryNetworks); none of its code is included.
The tumour simulator follows Geng et al. (2017), with constants and treatment policy taken from the MIT-licensed
[CausalTransformer](https://github.com/Valentyn1997/CausalTransformer) code.

## Data (not included)
- Online Retail II: https://archive.ics.uci.edu/dataset/502 (combined sheets saved as `data/retail.parquet`)
- NSW, CPS, PSID: https://users.nber.org/~rdehejia/data/ (into `data/nsw/`)
- Labor Surplus Areas: lists from dol.gov, unemployment from BLS via DBnomics (ODbL), poverty from Census SAIPE. Steps in explore/natural_data/REPORT.md
- X5 RetailHero: scikit-uplift-data release `x5-v1` (into `data/x5/`). No licence found; do not redistribute. See [paper/X5_PROVENANCE.md](paper/X5_PROVENANCE.md).
