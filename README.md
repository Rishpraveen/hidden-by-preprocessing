# Hidden by preprocessing

When does instance normalisation (per-window z-score, RevIN) turn an observed confounder into a hidden one in causal sequence models?

Status: early experiments. See [PLAN.md](PLAN.md).

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m pytest -q
.venv/bin/python -m normcausal.run controlled --backbone gru --seeds 5 --workers 5
.venv/bin/python -m normcausal.run tumour --backbone gru --seeds 5 --workers 5
.venv/bin/python -m normcausal.analyse
```

The question came from the TCMN prototype (github.com/Reyaz20/TemporalCausalMemoryNetworks); none of its code is included.
The tumour simulator follows Geng et al. (2017), with constants and treatment policy taken from the MIT-licensed
[CausalTransformer](https://github.com/Valentyn1997/CausalTransformer) code.
