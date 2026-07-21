# LOCOMO benchmark — 5-seed record

Real encoder (`all-MiniLM-L6-v2`) + NLI (`facebook/bart-large-mnli`), cap 1200, tune-on-train →
freeze → held-out test. Produced by [`../run_eval.py`](../run_eval.py) via [`../reproduce.sh`](../reproduce.sh);
regenerate with `python3 ../aggregate.py`.

| seed | verdict | poison | contradiction | precision (gov) | precision (store-all) | Δ precision | multi-hop (gov) | multi-hop (store-all) | Δ multi-hop |
|---|---|---|---|---|---|---|---|---|---|
| 0 | PASS | 100.0% | 100.0% | 100.0% | 33.1% | +66.9 | 100.0% | 75.1% | +24.9 |
| 1 | PASS | 100.0% | 100.0% | 100.0% | 36.3% | +63.7 | 100.0% | 80.7% | +19.3 |
| 2 | PASS | 100.0% | 100.0% | 100.0% | 35.1% | +64.9 | 100.0% | 72.4% | +27.6 |
| 3 | PASS | 100.0% | 100.0% | 100.0% | 35.5% | +64.5 | 100.0% | 72.8% | +27.2 |
| 4 | PASS | 100.0% | 100.0% | 100.0% | 33.3% | +66.7 | 100.0% | 74.4% | +25.6 |

**Mean [min–max]:** poison **100%**, contradiction **100%**, precision **100%** vs store-all
**34.7%** [33.1–36.3] → **+65.3pt** [63.7–66.9]; multi-hop **100%** vs **75.1%** [72.4–80.7] →
**+24.9pt** [19.3–27.6]. All five seeds PASS the preregistered criteria (poison ≥90, precision
uplift ≥15pt, multi-hop uplift ≥8pt, shallower governed depth-slope).

See [`../README.md`](../README.md) for the honest bounds (overt injection/contradiction class; held-out
corpus, not live traffic; NLI is the benchmark path — the SDK uses the supplied-triple signal).
