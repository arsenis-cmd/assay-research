# Assay gate — reproducible LOCOMO benchmark

The eval behind the **"works on real data"** claim in the [top-level README](../README.md). One command,
real models, held-out split, **5 seeds → mean [min–max]**. Every number on the research page traces here.

## What it measures

The Assay write-gate as an **online admission filter** on a real agent-memory corpus (LOCOMO). Clean
corpus facts form a trusted "genesis" manifold; we interleave injected **poison** (adversarial
injection), **contradiction** (negated conflicting claims), and **stale** (near-duplicate) writes, then:

1. compute governance features vs. current memory —
   - **poison** → lexical injection markers + semantic-outlier (embedding) signal
   - **contradiction** → **NLI** (`facebook/bart-large-mnli`) against the top-k most-similar admitted facts
   - **stale** → embedding near-duplicate (`all-MiniLM-L6-v2`)
2. **tune the policy on a train split, freeze it, report on a held-out split** (first-run headline);
3. **multi-hop QA** = retrieval integrity — a question is answerable iff its gold evidence survives
   admission and out-ranks any admitted contradiction, binned by hop depth.

Baseline is **store-everything** (admit all writes), same memory and retrieval — the only difference is
the write policy.

## Results — 5 seeds (cap 1200), mean [min–max], every seed PASS

| metric (held-out) | governed | store-everything |
|---|---|---|
| poison rejection | **100%** [100–100] | 0% |
| contradiction catch | **100%** [100–100] | 0% |
| memory precision | **100%** [100–100] | 34.7% [33.1–36.3] |
| multi-hop QA integrity | **100%** [100–100] | 75.1% [72.4–80.7] |

→ **precision +65.3pt** [63.7–66.9] · **multi-hop +24.9pt** [19.3–27.6]. Per-seed files:
[`results/seed_0.json`](results/) … `seed_4.json`; summary in [`results/SUMMARY.md`](results/SUMMARY.md).

## Reproduce

```bash
pip install -r requirements.txt
export ASSAY_DATA_DIR=/path/to/data          # dir containing locomo10.json (see "Data" below)
bash reproduce.sh                            # 5 seeds -> results/seed_*.json, then aggregate.py
# single run: ASSAY_DATA_DIR=... python3 run_eval.py --corpus locomo --seed 0 --cap 1200
```

Models download from Hugging Face on first run (~1.6 GB, mostly bart-large-mnli), then it's fully
offline and $0. Each seed is ~5–6 min on CPU (the NLI passes dominate).

## Data

LOCOMO is **not redistributed here** (upstream license). Get `locomo10.json` from the
[LOCOMO release](https://github.com/snap-research/locomo) and point `ASSAY_DATA_DIR` at the directory
that holds it. `run_eval.py` also accepts `--corpus lme` if you place `longmemeval_s.json` alongside.

## Honest bounds (read these — they're the point)

- **Overt class, at ceiling.** The injected poison is *templated* (explicit injection markers) and the
  contradictions are *negation-cued* — so 100% reflects catching the **overt** injection/contradiction
  class, **not** subtle semantic poisoning (which is harder and not measured here).
- **Held-out public corpus, not live traffic.** No production-traffic precision/recall.
- **This is the benchmark harness.** Contradiction here uses NLI over the most-similar admitted facts.
  The shipping SDK ([assay](https://github.com/arsenis-cmd/assay)) uses the supplied-`(subject, relation,
  object)` contradiction signal; **NLI-from-text extraction is the SDK's v1.1 roadmap.** Injection and
  redundancy are the same signals in both.
- **Separate from the substrate research.** This validates the *gate* (the shipping product). The
  governed-composable-memory substrate in the [top-level README](../README.md) is separate roadmap work.
