# Governed, Composable Agent Memory — measured results

*A research program on agent memory that can be **governed** (revoke a bad source and everything
derived from it vanishes, provably), **accumulated without forgetting**, and made a
**differentiable part of a transformer's forward pass**. This page leads with the measured
results. The production substrate implementation is private; what follows is what was proven, at
what scale, and how it was measured.*

The productized front — a drop-in write gate for [Mem0](https://github.com/mem0ai/mem0) — is open
source: **[assay →](https://github.com/arsenis-cmd/assay)**.

---

## The results

Four things, measured. Every experiment was preregistered (pass/fail criteria committed before the
run), seeded, and reproducible; failures are kept in the record (see *Methodology*).

### 1. Sound-complete revocation — provably surgical forgetting

Revoke a poisoned source and **everything that rested solely on it becomes underivable, while
independently-supported knowledge survives** — with **zero leaks**.

- Audited every derivation after a revocation with a per-edge provenance oracle:
  **0 orphans / 124 survivors / 154 audited.** A conclusion is derivable **iff** it retains a
  fully-untainted derivation path.
- **Sound** (0 leaks — nothing revoked stays derivable) **and complete-over-resident**
  (0 revocation-caused deaths — nothing independently supported is wrongly dropped). Revocation is
  *minimal-mutilation belief revision*, measured — not a policy bolted on.

Why it matters: in a vector database, "un-remember everything that came from this compromised
feed" is a cascade of bookkeeping you hope you got right. Here it is an algebraic identity.

### 2. Forgetting-free accumulation — vs. catastrophic forgetting, head-to-head

Same facts, same order, same seed — only the storage mechanism differs. Learn fact-set **A**, then
add fact-set **B**, then re-check recall of **A**.

| | recall(A) before B | **recall(A) after B** | recall(B) |
|---|---|---|---|
| **substrate** | 1.000 | **1.000** (non-destructive) | 0.969 |
| **weight-update baseline** (small model) | 1.000 | **0.000** (catastrophic forgetting) | 1.000 |

The **gap is 1.000.** Adding B left the substrate's recall of A *exactly flat* while the baseline's
*collapsed to zero.*

The result is fair because of two controls:
- **Joint control (the fairness linchpin):** trained on A ∪ B *together*, the baseline model
  reaches recall(A)/recall(B) = **0.984 / 1.000** — it **can** hold both. So the collapse is real
  catastrophic forgetting from the *sequential* regime, not model incapacity or a rigged task.
- **Replay comparison:** the standard mitigation (replay) recovers A only in proportion to how much
  old data you re-store — buffer 12% → 0.125, 50% → 0.500, **100% → 1.000.** Replay buys retention
  by **storing all of A**; the substrate is non-destructive **for free** (no replay buffer, no
  per-task regularization).

### 3. Capacity scales favorably — a soft, growing envelope, not a wall

The obvious objection is "sure, until it fills up." Measured: the usable capacity **grows with
dimension**, and past it the substrate degrades **gracefully** (no cliff).

| dimension D | 1024 | 2048 | 4096 | 8192 | scaling |
|---|---|---|---|---|---|
| recall≥0.95 ceiling (facts/register) | 84 | 152 | 284 | 549 | **grows, slope ≈ 0.90** |
| half-recall capacity N* | 187 | 357 | 633 | 1170 | near-linear (∼ D/log D) |

- **Both** the recall-ceiling **and** a stricter signal-quality (margin) ceiling grow with D — so
  the favorable scaling isn't masking hidden fragility (checked explicitly).
- **Graceful degradation:** past the ceiling, recall declines smoothly over a wide band
  (∼1.6–2.0× N*), not a cliff — categorically unlike the baseline's one-step collapse to zero.

You buy capacity with dimension, and it fails soft. (Honest bound below: this is *per-register*;
production scale comes from sharding across relations **and** dimension.)

### 4. The bridge runs in a forward pass — a differentiable, load-bearing memory

The substrate's read is not a database call bolted beside a model. Inserted into a small (untrained)
transformer's forward pass, it is a **differentiable, content-addressing component whose output
provably depends on what memory holds**:

- **Load-bearing (ablation-confirmed):** changing a stored fact changes the model's output;
  **ablating the read drives that dependence to exactly zero** (dependence ratio ≈ 10³⁰). The
  memory is doing the work, not a memorizing network (the transformer is untrained).
- **Differentiable end-to-end — including *into* the memory:** gradients flow from a loss on the
  output back through the read to the query and **into the stored register** (∂loss/∂memory ≠ 0,
  finite-difference-verified). *The memory contents are a learnable parameter* — a trained system
  could learn what to store, not just read it.
- **Composition runs in the forward pass:** the model retrieves a **derived relationship A→C that
  was never stored** (from stored A→B and B→C, recomputed at read time) at high fidelity, and it is
  **pivot-blind** — the output depends on the *derived* answer, not a lookup of the intermediate.
  Nothing else composes derived relationships *inside* a forward pass.

Separately, the readout was proven — analytically and to machine precision — to be **an attention
operation** (a kernel-attention retrieval followed by a softmax-attention cleanup). Memory-as-
attention is not a metaphor here; it is an identity.

*(Toy scale, untrained — see honest bounds. The point is that the mechanism runs and differentiates,
not a task-performance claim.)*

### And the productized gate works on real data

The open-source write-gate ([assay](https://github.com/arsenis-cmd/assay)), evaluated on public
agent-memory corpora with a **real sentence encoder** and a **held-out** test split (policy tuned on
train, frozen, evaluated on unseen data): **100% poison rejection, 99.2% contradiction catch, +63pt
memory precision vs. store-everything, +29pt multi-hop QA integrity.** These are held-out benchmark
numbers, not production-traffic metrics (see bounds).

---

## The thesis

**Govern what an AI agent *writes* to its memory, not just what it reads** — and the deeper claim
the substrate embodies: **integrity as algebra, not policy.** Revocation is exact subtraction;
"a conclusion survives iff it retains untainted support" is a theorem about the representation, not
a rule you enforce over an opaque store. Because facts are stored as superposed codewords and
derived facts are recomputed on read, governance is *structural* — and the same representation
**composes** (derives unstored relationships) and can become **part of the model** (a differentiable
read). Retrieval was the primitive of the RAG era; **governed, composable memory** is the primitive
of the agent era.

---

## Methodology (why to trust the numbers)

The results are trustworthy because of how they were produced. This is not a highlight reel.

- **Preregistration.** Every experiment had pass/fail criteria and kill conditions committed
  **before** the run. First-run numbers headline; no post-hoc threshold shifts.
- **Kept failures, and self-falsification.** Several experiments **falsified their own preregistered
  hypotheses** — the author predicted a mechanism would work, measured that it didn't, and reported
  the negative. (Two consecutive results ruled out the "obvious" levers before the working one was
  found.) Those negatives are in the record, not sanded away.
- **Clean passes treated as suspicious.** Every "it works perfectly" was interrogated — with fair
  baselines (the forgetting result's *joint control*), ablations (the forward-pass result's read
  ablation), and finite-difference gradient checks. Measurement bugs that would have faked a clean
  pass were caught and fixed *before* the verdict.
- **Honest bounds on the label.** The scope of every claim is stated with it.

A real research narrative has the texture of falsification; a fabricated one doesn't. That texture
is the evidence.

---

## Honest bounds (what's proven, and at what scale)

Stated prominently, because the scope is the point:

- **Lab / toy scale.** The substrate results use synthetic codewords at dimensions up to 8192; the
  forward-pass demonstration uses a **small, untrained** transformer. These prove the *mechanisms*
  (governance, non-destructive accumulation, capacity scaling, differentiable composition) — they
  are **not** a trained-model-at-scale or a task-performance result.
- **No production-traffic benchmark.** The gate's numbers are on **held-out public corpora** with a
  real encoder — strong, but not live production traffic. The next proof is exactly that.
- **Capacity is per-register.** The favorable envelope is per relation-register (≈ 0.07·D facts at
  95% recall); a production knowledge base reaches scale by **sharding across relations** and
  **raising dimension**, not by cramming one register.
- **The forward-pass bridge is demonstrated-to-run, not trained-at-scale.** It runs and
  differentiates at toy scale; training the differentiable read into a real model, and the
  composition/capacity behavior at scale, are open.
- **Traction is early.** This is research with a working SDK front, not a deployed platform.

What is *proven*: governance is sound and complete (measured, zero leaks); accumulation is
non-destructive within a scaling, gracefully-degrading capacity envelope; the read is a
differentiable, load-bearing, attention-shaped component that composes derived facts in a forward
pass. What is *not yet*: any of it at production scale or in a trained large model.

---

## Roadmap

1. **Train the differentiable substrate-read at scale** — the read is proven to run and
   differentiate; the flagship is training it as a memory layer inside a real model.
2. **Learn the substrate contents** via ∂loss/∂memory — the demonstration showed memory contents
   are a learnable parameter; learning *what to store* is the natural next step.
3. **The composition / capacity frontier** — same-relation composition, longer chains, and full-KB
   capacity (the capacity envelope is favorable; the frontier is engineering it up).
4. **Production-traffic validation** for the gate — from held-out public corpora to live agent
   deployments.

---

## How it works, in principle (not the implementation)

Enough to understand *what* and roughly *how*, without the production code:

- **Storage.** Facts are encoded as high-dimensional **codewords** and superposed into a single
  fixed-width vector (a vector-symbolic / holographic representation). Recall cost does not grow
  with the number of stored facts.
- **Retrieval = attention.** Reading a fact is a correlation-and-cleanup that is **mathematically an
  attention operation** (verified equal to a kernel-attention retrieval composed with a
  softmax-attention cleanup, to machine precision) — which is why it slots into a forward pass.
- **Composition = recompute-on-read.** Derived relationships are **not stored**; they are recomputed
  from their premises at read time. This is why revoking a premise automatically un-derives its
  conclusions, and why composition is pivot-blind rather than a stored lookup.
- **Governance = exact subtraction.** Revoking a source removes its exact contribution from the
  superposition; a conclusion survives **iff** it retains an untainted derivation path.

The specific representation, the composition mechanism, the governance implementation, and the
capacity-tuned configuration are the private substrate and are **not** published here.

---

## Links & contact

- **[assay](https://github.com/arsenis-cmd/assay)** — the open-source drop-in write gate for Mem0 (the usable product).
- Research & collaboration: **[@arsenis-cmd](https://github.com/arsenis-cmd)** (open an issue, or reach out).

*Arsenios Papachristos. Results are from a preregistered, seeded, reproducible research record.*

*Writeup licensed [CC BY 4.0](./LICENSE) — cite freely. The production substrate is not part of this repository.*
