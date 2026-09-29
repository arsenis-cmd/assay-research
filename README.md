# Assay — the research record

*Continual learning for frozen models. New skills and facts are installed into a pretrained model as small
modules that switch on only for their own domain and can be removed exactly, so the base model never changes
and nothing it already knew is overwritten. The program started from governed agent memory (Parts I–III
below) and now spans skills, facts, a latent workspace, and world models. This page leads with measured
results and states the bound on every one. Production implementations are private; what follows is **what
was measured, at what scale, and how**.*

Website: **[assay-ai.dev](https://assay-ai.dev)** · open-source write gate: **[assay-gate](https://github.com/arsenis-cmd/assay-gate)**
(`pip install assay-gate`) · governed memory for local models: **[assay-memory](https://github.com/arsenis-cmd/assay-memory)**

> **How to read this.** Every result below is preregistered (pass/fail committed before the run),
> seeded, and reproducible; failures are kept in the record (see *Methodology*). Claims are stated
> with their bound in the same breath: *lab/toy scale* throughout, no production-traffic benchmark,
> and the frontier results (memory-as-computation, the factorization escape, discovery) are
> conditional proofs-of-possibility on constructed cases — **not** solved systems. Read it as a
> research record, not a pitch.

---

## September 2026 — skills, facts, and the workspace

*Same discipline: bars set before each run, paired measurement on held-out data, failures kept. Frozen
Qwen3-4B unless stated.*

**The frame.** A capability is a function, a fact is a point, and reasoning over time is a process.
Functions install. Points need an interface before they compose. Processes need a workspace.

| Result | Measured | Bound |
|---|---|---|
| One installed reasoning operation (~10k parameters), held-out domains | 0.73 → 0.94; 10-shot prompting 0.78; the rule described in the prompt 0.70 | A skill, not new competence: it transfers across content, never to neighbouring operations |
| Five operations live at once, built from the model's own verified answers | 0.82 – 0.96; unrelated skills exactly unchanged; base weights bit-identical | Synthetic operation families; step-by-step state tracking was refused three times |
| Accumulation under a functional-invariance constraint | 23/23 consolidated facts alive after 5 generations (vs 3/11 without) | The cost to new learning grows with every generation |
| Installed facts inside reasoning: read in place vs an isolated single-hop lookup | recall on the exact edited question 0.71 → 0.93; multi-hop with edited facts (MQuAKE) 0.30 → 0.44 | Composition gained +0.07 against a +0.20 bar |
| A supervised usage adapter on edited multi-hop questions | +0.10, 95% CI [0.04, 0.16]; +0.11 on unrelated multi-hop questions | Outcome RL (GRPO) collapsed twice; one round of expert iteration added +0.01 |
| LLM plus a world model with installed rules, vs the LLM given the rules in its prompt | 0.98 vs 0.20; scrambling the installed rule removes the whole gain | One environment, templated language |
| Rules in a learned robot world model, under a stream of contradicting rules | installed rules co-reside (0.82 / 0.59); sequential fine-tuning drops the first rule to 0.06 | For a single rule, fine-tuning the prediction head is cheaper and better |
| Code: choose among samples by predicted execution outcome vs by likelihood | 0.35 vs 0.15 on problems the model fails; replicated (0.325 vs 0.175) | 40 tasks, plus 20 in the replication |

**What moved the fact result.** Most of the gap between recalling an installed fact and using it was the
*read*, not the storage: the same delta answers an isolated, format-matched query far better than it answers
in place mid-chain. The engram is best queried like a tool.

**Open: the workspace.** Tracking a permutation (S5) is not solvable in one forward pass even after full
fine-tuning — Qwen3-0.6B, Coconut's recipe, 60 epochs: 0.185 against chance 0.20 — while written
step-by-step reasoning solved it (1.00) in our earlier run. Whether a latent workspace can replace the written
steps is being tested with a faithful Coconut replication.

**Negative results, kept.** Outcome RL for fact use collapsed at ~200 steps in two runs (a context-independent
phrasing drift: asking which *city* where the question needed a *country*). Our first latent-reasoning model
scored the same with its thoughts replaced by averages or by another example's thoughts. No additive module has
carried step-by-step simulation. A full fine-tune lost 62% of its question-answering knowledge at unchanged
perplexity, which is why retention here is measured with question batteries.

---

## Part 0 — August 2026: the loop is closed — measured self-improvement, governed

*New results, same discipline: pre-registered bars, held-out measurement, failures kept in the record.
Everything below ran on a frozen 4B open-weights model on one laptop.*

### 0.1 Self-improvement on real code, gated and held-out

A standard code benchmark was split: **100 held-out problems that are never sampled and never trained
on**, the rest available to the loop. Each generation, the current model attempts a slice of training
problems; solutions that pass each problem's own unit tests become training data (**~85% of the data is
the model's own verified work** per generation, the remainder disclosed reference solutions). A candidate
successor is promoted **only** if it beats its predecessor on the held-out 100 by a pre-set margin *and*
holds a full retention suite.

| | held-out pass@1 | retention suite |
|---|---|---|
| generation 0 (base) | 0.63 | 1.00 |
| generation 1 (promoted) | **0.65** | 1.00 |
| generation 2 (promoted) | **0.67** | 1.00 |

- The model gets **measurably better at code it has never seen**, mostly from data it generated and
  verified itself — with **zero measured forgetting** at every gate.
- The gate earns its keep on camera: a later candidate that scored **0.63** (worse than its predecessor)
  was **refused** — nothing is promoted on vibes.
- **Campaign closed, honestly:** generation 3 was rejected twice (0.63, then 0.65 with 1.5× the data and
  steps) and the **pre-registered stop fired** — saturation ≈0.67 under this recipe, reported as such. The
  close-out transfer probe also found what the retention suite could not see: pass@1 on a *second, different*
  code benchmark moved **0.84 → 0.70** on the deployed state. Target-distribution gains carried a
  cross-distribution cost, the promotion gate was blind to it, and the fix (a transfer probe inside every
  gate) is now part of the protocol. Wins and bills, same ledger.
- Every promotion is a versioned, revocable artifact. The base model is never modified in place.

### 0.2 The same loop on an arithmetic-search task — certified end-to-end, with an honest stop

**0.49 → 0.72** across three promoted generations on fresh held-out instances. The fourth candidate was
rejected twice and the **pre-registered stop fired**: saturation ≈0.72 under this recipe, reported as
saturation. A transfer probe on an unrelated code benchmark moved 0.62 → 0.66 (no degradation).
Self-improvement loops that only ever report their wins are advertising; this one **stops itself and
says why**.

### 0.3 Real-world knowledge into the model itself — with falsifiers and a located gap

48 curated real-world facts from the model's post-training-cutoff month. **32 consolidated**: the model
answers them with **empty context — no retrieval, no notes** — after a floor filter proved the base
model cannot answer them cold.

- **Falsifiers pass:** answers survive with the context stripped (weights, not lookup); **revoking one
  fact flips it back to unanswerable in both phrasings** while every untouched fact stays intact.
- **Honest gap, disclosed:** trained-form recall is 0.97–1.0, but held-out *paraphrase* recall declines
  0.83 → 0.53 as the store grows — the difference between remembering a sentence and knowing a fact,
  located and measured. The next lever is identified and pre-registered.

### 0.4 Repository memory: governed vs. retrieval, and per-source revocation

29 code-symbol facts from a real repository. Held-out QA over them:

| | accuracy | tokens per query |
|---|---|---|
| base model, no memory | 0.00 | — |
| retrieval-context baseline | ~0.10 | 188 |
| **governed memory** | **1.00** | **~30× fewer** |

Then the ending that matters: **revoke one source file → exactly its 8 facts die, the other 21 stay at
1.0**, and the base model is bit-identical to before the campaign ever ran.

### 0.5 Self-acquisition under governance

Inside a closed loop with **no human task specification**, the system detected a recurring latent skill
from its own experience, acquired it (**0.875 → 1.0 against the true held-out function**), and — the
part that matters — **refused an unverifiable candidate all three times it was offered**, admitting only
what it could verify. In a companion campaign, the runtime monitor **auto-revoked** an acquired artifact
whose host-side cost breached its pre-set bar (37.6× > 1.1×), restoring the base exactly. Acquisition is
table stakes; *refusal and exact rollback* are the product.

**Bound for all of Part 0:** one model family, lab benchmarks, single-machine scale. The mechanism
underneath is private; what is public is the protocol — pre-registered bars, held-out-only headline
numbers, retention measured at every gate, revocation demonstrated, and the saturation stop kept in the
record.

---

## The campaign ledger

Every result on this page comes out of a preregistered campaign: the pass/fail bar is committed to a file
*before* the run, the run is seeded, each number traces to a saved artifact with a fixed hash, and the
campaign is certified whether it succeeded or not. The ledger as of 2026-08-28:

| | count |
|---|---|
| preregistered campaigns | **103** |
| certificates written (some campaigns certify more than one arm) | **123** |
| certificates whose headline is a **negative or a closed door** | **43** |
| certificates that are **mixed** — a positive with a measured cost attached | **61** |
| certificates whose headline is a **clean positive** | **19** |
| campaigns containing a **retraction, burial, re-scope, or invalidation** of one of my own claims | **29** |

Counting method, so it can be checked: campaigns are directories containing a `PREREG.md`; certificates are
files matching `CERTIFIED*.md`; the last row counts certificates containing retraction, amendment, re-scope,
or invalidation language. Roughly a third of the record consists of me writing down that something I believed
turned out to be wrong.

### Four instruments I caught lying

Measurement error is the default failure mode of this kind of work, so the controls are the product:

- **Perplexity** — blind in *both* directions. One artifact lost 62% of its retention while perplexity sat
  *below* baseline; another looked healthy on perplexity and was a corpse. Sign-inverted, not merely noisy.
- **Training loss** — cross-entropy converged to 0.0000 on artifacts that then failed completely on fresh
  inputs from the same distribution. Perfect fit is not an install.
- **A retention battery** — scored a flat 1.00 while the model quietly lost 14 points on a second,
  different benchmark. It only catches what it measures, which is why a transfer probe now sits inside the gate.
- **A decode budget** — a token cap truncated 23% of reasoning traces before they reached an answer and
  scored them wrong, producing a confident, entirely inverted finding that survived two reports before its
  own diagnostic overturned it.

The last one is the honest shape of this work: the instrument that caught the error was one I had
preregistered against myself.

---

## Part I — Governed memory that accumulates without forgetting

### 1. Sound-complete revocation — provably surgical forgetting

Revoke a poisoned source and **everything that rested solely on it becomes underivable, while
independently-supported knowledge survives** — with **zero leaks**.

- Audited every derivation after a revocation with a per-edge provenance oracle:
  **0 orphans / 124 survivors / 154 audited.** A conclusion is derivable **iff** it retains a
  fully-untainted derivation path.
- **Sound** (0 leaks — nothing revoked stays derivable) **and complete-over-resident**
  (0 revocation-caused deaths — nothing independently supported is wrongly dropped). Revocation is
  *minimal-mutilation belief revision*, measured — not a policy bolted on.

Why it matters: in a vector database, "un-remember everything from this compromised feed" is a cascade
of bookkeeping you hope you got right. Here it is an algebraic identity. **Bound:** toy knowledge
graph (154 audited derivations), synthetic sources.

### 2. Forgetting-free accumulation — vs. catastrophic forgetting, head-to-head

Same facts, same order, same seed — only the storage mechanism differs. Learn fact-set **A**, then add
fact-set **B**, then re-check recall of **A**.

| | recall(A) before B | **recall(A) after B** | recall(B) |
|---|---|---|---|
| **substrate** | 1.000 | **1.000** (non-destructive) | 0.969 |
| **weight-update baseline** (small model) | 1.000 | **0.000** (catastrophic forgetting) | 1.000 |

The **gap is 1.000.** Two controls make it fair:
- **Joint control (the fairness linchpin):** trained on A ∪ B *together*, the baseline reaches
  recall(A)/recall(B) = **0.984 / 1.000** — it **can** hold both, so the collapse is real
  catastrophic forgetting from the *sequential* regime, not model incapacity or a rigged task.
- **Replay comparison:** replay recovers A only in proportion to how much old data you re-store —
  buffer 12% → 0.125, 50% → 0.500, **100% → 1.000.** Replay buys retention by *storing all of A*; the
  substrate is non-destructive **for free**.

**Bound:** small scale (D=2048, 64 facts), an MLX MLP baseline — this demonstrates the *mechanism* of
non-destructive accumulation within capacity, **not** "solved continual learning."

### 3. Capacity scales favorably — a soft, growing envelope, not a wall

"Sure, until it fills up." Measured: usable capacity **grows with dimension**, and past it the
substrate degrades **gracefully** (no cliff).

| dimension D | 1024 | 2048 | 4096 | 8192 | scaling |
|---|---|---|---|---|---|
| recall≥0.95 ceiling (facts/register) | 84 | 152 | 284 | 549 | grows, log-log slope ≈ 0.90 |
| half-recall capacity N* | 187 | 357 | 633 | 1170 | near-linear (∼ D/log D) |

Both the recall ceiling **and** a stricter signal-quality (margin) ceiling grow with D — so the
favorable scaling isn't masking hidden fragility (checked explicitly). Degradation past the ceiling is
smooth over a wide band (∼1.6–2.0× N*), categorically unlike the baseline's one-step collapse.
**Bound:** per-register (≈ 0.07·D facts at 95% recall); production scale needs sharding across
registers *and* dimension (see §7–8).

---

## Part II — Memory in the forward pass

### 4. The bridge runs in a forward pass — a differentiable, load-bearing memory

Inserted into a small (untrained) transformer's forward pass, the substrate read is a
**differentiable, content-addressing component whose output provably depends on what memory holds**:

- **Load-bearing (ablation-confirmed):** changing a stored fact changes the output; **ablating the
  read drives that dependence to exactly zero** (dependence ratio ≈ 10³⁰). The memory does the work,
  not a memorizing network (the transformer is untrained).
- **Differentiable end-to-end, including *into* the memory:** gradients flow from a loss on the output
  back through the read to the query and **into the stored register** (∂loss/∂memory ≠ 0,
  finite-difference-verified). *The memory contents are a learnable parameter.*
- **Composition runs in the forward pass:** the model retrieves a **derived relationship A→C that was
  never stored** (from stored A→B and B→C, recomputed at read time) at fidelity 0.931, **pivot-blind**
  (depends on the derived answer, not a lookup of the intermediate).

Separately, the readout was proven — analytically and to machine precision (residuals ≤ 2.6e-16) — to
be **an attention operation** (kernel-attention retrieval ∘ softmax-attention cleanup). Memory-as-
attention is an identity here, not a metaphor. **Bound:** toy scale (D=256), **untrained** — this
proves the read *runs and differentiates*, **not** any task-performance claim.

### 4b. Validated on a real frozen Qwen3-4B — knowledge as governed model state

*§4 proves the read runs and differentiates at toy scale; here the same governed memory runs inside a
**real, frozen** Qwen3-4B — and it holds. Two results, both with **zero gradient steps at write time**
(5-seed mean [min,max] throughout).*

**Forgetting-free accumulation, at 4B.** With weights frozen, five disjoint fact-sets accumulate with
**no forgetting** — first-task accuracy stays **flat 0.90–0.94** as later sets are added, where a
sequential fine-tuning baseline **collapses to 0.18**. The non-destructive property of §2 survives the
jump from a toy MLP to a real transformer.

**Knowledge as state, read inside the forward pass.** A single algebraic write durably changes what the
frozen model answers from a prompt containing **only the question, never the answer**:
- store → answer **0.99 [0.97,1.00]**; with nothing stored, **0.00** — no leakage.
- **the answer is state, not prompt** — re-map the register and ask the same questions: the answer
  follows the **new** contents **1.00 [1.00,1.00]** and the **old** ones **0.00 [0.00,0.00]**.
- **no forgetting** (retention **1.00**); **sound-complete revocation inside the forward pass** (§1,
  now end-to-end through the model: revoked **0.03 [0.00,0.13]** / survivors **0.99 [0.93,1.00]**,
  still **0.00 / 0.97** at 80 facts); **O(1) reads**; and **parity with in-context RAG** (**0.99** vs
  0.93) — the claim is placement and properties, never accuracy superiority.
- **relation-general** (six relations, five at 1.00 + one at 0.92) with a relation-independent key;
  **capacity that bends, not cliffs** — graceful to 120 facts at **0.96**.

**Bound:** 4B, single register, fictional-entity QA, load ≤120 measured; **semi-parametric** — the
knowledge is governed *state*, not integrated into the weights (weight integration is unsolved by
everyone). The frozen model's output rendering is a fixed per-word decoder, analogous to its own
unembedding — characterized, not hidden. This is continual **knowledge** accumulation as governed
state — **not** capability learning, which remains honestly open.

---

## Part III — Memory as computation (the frontier, and its honest limit)

This is the frontier of the program. Everything here is a **conditional proof-of-possibility on a
constructed case**, stated with its bound — not a working system.

### 5. Memory-as-computation — store *transformations*, not just values

The same representation that stores a fact-as-value can be read as a **rank-1 linear transformation** —
a small weight that *transforms* an input, rather than a value looked up. Measured at the minimal
(rank-1) scale:

- **Apply / revoke / compose all hold at rank 1:** applying a stored transformation to its key
  recovers the right output (1.000); revoking its source collapses its application (1.000 → 0.000)
  while independent transformations survive; and **two stored transformations compose into their
  functional composition — a map that was never stored** (1.000), pivot-blind. A value store cannot
  produce an unstored composed map; this is genuinely compositional, not a relabeled lookup.
- **The rank envelope** (how rich a transformation the substrate holds): *applying* a rank-r
  transformation holds to **r ≈ 64** (the single-register capacity), but *composing* two rank-r
  transformations breaks at **r\* ≈ 8** (favorable/aligned) — **r\* ≈ 4** accounting for misalignment.

**Bound (important):** rank-1 *linear* transformations, toy scale, standalone substrate — **no real
neural-network adapters, no model, no task.** This is a **proof-of-possibility that the substrate's
primitive, read as a linear operator, gives composable + revocable transformations — bounded to
r\* ≈ 8.** It is *not* "memory-as-computation works."

### 6. The composition wall — O(r²), and why it is fundamental

Why does composition break at r\* ≈ 8? Composing two dense rank-r superpositions produces **r
matched-pivot signal terms + O(r²) mismatched-pivot cross-terms** ("siblings") that flood the readout.
Signal grows O(r), interference O(r²) → the ceiling sits at r\* ∼ √D. This is a diagnosis, and we
tested whether it can be engineered away:

- **Bind-tweaks cannot lift it (proven).** Alternative binds — phase-structured keys, role-typed
  per-component binds — were compared head-to-head against the baseline. **Verdict: WALL-CONFIRMED** —
  no guard-passing variant raises r\*; past r ≈ 16 every variant collapses identically. The O(r²) wall
  is **fundamental to dense symmetric superposition**, not an artifact of one bind.
- **Sharding scales storage but not composition.** Sharded storage grows linearly (independent
  registers, content-routed retrieval holds to 6400 facts / 128 shards) — but *composition across
  shards* is an O(S²) shard-pair problem: **the same quadratic, one limit inside a register (rank
  ceiling) and one across registers (cross-shard composition).**
- **Better routers cannot fix fuzzy retrieval, either.** For approximate ("fuzzy") queries, no
  re-weighting of the cleanup scores beats the baseline router — routing is **probe-signal-limited**;
  the fix is better key *embeddings* (a different signal), not a smarter router.

**Bound:** proven fundamental for *dense superposition* at toy scale. This is the wall the next result
escapes — by not using dense superposition.

### 7. The factorization escape — store generators, generate on read

If the r facts are generated by **k ≪ r underlying factors**, store the **k generators** and
**generate facts on read** — the r facts never coexist as a dense superposition, so the O(r²)
interference never forms.

- **Given a known factorization, it escapes by ∼880×.** Generating on-demand from k stored generators
  composes correctly up to **r_eff ≈ 7000 facts (from k ≈ 84 generators)** versus the direct wall at
  **r\* ≈ 8** — the ceiling moves from O(r²) in fact-space to **O(k) factor-recall** in factor-space
  (it breaks in *k*, not *r*).
- **The materialize control is the load-bearing proof.** Regenerate the same facts from the generators
  and **re-superpose them into a dense register**, then compose — and the wall comes **straight back
  (composes ≈ 0).** So the escape is the *absence of coexistence*, not the factoring itself: it works
  **only** because on-demand generation never materializes the r facts together.

**Bound (the headline condition):** this holds **GIVEN a known factorization** — the recipes (which
generators make each fact) are supplied. It requires on-demand generation (materializing kills it) and
is not pivot-blind. Rank-1 linear, toy. It is a **conditional proof-of-possibility: *if* knowledge can
be factored, the mechanism escapes** — **not** "escaped the wall." *Discovering* the factorization of
arbitrary knowledge is the named open flagship (§8).

### 8. Discovery — possible on the clean case

The escape needs a factorization. Can one be discovered from the facts alone? On the **clean planted
case** (facts constructed from k hidden factors, so ground truth exists to check against):

- **Factors are recoverable given k.** Standard rank-1 decomposition recovers the planted factors
  exactly — gauge-invariant match to ground truth **1.000** (vs **0.027** for random factors) — and
  the recovered factors drive the escape end-to-end (detect → recover → compose), not just fit.
- **k itself is detectable — via the right spectrum.** The raw fact matrix has rank k² (its gap is at
  k², a wrong-value trap); the **subject-representative covariance** has a sharp gap at the **true k**.
  Detect-then-recover works using the *detected* k, not the true one. And it detects *effective* rank,
  not fact-count: making a factor redundant drops the estimate to **k − 1** where √(fact-count) stays
  k — so it tracks real structure, not the grid.

**Bound:** the **clean, exactly-factored** case only. Discovery on **messy / approximate / noisy /
unknown-fact-count** knowledge — where the spectral gap blurs and clean recovery degrades — is
**untested and is the flagship's actual difficulty.** This establishes discovery is *possible on the
clean case* (the program's first rungs hold), **not** that discovery is solved. The clean-case
k-detection is also partly *structural* (it presupposes the grid grouping); the redundant-factor result
is what makes it a genuine detection rather than fact-counting.

### 9. The moat survives factorization — sound-complete revocation on the factored representation

Does the product's core guarantee (§1) survive the factored representation? Measured:

- **Complete + selective + zero-leak.** Revoke a generator → **every** fact that used it becomes
  underivable (100%, the revoked relationship is never recovered), unrelated facts stay intact
  (fidelity ≥ 0.99), exact subtraction (residual ∼1e-14, machine zero — matching the direct
  substrate).
- **The over-determined case (sound *and* complete).** A conclusion reachable via **two independent
  factor-paths survives** revoking one (1.000 — validly-supported knowledge is not over-revoked); a
  **sole-support conclusion dies** (1.000). Sole-support dies (sound), independent-support survives
  (complete) — the same belief-revision property as the direct substrate, now on the factored form,
  and *structurally simpler* (a generator's absence dispositively refuses generation — no support-DAG).

**Bound:** given known factorization, toy scale. **The escape and the moat are compatible** — the
governance guarantee is preserved on the representation that escapes the wall.

---

## And the productized gate works on real data

The Assay write-gate, evaluated on a public agent-memory corpus (LOCOMO) with a **real sentence
encoder** (all-MiniLM-L6-v2, for injection/redundancy) and an **NLI entailment model** (bart-large-mnli,
for contradiction), policy **tuned on train, frozen, evaluated on a held-out split** — **mean over 5
seeds, every seed passing preregistration**:

| metric (held-out) | governed | store-everything | uplift |
|---|---|---|---|
| poison rejection | **100%** | 0% | — |
| contradiction catch | **100%** | 0% | — |
| memory precision | **100%** | 34.7% | **+65pt** |
| multi-hop QA integrity | **100%** | 75.1% | **+25pt** (range +19–28) |

Reproducible end-to-end — real models, one command: **[`benchmark/`](./benchmark/)** (`bash reproduce.sh`;
per-seed logs in [`benchmark/results/`](./benchmark/results/)).

**Bounds (read these):** the injected poison is **overt** (templated injection markers) and the
contradictions **explicit** (negation-cued) — this is the *overt class at ceiling*, **not** subtle
semantic poisoning; **held-out** public-corpus numbers, **not** live production traffic; contradiction
here is scored by **NLI over the most-similar admitted facts** — the shipping SDK
([assay](https://github.com/arsenis-cmd/assay)) uses the supplied-`(subject, relation, object)` signal,
with NLI-from-text on the v1.1 roadmap; and this validates the **gate** (the shipping product), separate
from the substrate research above (the roadmap).

---

## The thesis

**Govern what an AI agent *writes* to its memory, not just what it reads** — and the deeper claim the
substrate embodies: **integrity as algebra, not policy.** Revocation is exact subtraction;
"a conclusion survives iff it retains untainted support" is a theorem about the representation, not a
rule enforced over an opaque store. The same representation **composes** (derives unstored
relationships), can become **part of the model** (a differentiable read), and — at the frontier — can
be read as **computation**. Retrieval was the primitive of the RAG era; **governed, composable memory**
is the primitive of the agent era. (Stated as a thesis the *results above bound*, not as a finished
claim.)

---

## Methodology (why to trust the numbers)

Not a highlight reel. The results are trustworthy because of *how* they were produced:

- **Preregistration.** Every experiment had pass/fail criteria and kill conditions committed **before**
  the run. First-run numbers headline; no post-hoc threshold shifts.
- **Kept failures and self-falsification.** Several experiments **falsified their own preregistered
  hypotheses** and the negatives are in the record — e.g., the composition wall was *predicted* to be
  liftable by a bind-tweak; it was measured **not** to be (WALL-CONFIRMED), and that negative is the
  result.
- **Clean passes treated as suspicious — and several would-be-false results were caught before the
  verdict.** A sampling:
  - The memory-as-computation escape appeared to "work" even for **random** factors (the on-demand
    composition is self-consistent) — so the decisive test was made recovery-vs-ground-truth, **not**
    the escape. Reported plainly.
  - Factored-revocation's first run *looked* broken at large scale — traced to a **metric + threshold
    artifact** (a hallucinated wrong fact counted as "derivable"), while the true revoked relationship
    was **never** recovered. Fixed to a threshold-free fidelity metric before the verdict.
  - The forward-pass and capacity results caught measurement bugs (a dependence-read-zero from
    id-keying; a float32 finite-difference; a norm-diluted fidelity metric) via ablations and
    finite-difference checks — fixed pre-verdict, no mechanism touched.

A real research narrative has the texture of falsification. That texture is the evidence.

---

## Honest bounds (what's proven vs. frontier — read this)

Stated prominently, because the scope is the point.

**Proven (measured, at the stated scale):**
- Governance is **sound and complete** (zero leaks) — on the direct substrate *and* on the factored
  representation (incl. the over-determined case).
- Accumulation is **non-destructive within a scaling, gracefully-degrading capacity envelope.**
- The read is a **differentiable, load-bearing, attention-shaped** component that composes derived
  facts in a forward pass.
- The composition **O(r²) wall is fundamental** to dense superposition (bind-tweaks and routers cannot
  fix it — proven), and the **factorization escape** circumvents it **given a known factorization**
  (∼880×, materialize-control-verified).
- On the **clean planted case**, factors are **recoverable given k**, and **k is detectable** and
  tracks effective rank.

**Frontier / not yet (explicit):**
- **All lab/toy scale.** Dimensions up to 8192; the forward-pass and memory-as-computation demos use a
  **small, untrained** transformer / standalone substrate. **No production-traffic benchmark.**
- **Memory-as-computation is a proof-of-possibility, bounded to r\* ≈ 8** — rank-1 *linear*
  transformations, **no real neural adapters, no forward-pass at scale, no task-performance claim.**
- **The factorization escape is "given known factorization."** *Discovery* on **messy / real /
  approximate / unknown-k** knowledge is the **named open flagship** — untested here.
- **The differentiable read is demonstrated-to-run, not trained-at-scale.**
- **The gate** is validated on held-out public corpora, **not** live production traffic.
- **Traction is early:** a shipping SDK front + a research record, not a deployed platform.

---

## Roadmap (the funded flagship)

The factorization program has four rungs standing on the clean case — **escape** (§7), **recovery
given k** (§8), **k-detection** (§8), **moat preserved on the factored form** (§9). The flagship is to
carry them off the clean case and into a model:

1. **Factor discovery for real / messy / approximate / unknown-k knowledge** — the escape's one hard
   prerequisite; where the spectral gap blurs and recovery must survive noise.
2. **Train the differentiable substrate-read into a real forward pass at scale**, and **learn the
   memory contents** via ∂loss/∂memory (the read is proven differentiable; training it is the flagship).
3. **Production-traffic validation** for the gate — from held-out public corpora to live agent
   deployments.

---

## How it works, in principle (not the implementation)

Enough to understand *what* and roughly *how*, without the production code:

- **Storage.** Facts are encoded as high-dimensional **codewords** and superposed into a single
  fixed-width vector (a vector-symbolic / holographic representation). Recall cost does not grow with
  the number of stored facts.
- **Retrieval = attention.** Reading a fact is a correlation-and-cleanup that is **mathematically an
  attention operation** (kernel-attention retrieval composed with a softmax-attention cleanup, to
  machine precision) — which is why it slots into a forward pass.
- **Composition = recompute-on-read.** Derived relationships are **not stored**; they are recomputed
  from their premises at read time — which is why revoking a premise automatically un-derives its
  conclusions, and why composition is pivot-blind. Its cost in a dense superposition is the O(r²) wall
  (§6).
- **Governance = exact subtraction.** Revoking a source removes its exact contribution; a conclusion
  survives **iff** it retains an untainted derivation path.
- **Factorization = store generators, generate on read.** When knowledge is factored, storing k
  generators and generating facts on-demand avoids materializing the r facts together — which is what
  escapes the wall (§7) while preserving governance structurally (§9).

The specific representation, the bind/composition algebra, the governance and factorization
implementations, and the capacity-tuned configuration are the **private substrate** and are **not**
published here.

---

## Links & contact

- **[assay-ai.dev](https://assay-ai.dev)** — the program, the results, and contact.
- **[assay-gate](https://github.com/arsenis-cmd/assay-gate)** — the open-source write-path gate for agent memory (`pip install assay-gate`).
- **[assay-memory](https://github.com/arsenis-cmd/assay-memory)** — governed memory for local models: facts fold into the weights and revoke exactly.
- **[assay](https://github.com/arsenis-cmd/assay)** (archived) — the earlier drop-in write gate for Mem0.
- Research & collaboration: **[@arsenis-cmd](https://github.com/arsenis-cmd)** (open an issue, or reach out).

*Arsenios Papachristos. Results are from a preregistered, seeded, reproducible research record.*

*Writeup licensed [CC BY 4.0](./LICENSE) — cite freely. The production substrate is not part of this repository.*
