# Master's proposal (unified): What must a cell model encode to understand biology, and does it transfer?

> Experiments behind this proposal, by role and domain: [proposal-unified.md](../../04-experiments/proposal-unified.md).

## 1. Research question

**Which biological encodings (causal structure learned from perturbation data, foundation-model pretraining, or a combination) make a cell model's predictions transfer to new contexts, and how do we measure that the model understands biology rather than exploiting a shortcut?**

Sub-questions:

- **Q1 Benchmark.** Which architecture family transfers best, and where does each fail?
- **Q2 Scope of data.** For biological understanding, is it better to train on one cancer type or to pool several?
- **Q3 Encoding.** Does adding causal structure to a foundation model improve transfer, or is the gain explained by the baseline?
- **Q4 Leverage.** What does the answer tell us about the core of a future virtual cell?

## 2. Why this question, and where it sits in the virtual-cell goal

A virtual cell has to predict what happens when something is changed, in cells it has not seen. Prediction accuracy inside the training distribution does not show that. The repo's notes record cases where strong aggregate scores hid low recall of differentially expressed genes, and where simple linear predictors were hard to beat. So the first step toward a virtual cell is knowing **what to measure and which encoding is worth building on**, before scaling any model.

This thesis is the **beginning-to-middle** of a longer path:

| Stage | Question | Where |
|---|---|---|
| Beginning | How do we measure that a model works and which family is better? | This thesis, phase 1 |
| Middle | Which biological encoding adds transfer? | This thesis, phase 2 |
| End of the thesis | Design rules and an open evaluation harness for a virtual-cell core | This thesis, synthesis |
| After | Extend the unit: chromatin, protein, tissue/spatial, molecules | PhD |

## 3. What is modeled: choosing the unit

A virtual cell can be decomposed by biological layer (gene regulation, chromatin, protein, perturbation response, tissue, molecules). The thesis does not model all of them. It uses a **ladder of units**:

| Unit | Role in the thesis | Why |
|---|---|---|
| **Transcriptional response to a perturbation** (genetic or chemical) | **Primary unit** | The only layer with interventional data at scale, so the only one where "effect of a cause" can be tested |
| Regulatory structure (gene→gene effects, GRN) | Derived from the primary unit | Lets us test whether the model encodes causes, not just correlations |
| Chromatin (RNA + ATAC, Perturb-Multiome) | Controlled extension | The pilot E4.1 (RNA+ATAC slightly worse than RNA only) says do not assume it helps; test it as one more encoding |
| Protein, tissue/spatial, small molecules | Out of scope; named as the next steps | Data and encodings are less mature; kept for the PhD |

## 4. Controlled worlds versus real data

All learned models in the real-data phases are **trained on real data**. The distinction is what is known about the truth:

| Level | Data | Known | Use |
|---|---|---|---|
| L0 | Fully synthetic (known causal model) | Graph and effects | Debugging; amortized causal models are pretrained here by design |
| L1 | Semi-synthetic: real control cells with planted effects and graph **(idea, to verify: simulators such as SERGIO or BoolODE/BEELINE; Boolean network models as generators)** | Graph and effects, with real noise and sparsity | Does the model recover a known cause with real measurement noise? |
| L2 | Real perturbation data (Perturb-seq, drug screens), interventions held out | Outcome, not the graph | Prediction of unseen interventions and contexts |
| L3 | L2 plus independent evidence (known TF targets, pathways, a small collaborator experiment) | Partial truth | Biological plausibility of what the model encoded |

Core cross-level hypothesis: the ranking of architectures at L1 predicts the ranking at L2. If not, simulations are not a reliable guide, which is itself a result.

## 5. The transfer ladder (how "it generalizes" is measured)

Every model is evaluated on the same ladder of held-out units. Each rung changes one thing:

| Rung | Held out | Reading |
|---|---|---|
| R1 | Donor / patient / replicate, same line and intervention | Baseline reproducibility; weakest transfer |
| R2 | Cell line within a cancer type | Does the model carry to a sibling context? |
| R3 | A whole cancer type | The cross-cancer test |
| R4 | Intervention (unseen gene or compound) in a known context | Does it understand the cause? |
| R5 | Intervention and context unseen together (exploratory) | Hardest case |
| R6 | Different assay or lab (only if data allow) | Batch and technology shift |

A model "works" only if its gain over strong baselines persists as the rung rises. Protocol rules (pseudobulk, donor/line as the unit, coverage audit before training, information-access rules, negative controls with shuffled context or labels, paired differences by held-out unit) are inherited unchanged from the causal proposal.

## 6. Data: one cancer type or several? (Q2 as an experiment)

Both options are defensible, so this is tested, not assumed.

- **Specialist.** Train on one cancer type (e.g., colorectal organoids or one tissue's lines). Hypothesis: it can encode type-specific mechanisms the pooled model averages away.
- **Pooled.** Train on several. Hypothesis: shared mechanisms (proliferation, stress, DNA damage) transfer, so held-out types improve.
- **Mixed.** Pooled pretraining plus type-specific fine-tuning.

The decisive comparison is R3: train on types A+B, test on C, against a specialist trained on C's neighbors. Candidate data (all already in the repo's proposals): Tahoe-100M (many cancer cell lines, compounds, matched controls; the E4.7 pilot exists), sci-Plex (A549, MCF7, K562), Replogle genetic screens (K562, RPE1), colorectal organoids (Obermayer), CD4+ T cells (primary test of donor transfer, non-cancer). The coverage audit decides how many lines per cancer type exist; if too few, Q2 becomes a case study, not a conclusion.

## 7. Architectures to compare (phase 1)

| Family | Examples | What it encodes |
|---|---|---|
| Baselines | No-effect, global mean, same-intervention mean, additive, ridge on PCA | Nothing; sets the bar |
| Foundation embedding | scGPT/Geneformer-style frozen backbone + predictor head | Observational knowledge from atlases |
| Causal | Linear SCM latent (SCCVAE-like), latent causal diffusion (LCD-CLIPR), amortized estimators (CInA, TabPFN-CFM) | Intervention structure |
| **Hybrid** | Foundation embedding + causal head | The thesis hypothesis |
| Mechanistic prior **(idea, to verify)** | Boolean/dynamic network or hybrid neural+ODE as a structural prior | Known regulatory logic |

A foundation-model checkpoint with uncertain pretraining overlap cannot show generalization to unseen data, so contamination is checked first and may exclude some checkpoints.

## 8. Experiments

Each phase has one real-data experiment on a domain not yet tested in the repo where possible, and uses the largest real data that fits.

### E0: Controlled worlds (L0/L1). Does the benchmark detect real causal recovery?

- **Why:** without a known answer, a good score cannot be told from a shortcut.
- **Design:** simulate GRNs with nonlinearity, latent confounders and partial knockdown; at L1 plant effects into real control cells. Add a spurious batch–context association that reverses at test time.
- **Hypothesis:** causal and hybrid models recover planted effects better than additive or mean baselines, but only when identification assumptions hold.
- **Metric:** error on the planted effect, edge recovery (AUROC/AUPRC), drop when the batch association reverses.
- **Refuted if:** causal models do not beat the additive baseline when assumptions hold, or all models fail equally under reversal.
- **Progress signal:** a harness that scores any model on L0/L1 in one command.

### E1: Transfer-ladder benchmark on cancer data (L2). Which family transfers?

- **Why:** this is the measurement tool the rest depends on.
- **Design:** Tahoe-100M subset with shared conditions and matched controls; rungs R2, R3, R4; models from §7 except the novel encoding.
- **Hypothesis:** the gain of every family shrinks with the rung; simple baselines stay competitive at R3/R4.
- **Metric:** MAE and Systema-style centered correlation / correct-response retrieval against same-intervention mean and ridge; paired differences by held-out line or type.
- **Refuted if:** a model keeps a significant gain at R3 and R4 over ridge (then the baseline-hard-to-beat claim does not hold here).
- **Progress signal:** the ladder table for baseline and foundation-embedding models.

### E2: Specialist versus pooled (Q2)

- **Why:** decides which data to collect for a virtual cell.
- **Design:** §6, at R3, with the best two families from E1.
- **Hypothesis:** pooling helps R3 for shared programs and hurts for type-specific ones.
- **Metric:** R3 error by signature (shared vs type-specific).
- **Refuted if:** specialist and pooled are indistinguishable, or coverage is too thin to compare.

### E3: Does a causal encoding add transfer? (Q3)

- **Why:** it is the main hypothesis: that causal structure plus a foundation model encodes biology.
- **Design:** hybrid versus foundation-only and causal-only on E1's ladder, plus L1 effect recovery and L3 plausibility (known TF targets, pathway probes of the embedding).
- **Hypothesis:** the hybrid matches or beats the parts at R3/R4 **and** recovers planted effects; the gain disappears when intervention labels are shuffled within comparable blocks.
- **Metric:** R3/R4 error, edge recovery, probe accuracy, shortcut controls.
- **Refuted if:** the gain survives label shuffling, or appears only at R1.
- **"Understanding" claim rule:** needs transfer at R3/R4 **and** one of effect recovery or known-biology probe **and** failure of the shortcut control.

### E4: Donor and patient transfer (measurement of context)

- **Why:** donor transfer is how the thesis measures robustness to individual variation.
- **Design:** CD4+ T cells (Zhu, hold out each donor) and colorectal organoids (hold out each patient where coverage permits), R1.
- **Hypothesis:** baseline cell state explains part of the donor-level deviation from the average response. The earlier RNA+ATAC pilot (E4.1) was null, so a null here is expected as a possible outcome.
- **Metric:** as in the causal proposal.

### E5: A new encoding for the gap found in E1–E3

- **Why:** the user's goal includes encodings the literature has not covered; the choice should follow where models fail, not precede it.
- **Candidates (ideas, to verify):** an invariance penalty that treats cancer types as environments; a pathway-structured latent; a Boolean-logic prior (parallel to the mechanistic family above); a hybrid neural+ODE head.
- **Design:** pick one after E3 shows where the hybrid fails; compare on the same ladder.
- **Refuted if:** it does not beat the E3 winner at R3/R4.

### E6 (optional): Small external validation

A collaborator tests a few top predictions (a few knockouts). Expensive; included only if a lab offers it.

## 9. What this gives the virtual-cell effort

- **Design rules:** which encoding, from which data, belongs in a virtual cell's causal core, and where it does not.
- **A reusable evaluation harness:** splits, ladder and shortcut controls for any future model.
- **A failure map:** which rungs, contexts and interventions models cannot yet handle, which tells what data to collect next.
- **A bridge:** where SUTVA/no-interference breaks (tissue, spatial) is the PhD question.

## 10. Timeline within the 48-month ceiling

Source for rules: `usp-masters/prep/application/requirements.md` (max 48 months to deposit with no extension; qualification registration within 15 months of enrollment and exam within 90 days; English proficiency within 21 months; 96 credits). Target defense around month 36 **(a decision to confirm; 48 is the ceiling, not the plan)**.

| Months | Work | Deliverable |
|---|---|---|
| 1–12 | Coursework, coverage audit, E0 harness, baselines, first E1 runs | Results for qualification |
| 12–18 | Qualification (register by month 15) | E0 complete, E1 pilot on one dataset |
| 16–26 | E1 full, E2, E4 | Ladder table, specialist vs pooled |
| 24–32 | E3, E5 | Test of the main hypothesis |
| 32–36 | Synthesis, harness release, writing; paper submitted | Defense ~36 |
| 37–48 | Buffer; no planned work | Hard ceiling |

English proficiency exam: schedule by month ~12.

## 11. Collaboration and partnerships

Collaboration is not data access; start with public data. Roles, from essential to optional:

| Role | When | Small, concrete request |
|---|---|---|
| Biological review of the simulator and ladder (cell cycle, partial knockdown, feedback) | Months 3–8 | A 30-minute review |
| Interpreting failures (model error or biology?) | Ongoing | A recurring meeting |
| Independent evidence for L3 (expected targets, pathway sanity check) | Months 16–30 | A list of expected effects |
| A few new knockouts or drug tests | Months 24–36, optional | Partner lab runs them |
| Clinical or donor-rich data | Later | Case use, with ethics and LGPD handled |

Candidate partners and evidence level (profiles read from titles and public pages only): Nakaya (FCF-USP, systems immunology, single-cell), Reis, Galante, Tojal da Silva, Verjovski-Almeida, Brentani (not yet profiled). Whether the program allows a formal co-advisor is unverified; ask the secretariat.

## 12. Fit with advisors

| Advisor | Where the thesis touches their work | Role |
|---|---|---|
| **Fujita** (IME-USP) | Causal inference, network comparison, statistical rigor, simulation with known truth; E0, E3, effect recovery and GRN comparison | Primary candidate |
| **Hashimoto** (IME-USP) | Boolean/dynamic GRN as L1 generator and mechanistic prior; hybrid neural+ODE with identifiability; oncology network; HPC | Strong second or co-advisor |
| **Chiavegatto** (FSP-USP) | Dataset shift, multicenter generalization, fairness across contexts; the transfer ladder and E4 | Collaborator on measurement |
| Soler | Variance components with few donors | Collaborator on donor-level statistics |
| Nakaya | Single-cell immune data, CD4+ T cells | Data and biology partner |

All fit statements rest on titles and abstracts. None of these advisors lists single-cell foundation models in the sources read, so the thesis brings that component. Accreditation and available slots must be confirmed before any commitment; only one advisor can be formal.

## 13. Risks

- **Causal identification may fail on real data.** Mitigation: E0/L1 first, and report where assumptions do not hold.
- **Foundation-model contamination or cost.** Mitigation: pretraining-overlap audit before any claim; frozen embeddings only.
- **Coverage too thin for Q2 or R3.** Mitigation: decide on the audit, not on results; fall back to a case study.
- **Scope.** Mitigation: E5 and E6 are cuttable; the thesis stands with E0–E4.
- **Null results.** They are reported as findings; the question is built so that a negative answer still tells which encoding not to build on.

## 14. Deliverables

A coverage inventory and reproducible splits; the ladder-based evaluation harness with baselines and negative controls; per-experiment reports; and a synthesis of what transfers, what does not, and what the data cannot tell.
