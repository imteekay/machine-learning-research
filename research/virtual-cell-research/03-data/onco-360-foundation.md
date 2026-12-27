# Onco-360 Foundation: Evaluation and Use Plan

Source: [rafa-trindade/onco-360-foundation](https://github.com/rafa-trindade/onco-360-foundation) (code, GPL-3.0) and the [Kaggle dataset](https://www.kaggle.com/datasets/rafatrindade/onco-360) (data, CC0 for the curation; original data stay with DATASUS, IBGE, INCA and CGU, so cite them).

> **How this was evaluated.** From the repo README and the data dictionaries I read (RHC, RCBP, Painel de Oncologia, SIASUS chemotherapy, SIM CID-10, SINAN). **No parquet was downloaded or profiled.** Row counts, missingness and column fill-rates below are therefore *unverified*, except the RCBP size (~2.37M cases, from its dictionary). Step 0 of the plan is to close that gap.

## TL;DR

- **It is not a multiomics dataset.** It has no genes, expression, variants, methylation, proteins or biomarker results (no ER/PR/HER2, no EGFR/KRAS, no MSI). It is Brazilian **cancer epidemiology and health-system data**: who gets which cancer, how late, where they are treated, with what, and who dies.
- **Where it fits in this research program.** It is a *clinical-outcome and population-context layer* sitting above the cell models. It matters for Phase 6 (clinical translation), the Brazil/precision-medicine extension (paired with [Genomas SUS](./datasets.md#genomas-sus)), and for deciding *which cancers and populations the virtual cell should be validated on*. It cannot train or test a cell model.
- **The one real bridge to molecular biology** is indirect: treatment records act as *weak labels* for molecular subtype (e.g. a HER2-directed or BCR-ABL-directed drug implies a biomarker-defined disease), and tumor site/morphology (ICD-O) maps to the tissues and cell types in CELLxGENE.
- **Strongest uses, in order:** (1) stage-at-diagnosis and time-to-treatment modelling, (2) burden-versus-data-coverage audit for the omics corpora, (3) regional access/inequity analysis, (4) population priors for synthetic patient cohorts, (5) occupational-exposure case series.
- **Biggest limits:** no patient-level linkage across systems (patient IDs dropped), no population denominators, and sparse stage/outcome fields. Most questions are *ecological* (municipality × year × site), not individual.

---

## 1. What the dataset is

Ten source families, all filtered to the oncology slice, harmonised to Parquet with decoded labels and shared keys (IBGE municipality code, CNES facility code, CID-10 topography, CNPJ).

| Family | Source | Unit of observation | Period | Level | Key fields (from dictionaries) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Painel de Oncologia** | DATASUS | One case record: diagnosis → stage → first treatment | 2013+ | Individual (de-identified) | `TOPOGRAFIA_CID10`, `ESTADIAMENTO` (0–IV), `TRATAMENTO`, `DIAS_ATE_TRATAMENTO`, `IDADE_DIAGNOSTICO`, `SEXO`, municipality, `COD_CNES_DIAGNOSTICO/TRATAMENTO` |
| **SIASUS APAC** (chemo, radio, high-cost drugs) | DATASUS | One authorised procedure (not a patient) | 2008+ | Individual-procedure | topography, stage, lymph-node status, histopathologic grade, `ESQUEMA_TERAPEUTICO_*`, planned/authorised months, radiotherapy intent (radical/adjuvant/palliative), `VALOR_TOTAL_APAC`, `COD_CNES` |
| **SIM mortality** | DATASUS | One death (cancer underlying cause) | 1979+ (CID-9 to 1995, CID-10 after) | Individual | `CAUSA_BASICA`, age, sex, race, education, occupation, municipality, place of death, `TEVE_EXAME/CIRURGIA/NECROPSIA` |
| **RHC** (hospital registry) | INCA | One case at a registry hospital | static snapshot | Individual | ICD-O site + morphology, TNM, first treatment, **disease state at end of first treatment**, reason for no treatment, tobacco, alcohol, family history, referral origin |
| **RCBP** (population registry) | INCA | One case in a registry catchment | static snapshot, ~2.37M cases | Individual | ICD-O site + morphology, extent, TNM, **vital status, last contact**, ICCC childhood and AYA classifications, rare-cancer flag |
| **SINAN occupational cancer** | DATASUS | One notification | 2000s+ | Individual | occupation (CBO), industry (CNAE), 16 carcinogen-exposure flags (asbestos, benzene, silica/arsenic, ionizing radiation…), exposure duration, smoking, outcome |
| **SISCAN screening** | DATASUS | Counts by UF × year × result (long format) | 2013+ | **Aggregate** | cervical cytology/histology, mammography, breast cytology/histology; by residence and by service location |
| **PNS** | IBGE | One survey respondent (weighted survey) | 2013, 2019 only | Individual, survey | self-reported cancer diagnosis, Pap/mammography history, SUS vs private |
| **CNES** | MoH | One accredited oncology facility | latest snapshot | Facility | adult/paediatric, beds, lat/long, CNPJ (own and maintainer), capabilities |
| **Convênios** | CGU | One federal agreement on cancer | 1996+ | Facility-money | amount, beneficiary CNPJ → CNES |
| **geo_macroregiao** | MoH | Municipality | static | Geography | municipality → health region → macroregion → UF, coordinates |

### How to think about it: the unit-of-analysis ladder

The same disease appears in these tables at different grains. Choosing the grain *is* choosing the question.

```
procedure (APAC row)  ──┐
case record (Painel)    ├─► individual-level (cannot be joined to each other: no patient ID)
death (SIM), case (RHC/RCBP, SINAN)
                        │
facility (CNES) ◄── CNES code ── APAC / Painel / RHC / Convênios
                        │
municipality × year × site(CID-10) ◄── the only universal join key
                        │
health region / macroregion / UF ◄── geo_macroregiao  (also the join to Genomas SUS macroregions)
```

Three consequences:

1. **Individual-level joins are not possible across systems** (CNS and patient IDs were deliberately dropped). You cannot follow one patient from screening → diagnosis → chemo → death. Any "patient journey" must be *reconstructed statistically* at the aggregate cell level, or stay inside one system.
2. **The cross-system join is ecological**: municipality/region × year × CID-10 site. Findings are population-level associations, with all the ecological-fallacy caveats.
3. **A row is not always a person.** An APAC row is a procedure (several per patient per treatment); a Painel row is a case record. Counting rows as patients inflates incidence.

---

## 2. What it cannot do (decide this first)

| Want | Verdict | Why |
| :--- | :--- | :--- |
| Train or evaluate a single-cell / multiomic foundation model | **No** | No molecular layer at all |
| Predict drug response from expression | **No** | Treatment is recorded, expression is not |
| Molecular subtyping (ER/HER2, driver mutations) | **Only weakly** | Inferred from drug choice (see §4, Problem 6); RHC/Painel dictionaries list no biomarker field |
| Individual-level survival with covariates | **Partly** | RCBP has vital status + last contact + stage; RHC has disease state at end of treatment; both are registry-limited and may be sparse in stage |
| Incidence and mortality *rates* | **Not out of the box** | No population denominators (need IBGE census/projections); RCBP covers only registry catchments, so national incidence needs INCA estimates |
| Causal effect of treatment or funding | **Weak** | Observational, confounded by access and severity, no patient linkage |
| Private-sector / supplementary-health cancer care | **Blind spot** | Public-sector (SUS) sources, plus hospital registries; private care is missing or partial |

---

## 3. Data-quality traps to check at load time

These come from reading the dictionaries; each is a testable assertion, not a conclusion.

- **SIM scope mismatch.** README says only malignant causes (`C00`–`C97`, confirmed line by line); the CID-10 dictionary says `C00–C97, D00–D48 and B21` (HIV). Assert the actual `CAUSA_BASICA` range before computing any cancer mortality.
- **Stage and grade missingness.** `Ignorado` / `Sem informação` / `99` values are explicit categories. Compute the fill-rate per site, year, UF and facility *before* modelling stage; missingness is probably not random (worse in under-resourced regions), which makes "stage" a biased variable.
- **Era breaks.** SIM changes CID-9 → CID-10 (1996); PNS 2013 vs 2019 have different layouts (2013 has age at diagnosis; 2019 has multi-type flags). Do not pool across eras without a crosswalk.
- **Date semantics in RHC.** Several columns look inconsistently named (for example `ANOPRIDI` is described as a date, `DTPRICON` as a year). Verify on real values before deriving intervals.
- **Date inconsistencies in RCBP.** Last contact before diagnosis occurs in the source and is not corrected.
- **Time-to-treatment sign and sentinel.** `DIAS_ATE_TRATAMENTO` is a signed string; `99999` means no treatment recorded. Parse carefully, treat negatives as a data-quality flag, not a negative wait.
- **Text-typed columns.** Painel and SIASUS store most fields (including dates and values) as text in `DD/MM/YYYY` or `DDMMAAAA`. Cast explicitly.
- **Static vs living tables.** CNES is a snapshot (latest month replaces prior), so a 2013 treatment linked to today's CNES facility inherits *today's* beds and accreditation. Time-leakage risk in any facility-capacity feature.
- **Selection.** RHC is hospital-based (referral-selected), RCBP is population-based but only in some cities, Painel/SIASUS are SUS-only. Never treat one as representative of the national picture without stating the frame.
- **Denominator gap.** Rates need IBGE populations by age, sex and municipality-year, which this dataset does not ship.

### Privacy note

All sources are de-identified and the curation drops CNS/IDs, but RCBP keeps `Data de Nascimento`, municipality, and diagnosis date together, and SIM keeps birth date, death date and municipality. That is a quasi-identifier combination, and rare cancers in small municipalities are the high-risk cells. Treat the individual-level tables as sensitive under LGPD: work locally, aggregate or coarsen (age bands, year, health region) before any export, and suppress small cells in any shared output. The same discipline as [E1.3 donor re-identification](../04-experiments/measurement-and-batch-effects/E1.3-donor-reidentification/) applies here: *test* re-identifiability rather than assume it.

---

## 4. Problems it can address, and how to approach each

Each problem: **why it matters**, **target**, **data**, **approach**, **pitfalls**. Ordered by value-to-effort.

### Problem 1: Late-stage diagnosis (stage shift)

- **Why:** Stage at diagnosis is the strongest single determinant of cancer outcome, and the one most amenable to health-system intervention (screening, referral, access). It is also the clinical endpoint that any early-detection biology (cfDNA, methylation) is ultimately meant to move.
- **Target:** binary `late = stage III/IV` (or ordinal 0–IV), per case, conditioned on known stage.
- **Data:** Painel (`ESTADIAMENTO`, topography, age, sex, municipality, facility), RHC (TNM, stage, tobacco/alcohol/family history), RCBP (`Extensão`), SIASUS (stage, nodes).
- **Approach:** (a) *Descriptive*: site × region × year stage distributions. (b) *Predictive*: gradient-boosted trees with site, age, sex, region, facility type, year; evaluate with **spatial and temporal hold-outs** (hold out whole health regions / the latest years), not random splits. (c) *Explanatory*: add area-level features (screening volume from SISCAN, travel distance to nearest CNES facility, facility capacity) as predictors, with region random effects.
- **Pitfalls:** missing stage is informative (model missingness explicitly, or you will learn the registry's coding quality instead of biology); lead-time and length bias when relating screening to stage; facility effects confound regional effects.

### Problem 2: Time-to-treatment and the 60-day legal standard

- **Why:** Brazilian Law 12.732/2012 sets a 60-day window from diagnosis to first treatment. `DIAS_ATE_TRATAMENTO` makes compliance directly measurable, a rare case of a *policy-defined, falsifiable target* in public data.
- **Target:** days from diagnosis to treatment; compliance (`≤ 60`) as binary; delay as a survival-style time-to-event (treatment is the event, no-treatment is censoring).
- **Data:** Painel (dates, diagnosis facility vs treatment facility, treatment type), CNES, geo.
- **Approach:** compliance rate by site, facility, region and year; **diagnosis-facility ≠ treatment-facility** as a referral-friction feature; Cox / accelerated-failure models for delay; funnel plots for facility comparison with proper shrinkage so small facilities are not over-ranked.
- **Pitfalls:** the `99999` sentinel and negative intervals; patients treated outside SUS vanish into "no treatment"; treatment type is determined *after* the wait, so do not use it as a predictor of the wait.

### Problem 3: Survival and outcome modelling

- **Why:** the endpoint that connects to every clinical claim a virtual cell might eventually make.
- **Target:** overall survival from diagnosis (RCBP: `Data de Diagnostico`, `Data do Óbito`, `Data de Último Contato`, `Status Vital`); RHC: `ESTDFIMT` (response at end of first treatment) as a short-term outcome.
- **Approach:** Kaplan–Meier / Cox per site with stage, age, sex, race, education, region; right-censor at last contact; report **net/relative survival** only if you can bring in life tables (otherwise say "overall survival"). Treat RHC response states as an ordinal outcome.
- **Pitfalls:** loss to follow-up in registries is large and non-random (informative censoring); `Status Vital` quality depends on death-linkage; RCBP is only registry catchments (urban, mostly South/Southeast), so survival is not national.

### Problem 4: Regional inequity and access geography

- **Why:** the largest within-Brazil signal is probably geography, and this is the dataset's unique strength (CNES lat/long + municipality-level everything + macroregions).
- **Target:** per-region mortality-to-incidence-style indicators, travel distance to the nearest adult/paediatric facility, share of patients treated outside their region of residence.
- **Approach:** build a municipality × site × year panel from SIM + Painel + CNES + IBGE population (external); compute residence-vs-service-location flows (Painel has both); map **care deserts** (high burden, low capacity); spatial models (BYM2 / INLA-style, or GAM with spatial smooth) for small-area risk with smoothing.
- **Pitfalls:** small-number instability (use empirical-Bayes smoothing), municipality code changes (the SIM table ships `COD_MUNICIPIO_RESIDENCIA_ATUAL` for this), SIM is by residence but treatment is by service location.

### Problem 5: Screening cascade (cervix and breast)

- **Why:** a closed loop from screening → positive result → histology → stage → mortality exists for two cancers, and cervical cancer is a known screening-sensitive disease. It is the cleanest place to test whether a population intervention shows up downstream.
- **Target:** screening coverage and positivity by UF/year; downstream late-stage share and mortality trend.
- **Data:** SISCAN (10 aggregate views), PNS 2013/2019 (self-reported screening, who paid, referral), Painel/SIM for cervix and breast sites.
- **Approach:** compare SISCAN volume with PNS-reported coverage to estimate **how much screening happens outside SUS** and where; lagged panel regression of coverage on late-stage proportion and mortality (UF × year); event-study around policy changes if dates are known.
- **Pitfalls:** SISCAN is counts of *exams*, not women (repeats, opportunistic screening); PNS has only two time points; ecological design cannot support individual-level causal claims.

### Problem 6: Treatment patterns, regimens and weak molecular labels (the bridge to multiomics)

- **Why:** this is the only place in the dataset where molecular biology leaks in. Regimens and high-cost drugs imply biomarker-defined disease, so the APAC tables can serve as a **weak-label proxy for molecular subtype at population scale**.
- **Target:** (a) regimen choice given site/stage/age; (b) a weak "molecular-subtype-implied" label per APAC (e.g. HER2-directed therapy in breast, a BCR-ABL inhibitor in leukemia, EGFR/ALK inhibitors in lung); verify the exact drug mapping against the SIGTAP procedure codes before using.
- **Approach:** parse `ESQUEMA_TERAPEUTICO_*` and `COD_PROCEDIMENTO_PRINCIPAL` into a regimen vocabulary; estimate, per site, the fraction of treated cases whose regimen implies a targetable subtype (a *lower bound* on prevalence, since untreated and unreimbursed cases are missed); compare against published subtype prevalences as a sanity check; measure **guideline concordance** by facility.
- **Pitfalls:** drug *availability and reimbursement* drive use, not just biology (a subtype may be under-treated because the drug is not in SUS); this yields a prevalence proxy, not patient-level labels; no linkage to any assay.

### Problem 7: Occupational carcinogen exposure (case series)

- **Why:** SINAN is the only table recording occupation × named carcinogen × cancer type. Exposure is the *input* side of carcinogenesis, upstream of any mutational signature.
- **Target:** which exposures co-occur with which sites/histologies, latency (exposure duration vs age at diagnosis), occupation clusters.
- **Approach:** descriptive association mining between the 16 exposure flags and CID-10 site (e.g. asbestos with mesothelioma/lung; benzene with leukemia; aromatic amines with bladder), expected-versus-observed against the published IARC associations as a *validation of data quality*; latency distributions; occupation (CBO) embeddings.
- **Pitfalls:** **case-only data**: no unexposed controls, so you cannot estimate risk or odds ratios, only within-case patterns; notification is heavily under-reported and driven by occupational-health surveillance capacity; exposure flags have many `Ignorado`.

### Problem 8: Funding versus capacity versus outcome

- **Why:** direct operational value (the README's own use case).
- **Target:** federal agreement value per facility versus capacity (beds, procedure volume) and compliance.
- **Approach:** join CGU agreements to CNES by CNPJ (own, or maintainer fallback, flagged by `CNES_VIA_CNPJ_MANTENEDORA`), then difference-in-differences or event-study around agreement dates on facility volume/compliance.
- **Pitfalls:** funds are targeted at struggling or large facilities (selection), agreements are filtered by keyword on the object text (recall unknown), maintainer fallback can attribute a network's money to one unit. Treat as exploratory, not causal.

### Problem 9: Weekend-sized ML targets that are *not* worth the effort

For completeness: **site classification from demographics**, **mortality "prediction" from aggregate counts** and **race-based risk scoring** are either trivial, leaky, or ethically problematic. Race/colour, education and region are useful for *measuring inequity*, not as predictors to feed a clinical score.

---

## 5. Connecting it to the virtual-cell program

The rest of this repo works at cell and molecule level. Onco-360 supplies what that stack lacks: **which cancers, which patients, and which clinical endpoint matter in Brazil**.

| Link | What Onco-360 contributes | What the molecular side contributes | Concrete output |
| :--- | :--- | :--- | :--- |
| **Burden-versus-coverage audit** | Cases and deaths per ICD-O site, by region, sex, age | Number of cells/donors per tissue/disease in [CELLxGENE](./datasets.md), TCGA-like cohorts, perturbation atlases | A table: *share of Brazilian cancer burden* vs *share of omics data* per site, flagging high-burden, low-data sites (e.g. cervix, stomach, and anywhere with a heavy Brazilian share) |
| **Ancestry and population context** | Regional case mix and race/colour distributions | [Genomas SUS](./datasets.md#genomas-sus) allele frequencies per macroregion (same macroregion keys via `geo_macroregiao`) | Region-level join: which germline-risk variants (e.g. known founder variants) are common where, set beside where the cancers cluster. Hypothesis-generating only; any variant-prevalence claim needs checking against the source |
| **Tissue/cell-type mapping** | ICD-O topography + morphology | Tissue and cell-type ontology in CELLxGENE | A crosswalk ICD-O → UBERON/CL, so a model's cell types can be traced to a clinical tumor site |
| **Population priors for synthetic cohorts** | Joint distribution of age, sex, site, stage, first treatment by region | Patient-level models (Phase 6, [E6.1](../00-plan/roadmap.md)) that need realistic evaluation cohorts | A cohort simulator that resamples marginals/conditionals from Onco-360, used to stress-test patient-level predictors for distribution shift |
| **Clinical-endpoint realism check** | Real-world stage-shift, delay and survival effect sizes | Claims that an AI model "improves outcomes" | Effect-size yardsticks: how large is a plausible gain from earlier treatment relative to the spread across regions? |
| **Weak molecular labels** | Regimen-implied subtype (Problem 6) | Bulk/single-cell subtype classifiers | A sanity prior for subtype frequencies in the Brazilian treated population |

### What *not* to claim

- No result from this dataset can be a claim about molecular mechanism, perturbation response or cell-state prediction.
- Cross-system ecological correlations (e.g. screening and mortality by UF) are not individual-level effects.
- A virtual cell cannot be "validated" against Onco-360; it can only be *prioritised* and *contextualised* by it.

---

## 6. Plan

### Step 0: Acquire and profile (small, do first)

1. Download from Kaggle into an isolated directory (treat as untrusted data); read `onco360-metadados.csv` for actual row counts, sizes and dates.
2. Profile each parquet: row counts, column fill-rates, cardinalities, date ranges, and run the load-time assertions in §3.
3. Record the *real* numbers in this file (replace the "unverified" notes) and in the [research log](../research-log.md).
4. Fetch IBGE population estimates (age × sex × municipality × year) as an external join table.

**Exit check:** a one-page profile with fill-rates for stage, race, treatment date and vital status per source; the SIM scope question is resolved.

### Step 1: Build the shared panel

A municipality × year × CID-10-site (3-character) table with: SIM deaths, Painel cases (by stage and first treatment), SIASUS procedure counts, SISCAN volumes (UF-level, broadcast down), nearest-facility distance, and population denominators. This single table supports Problems 1, 2, 4, 5 and 8.

### Step 2: Experiments

Per this repo's convention: one per area, the untested domain first, each falsifiable. Epidemiology and health-services data are entirely untested in this repo, so all of these are first-of-kind; IDs are provisional (`D` for data-side) and not yet in the roadmap.

| ID (proposed) | Question | Hypothesis | Metric | Baseline / kill criterion |
| :--- | :--- | :--- | :--- | :--- |
| **D1** | Is "late stage" predictable from non-clinical context, and does missing stage carry signal? | A model using only site, age, sex, region and facility predicts late stage better than chance; a model of *stage missingness* predicts almost as well as one of stage itself | AUROC / calibration under region-held-out and year-held-out splits | Prior-by-site baseline. **Killed** if region-held-out AUROC is within noise of the site-prior |
| **D2** | How compliant is the 60-day rule and what explains the gap? | Diagnosis-facility ≠ treatment-facility and low-capacity regions explain most of the variance in delay | Compliance rate by region; variance partitioned between facility, region and site | Null: facility effect ≈ 0 after shrinkage. **Killed** if funnel plots show no facility outliers |
| **D3** | Burden-versus-omics-coverage | A few high-burden Brazilian sites have disproportionately little omics data | Rank correlation of burden share vs data share; list of top-N mismatches | Random pairing. This is descriptive, so "killed" means *no mismatch worth reporting* |
| **D4** | Do regimen records recover known subtype structure? | Regimen-implied HER2-directed share in breast APAC falls in the published range | Implied prevalence vs literature range, by age and year | **Killed** if implied prevalence is implausible even as a lower bound (meaning the mapping or coverage is wrong) |
| **D5** | Does screening volume predict later stage shift? | UF-level mammography/cytology coverage is negatively associated with late-stage share with a lag | Lagged panel regression coefficient with CI; placebo (non-screened sites) | Placebo sites show the same slope → confounding, claim **dropped** |
| **D6** | Do SINAN exposure–site associations match IARC? | Known pairs (asbestos–mesothelioma, benzene–leukemia, aromatic amines–bladder) rank at the top | Enrichment of known pairs among top associations | Permutation of site labels. **Killed** if known pairs are not enriched (data too sparse or mis-coded) |
| **D7** | Re-identifiability of the individual-level tables | RCBP/SIM quasi-identifiers (birth date + municipality + date) uniquely identify a meaningful fraction of rows | Fraction of rows in cells of size < k | Coarsened version (age band, year, region). Determines what can be shared |

**Recommended order:** Step 0 → D3 (cheap, no modelling, directly useful to the program) → D7 (decides what is shareable) → D1/D2 (the main modelling work) → D4 (the molecular bridge) → D5/D6.

### Step 3: Decision gate

After D1–D4: if stage/outcome fill-rates are too low or the facility signal is null, **stop modelling and report the data as descriptive context only**. Do not stretch it into a prediction project.

---

## 7. Open questions

- What are the real fill-rates for stage, race, vital status and `DIAS_ATE_TRATAMENTO`? (Step 0.)
- Does RHC carry any biomarker field not listed in the dictionary? (The dictionary lists none; check the raw schema.)
- Is the RHC snapshot's time window recent enough to be useful, given the INCA download was discontinued?
- Can `COD_PROCEDIMENTO_PRINCIPAL` be mapped to SIGTAP drug names so Problem 6 is feasible without free-text parsing?
- Which population source and projection vintage to use for denominators?
- Is there any appetite to link this to the repo's Brazilian-genomics thread (Genomas SUS) beyond region-level joins?

## References

- Repo and data dictionaries: <https://github.com/rafa-trindade/onco-360-foundation> (`docs/data-dictionaries/`)
- Kaggle dataset: <https://www.kaggle.com/datasets/rafatrindade/onco-360>
- Related notes here: [computational-oncology](../01-foundations/computational-oncology.md), [datasets.md](./datasets.md) (Genomas SUS, CELLxGENE), [roadmap Phase 6](../00-plan/roadmap.md)
