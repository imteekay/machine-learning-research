# FLDL: cfDNA colorectal cancer detection as extreme-scale MIL with Hopfield attention

> Widrich M, Patel A, Rumetshofer E, Ulz P, Coil K, Royce T, Lin C-H J, Bourgon R, Dutta A. ICML 2026 listings (poster, workshop "Structured Data for Health"). Listing A: *Detecting Sparse Colorectal Cancer Signals from Multi-Modal Cell-Free DNA Representations Using Modern Hopfield Attention* https://icml.cc/virtual/2026/72092 (OpenReview forum Nq5XAAIUSe). Listing B: *Learning Extremely Sparse Signals in High-Dimensional Cell-Free DNA Data Using Modern Hopfield Attention for Colorectal Cancer Detection* https://icml.cc/virtual/2026/71703 (OpenReview forum tCYH1EdShW). No arXiv version found · Code: none listed

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: see the [multimodal diagnostic proposal](../00-plan/proposals/multimodal-diagnostic-proposal.md)
- **Status**: skimmed, abstract-level only. I read the two ICML listing abstracts. I could NOT read the full text: OpenReview returned a browser-verification page and no arXiv/PDF was found.
- **Read on**: 2026-12-17

## 1. TL;DR

- **What**: Fragment-Level Deep Learning (FLDL), an end-to-end multiple-instance model over millions of cfDNA fragments per sample, using Modern Hopfield Networks for attention pooling; Listing A adds multi-modal fragment features including a HyenaDNA-based sequence embedding. **(paper, abstract)**
- **Why it matters**: It is the cleanest published framing of "tumor signal is a rare witness among millions of instances" (witness rate below 0.0001%), and a test of whether DNA FM embeddings help a clinical supervised task. **(paper, abstract; my take)**
- **Main claim**: Only attention-based FLDL beats a state-of-the-art ML model (a max-pooling deep model does not), despite only 4,394 training samples; it scales with samples and instances. **(paper, abstract)**

## Identification note

The user-supplied URL (72092) is Listing A, whose abstract matches "extreme-scale MIL with DNA FM embeddings". arXiv 2606.20174, suggested as related, is NOT this paper: I fetched it and it is a review, "Computational Methods and Challenges in Cell-Free DNA Analysis for Multi-Cancer Early Detection" (Starkey, Wojewodzic, Rzecki, cs.LG, submitted 2026-06-18). Listings A and B share authors and framing and appear to be versions of the same work, but I could not confirm this. **(my take)**

## 3. Method

- MIL over fragments with Modern Hopfield Networks for dense associative retrieval; baselines: an unnamed "state-of-the-art" ML model and a deep model with max pooling. **(paper, abstract)**
- Listing A: multi-modal fragment features, including a HyenaDNA-derived sequence embedding. Architecture sizes, feature list, and the HyenaDNA variant are not in the abstract. **(paper)**

## 4. Data

- Training set 4,394 samples; evaluation on "real-world clinical test sets" and "contrived test sets" (colorectal cancer). Cohort composition, stage mix, centers, case/control counts, and data availability: not stated in what I read. Author affiliations and funding were not shown on the listings, so I cannot say whether this is industry data. **(not accessed)**

## 5. Evaluation and results

- No numbers (AUC, sensitivity at specificity, intervals) are in the abstract; I have none to report. Whether test sets are held-out cohorts or random splits is not specified beyond "held-out". Confidence intervals: unknown. **(not accessed)**

## 6. Critical analysis

- Limitations: not accessible.
- Weaknesses I see (my take): "outperforms a state-of-the-art ML model" is uninterpretable without the baseline's identity, metric, and intervals; "contrived test sets" are likely in-silico dilutions, which can reward the model for detecting the dilution artefact; the comparison "only the attention model beats it" with n=4,394 needs seed variance. Workshop poster: lower review bar than the main track, and no code. Whether the HyenaDNA embedding adds anything over non-sequence fragment features (length, end motifs) is exactly the ablation I could not see.
- What would change my mind: ablation of the HyenaDNA embedding, CIs over seeds, and a held-out-site test.

## Relevance to the multimodal diagnostic proposal

Proposal: [multimodal-diagnostic-proposal.md](../00-plan/proposals/multimodal-diagnostic-proposal.md).

- **E0 (mixtures)**: contrived test sets and witness-rate dilution map directly onto the mixture design; ask for the same detection-vs-witness-rate curve.
- **FW2 (sequence encoder)**: it is a test of a DNA FM embedding (HyenaDNA) in a supervised clinical task.
- **E2 (fusion)**: multi-modal fragment features pooled by attention is a fusion design.
- **E3 (interpretability)**: attention weights as fragment-level evidence.
- **E1**: warns that a held-out cohort design is needed. E4, FW3: little. **(my take)**

## 8. Related work

DECIDIA (transformer + MIL on bisulfite cfDNA, 10-fold CV AUROC 0.980 reported in search snippet; not read; PMC11547222); the review above; [raw-read cfRNA FM](cfrna-raw-reads-foundation-model-mced.md).

## Resources

- https://icml.cc/virtual/2026/72092 · https://icml.cc/virtual/2026/71703 · https://openreview.net/forum?id=Nq5XAAIUSe · https://openreview.net/forum?id=tCYH1EdShW (the last two were not readable)
- Could not verify: full text, numbers, cohorts, code, license, arXiv existence.
