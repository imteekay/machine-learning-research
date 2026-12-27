# The past, present and future of de novo protein design (Nature 2026)

> Yang W., Wang S., Lee G.R., Zhang J.Z., Courbet A., Juergens D., Wang X., Schlichthaerle T., et al. *The past, present and future of de novo protein design*. Nature 652, 1139–1152 (29 Apr 2026). DOI: 10.1038/s41586-026-10328-7 · No code.

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 6](../00-plan/roadmap.md#phase-6-world-models-closed-loop-and-clinical-translation) (generate and design layer)
- **Status**: skimmed (metadata only)
- **Read on**: 2026-12-27

**Evidence caveat**: the Nature page returned HTTP 503. Bibliographic details are from Crossref (author list truncated to the first eight). Contents were **not read**; the page that pointed to it listed RFdiffusion (2023) as the de novo design example under "Drug Discovery" and gave no summary.

## 1. TL;DR

- **What**: a 2026 Nature review of de novo protein design (history, current state, outlook, per its title).
- **Why it matters for the virtual cell**: (my take) it is the clearest map of the **generate** side of AI for biology. The virtual cell is a *predict* system. Design models (proteins, and later regulatory sequences) are what a closed loop would eventually *propose*. Phase 6 needs to know what a mature generate-and-test loop looks like.
- **Main claim**: not extracted (not read).

## 2–5. Problem, method, data, results

Not applicable until read. When reading, capture: what counts as a validated design (wet-lab hit rate), which benchmarks exist, and how failures are reported.

## 6. Critical analysis

- Limitations (paper): unknown.
- Weaknesses I see (my take): protein design has fast, cheap in-silico filters and a clear experimental success criterion. Cell-level generation does not, so lessons may transfer only partially.
- What would change my mind: a section on closed-loop design-build-test would make it a direct input to E6.3/E6.5.

## 7. Relevance to my research

- Hypotheses worth testing: whether the evaluation practices in protein design (blind competitions, experimental hit rate as ground truth) can be borrowed for virtual-screen evaluation ([E6.7](../04-experiments/closed-loop-and-translation/E6.7-virtual-screen-hit-enrichment/)).

## 8. Related work

- [Boltz-1](./boltz-1.md) (structure prediction), [NanoFold](./nanofold.md) (reproducible structure benchmarks)
- [AIxBio roadmap mapping](../01-foundations/aixbio-roadmap-mapping.md)
