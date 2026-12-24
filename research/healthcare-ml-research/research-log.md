# Research Log

A dated record of what I did, what I learned, POC decisions, and what comes next — newest first. Keep entries concise and link directly to paper notes, experiments, or roadmap sections.

Entry format:

```markdown
## YYYY-MM-DD: <short title>

- **Did**:
- **Learned**:
- **POC decision**:
- **Open questions**:
- **Next**:
```

---

## 2026-12-24: Initialize `healthcare-ml-research/` hub and full-text read of *Capabilities of Gemini 4 in Medicine*

- **Did**:
  - Scaffolded [`research/healthcare-ml-research/`](./README.md) mirroring `virtual-cell-research/` (`00-plan/`, `01-foundations/`, `02-paper-notes/`, `03-data/`, `04-experiments/`, `papers/`, `research-log.md`) and linked it from [`research/README.md`](../README.md).
  - Mined all existing healthcare ML resources across `README.md`, `learning-path.md`, `papers/`, `courses/ai-for-medicine/`, `research/virtual-cell-research/03-data/onco-360-foundation.md`, and `research/usp-masters/advisors/chiavegatto.md` into v1 of [`00-plan/research-proposal.md`](./00-plan/research-proposal.md), [`00-plan/roadmap.md`](./00-plan/roadmap.md), and [`00-plan/study-guide.md`](./00-plan/study-guide.md) (keeping existing repo files in place).
  - Downloaded [`capabilities-of-gemini-4-in-medicine.pdf`](./papers/capabilities-of-gemini-4-in-medicine.pdf) (49 pages, Google DeepMind et al., `2026-12-22`), read the entire PDF verbatim including Appendices A–E, and wrote the full-text evidence-tagged note [`02-paper-notes/capabilities-of-gemini-4-in-medicine.md`](./02-paper-notes/capabilities-of-gemini-4-in-medicine.md).
  - Seeded [`01-foundations/healthcare-ml-foundation.md`](./01-foundations/healthcare-ml-foundation.md), [`01-foundations/insights-and-open-questions.md`](./01-foundations/insights-and-open-questions.md) (`I1`–`I6`), [`03-data/datasets.md`](./03-data/datasets.md), and [`04-experiments/`](./04-experiments/README.md).
- **Learned**:
  - Unspecialized Gemini 4 portfolios form the entire 8-point empirical cost-accuracy Pareto frontier across 12 clinical benchmarks (11,359 tasks): Neon (`xhigh`) leads overall (67.05%, 7/7 External-7 at 63.54% vs Opus 5.5 60.15%, $p=0.016$) at ~1.9× lower cache-equalized cost than Opus 5.5, while Helium (`high`) reaches 65.14% at ~4.3–4.4× lower cache-equalized provisional cost (matching Opus 5.5 on External-7 at 59.77% vs 60.15%).
  - High per-step accuracy (83–92%) masks a severe last-mile `pass@1` cliff (23.3% on `DAYJOB: Healthcare`, 55.6% on `HealthAdminBench v2`), and evaluation protocols (length/turn penalties, 11.0% acute-care API refusals, 1.54× tokenizer gaps) can swing rankings by 10–16+ points.
  - Multi-agent critique + Python execution on Antigravity adds +6.6 to +9.3 unpenalized points (biggest jumps on flawed-premise prompts and 12-lead ECGs), whereas raw SQL literature retrieval inside the harness adds only +0.4 to +1.3 points at 5–9× cost.
  - Every partner safety audit surfaced concrete errors despite strong tool execution — including prose transcription errors of read depths/dates (NICUnet/TBX20), a 20.7-pt cross-assay wet-lab forecast miss (MelanomaBox), an omitted post-ECT lithium restart (Abridge), and unmeasured false-positive rates on clean prescriptions (Practo).
- **POC decision**: none warranted for Gemini 4 itself (closed-weight commercial API models; proprietary Antigravity harness and internal suites). Instead, the paper sharpens open, low-cost queued experiments `E4.1` (length-penalty / refusal ranking sensitivity) and `E5.1` (critic verification + clean-control false-positive rate).
- **Open questions**: How do locally trained EHR models (e.g., JAMIA 2025) compare to peak-effort frontier SQL/FHIR agents on matched MIMIC-IV tasks? Can deterministic structured-output bindings eliminate tool-to-prose transcription errors?
- **Next**: Read JAMIA 2025 (Phase 3) and Futoma et al. *The myth of generalisability* (Phase 0), and pre-register `E0.1` (patient-level vs random split leakage on CXR) as the first runnable experiment.
