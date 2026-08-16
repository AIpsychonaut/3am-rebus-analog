# A pre-registered REBUS analog fails in two instruct models for reasons its controls reveal

Paper for the [Apart Research Digital Minds Research Sprint](https://apartresearch.com/sprints/digital-minds-research-sprint-2026-08-14-to-2026-08-16) (14–16 August 2026).

**Author:** Akanksha Gupta, 3am Labs  
**Manuscript:** [`paper/FINAL.md`](paper/FINAL.md)

A residual operator shaped like REBUS (Carhart-Harris & Friston, 2019) is rejected on Qwen2.5-3B-Instruct and Llama-3.2-3B-Instruct (Unsloth rehost of Meta Llama-3.2-3B). The Llama write contrast clears four of five pre-registered criteria and is rejected by an entropy-matched temperature control (EDI 58.125 vs write +11.125). Qwen's write thins a frozen instruct-self axis; the 0–100 self-report moves the other way.

No phenomenology is attributed to either model.

## Trust the paper (CPU, minutes)

Python 3.10+, then:

```bash
pip install -r requirements-figures.txt
python scripts/audit_paper_numbers.py
python paper/figures/make_figures.py
```

`audit_paper_numbers.py` asserts the load-bearing cells in `data/summaries/` against the manuscript. `make_figures.py` regenerates Figure 1 (schematic), Figure 2, Figure A1, and Tables 1 and A1–A5. It aborts if a listed summary is missing.

Raw JSONL is not in this repository. The α=0.25 cells contain format-collapse loops; every number in the paper is supported by the official summaries.

## GPU replication (Modal L4, hours, not required)

The scored summaries are the lock. GPU replication needs a Modal account, an L4 GPU, `Qwen/Qwen2.5-3B-Instruct`, and the Unsloth rehost of Meta Llama-3.2-3B (the official gated Meta repo was unreachable from the compute host). Operators for Study 1 (amplitude collapse) and Study 2 (write attenuation) are in `src/`. Projection and energy-partition runners are not required to trust Table 1.

Llama weights: disclose the Unsloth rehost; do not describe it as a third family.

## Layout

```
data/summaries/     frozen official CSVs (sanitary names)
data/MANIFEST.md    CSV → study, Modal app id, n
paper/FINAL.md      submission manuscript
paper/figures/      PNGs + generator
paper/references.bib
scripts/audit_paper_numbers.py
src/                battery, Study 1/2 operators, CPU scorer
```

## License

Code: MIT. Manuscript and figures: CC-BY-4.0.
