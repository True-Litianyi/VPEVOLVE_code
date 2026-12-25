<h1 align="center">VPEvolve</h1>
<h3 align="center">A Self-Evolving Virtual Process Engineer for Computational Lithography</h3>

<p align="center">
  <a href="https://arxiv.org/abs/2609.32473"><img src="https://img.shields.io/badge/Paper-arXiv%202609.32473-EA4335?logo=arxiv&logoColor=white" alt="Paper"></a>
  <a href="https://true-litianyi.github.io/VPEVOLVE/"><img src="https://img.shields.io/badge/Project-VPEvolve-7952B3" alt="Project VPEvolve"></a>
  <a href="#evolution-dynamics"><img src="https://img.shields.io/badge/Trace-Evolution%20Dynamics-4285F4" alt="Evolution Dynamics"></a>
  <a href="simulator/README.md"><img src="https://img.shields.io/badge/Simulator-DiffLitho-FBBC04" alt="Lithography Simulator"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-34A853" alt="License"></a>
</p>

Optical proximity correction (OPC) recipes are not fixed parameter vectors:
process engineers combine global model-based settings with pattern-specific
local rules that grow as new lithography hotspots appear.

**VPEvolve** couples an executable **VPE harness** with a versioned **Skill Bank**
so a frozen language model can develop OPC recipes through measured
commercial-tool trials. It connects two decoupled updates while keeping model
weights fixed:

* **Recipe evolution** translates hotspot diagnoses into global parameter edits
  and pattern-matched local correction rules, compiles them against protected
  physical contracts, and retains only feasible improvements on fixed
  measurement gauges.
* **Experience evolution** reflects on every measured trial (retained or
  rejected) and updates scoped, evidence-linked engineering judgments with
  programmatic revision checks to guide subsequent trials.

<p align="center">
  <a href="assets/teaser.png">
    <img src="assets/teaser.png" alt="From manual OPC recipe development to VPEvolve" width="100%">
  </a>
</p>

In the paper, VPEvolve reduces mean maximum EPE from **18.294 to 5.361 nm** on
Poly (−70.7%) and from **22.052 to 15.692 nm** on Metal1 (−28.8%) across 20
FreePDK45 layout windows (10 per layer), with ten candidate trials per window.
All retained recipes satisfy the manufacturability and quality constraints.

This repository includes the **VPE harness**, **Skill Bank**, and **closed-loop
recipe optimization pipeline**, a runtime-independent agent interface with Pi
as the default runtime, **20 FreePDK45 layout windows**, and a standalone
**differentiable lithography simulator**.

## Evolution dynamics

<p align="center">
  <a href="assets/evolution_dynamics.gif">
    <img src="assets/evolution_dynamics.gif" alt="10-trial measured evolution on a dense Metal1 window" width="100%">
  </a>
</p>
<p align="center">
  <em>Dense Metal1 over 10 trials (22.78 → 14.91 nm Max EPE, −34.5%, zero MRC/SRAF violations): global tuning, local rule synthesis and refinement, and automatic transition to new bottlenecks.</em>
</p>

## Quick start

### Install

VPEvolve requires **Linux, Python 3.12+, and Node.js 24+**.

```bash
bash scripts/install.sh
```

### Configure

Provide your own Calibre installation, license, process model, and a tool-calling,
OpenAI-compatible inference endpoint.

- **[`configs/site.json`](configs/site.json)** — Set `home`, `license_file`, and `model_root`. The model directory must contain `models/Lithomodel` and its referenced files.
- **[`configs/model.json`](configs/model.json)** — Set `base_url` and `model`. Use `api_key_env` for authentication. Set `tokenize_endpoint` to the matching tokenizer service or remove it if unavailable.
- **[`configs/run.json`](configs/run.json)** — Defines the experiment budgets, evaluation protocol, and model settings for each role.

### Run

Each window starts with an empty Skill Bank and an independent budget of ten
candidate trials. The initial recipe and final retained recipe are evaluated
separately.

```bash
# Validate inputs and prepare measurement gauges
bash scripts/run.sh --case poly_07 --prepare-only

# Evaluate the initial recipe without an LLM
bash scripts/run.sh --case poly_07 --baseline-only

# Optimize a single layout window
bash scripts/run.sh --case poly_07

# Run a full layer or all 20 windows
bash scripts/run.sh --layer poly
bash scripts/run.sh --layer metal
bash scripts/run.sh
```

Use `--workers` to process independent windows in parallel. Completed windows
are reused when their inputs and configuration remain unchanged. Use a fresh
`--output` under `data/runs/` for an independent run.

### Results

Each directory under `data/runs/vpevolve/runs/<case_id>/` contains a final
`REPORT.json`, physical measurements (`trials/`), trial evidence (`evidence/`),
and Skill Bank revisions (`memory/`).

```bash
# Summarize completed windows
python3.12 -I scripts/summarize.py --partial

# Aggregate all 20 windows using the Table 1 metrics
python3.12 -I scripts/summarize.py
```

## Differentiable lithography simulator

For computational lithography and EDA research without commercial tool licenses,
[`simulator/`](simulator/README.md) provides a standalone PyTorch differentiable
high-NA TCC/SOCS optical and resist simulator, prebuilt focus modes
(`-30 / 0 / +30 nm`), and all 20 FreePDK45 GDS windows (`10 Poly`, `10 Metal1`).

```bash
cd simulator
python -m pip install -e .

python tools/gds_to_mask.py \
  poly-19-dense-x240-y480 mask.png \
  --bbox-um 10 6 11 7 \
  --pixel-nm 5

diff-litho-infer mask.png outputs/poly19 \
  --config configs/analytic_193nm.json \
  --modes modes \
  --input-pixel-nm 5 \
  --device cpu
```

See [`simulator/README.md`](simulator/README.md) for the differentiable PyTorch
API, optical configuration, and tests.

## License

Copyright 2026 VPEvolve contributors. VPEvolve is licensed under the
[Apache License 2.0](LICENSE). The reflection and curation templates are
adapted from [ACE](https://github.com/ace-agent/ace)
([license](third_party/licenses/ace.LICENSE)). The [layout windows](simulator/layouts/)
were cropped from full-chip designs generated with [FreePDK45](https://eda.ncsu.edu/freepdk/freepdk45/)
from NC State EDA.
