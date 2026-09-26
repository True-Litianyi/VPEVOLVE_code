# VPEvolve: code, simulator, and layouts

This repository contains the VPEvolve recipe-development code, a standalone
differentiable lithography simulator, and the 20 FreePDK45-derived GDS windows
used in the study. The release is Apache-2.0 licensed.

- **Agent and experiment code:** `src/vpevolve/`, `experiments/`, `configs/`, and
  the initial recipes in `data/assets/cases/`.
- **Standalone simulator:** `simulator/`, with its own installation guide,
  analytic optical modes, examples, and tests.
- **Data:** 10 Poly and 10 Metal1 GDS windows in `data/assets/cases/`;
  `data/assets/cases.json` records their layer, scoring core, and SHA-256 hashes.
- **Direct downloads:** `downloads/vpevolve-full-source-0.4.0.zip` contains
  the agent, simulator, and layouts; `downloads/vpevolve-open-testbed-0.1.0.zip`
  contains the standalone simulator and layouts; `downloads/vpevolve-20-gds.zip`
  contains the layout set and manifest.

The agent experiment pipeline requires a separately licensed commercial
lithography tool and process model. The standalone simulator supports optical
and resist simulation; it is not a replacement for the commercial OPC recipe
correction and evaluation pipeline.

## Agent setup and experiments

OPC recipe optimization with a Pi agent harness and measured, online experience.
The package includes 10 Poly and 10 Metal cases, initial recipes, and configurations
for the main method and four ablations. Every run starts with an **empty experience
store** and fixed engineering guidance; there is no preloaded historical bank.

## Setup

Requires Python 3.12+, Node.js 24+, a local Qwen service, and your own licensed
Calibre installation and compatible lithography model. **Calibre binaries,
licenses, and optical/resist models are not distributed.** No substitute model
or simulated evaluation is used when these dependencies are missing.

Install the Python and Pi dependencies:

```bash
bash scripts/install.sh
```

Place your external dependencies at these locations, or change `configs/site.json`
to point to existing installations:

```text
data/private/calibre/bin/calibre
data/private/calibre/bin/pdl_lib_mgr
data/private/license/license.dat
data/private/lithography/models/Lithomodel
data/private/lithography/models/...          # referenced optical/resist files
```

The initial recipes use `@LITHO_MODEL_ROOT@`; preparation binds it to your
`calibre.model_root`. Your model files must match the model names referenced by
the recipes. If your model uses another organization, adapt the recipe references.
Configure the local model name, endpoint, and context limits in `configs/model.json`.
Optional vLLM startup is provided by `scripts/serve-vllm.sh`; select the weights,
GPUs, tensor parallelism, and memory fraction explicitly through its environment variables.
Keep `data/private/` out of any release archive; Git ignores it.

## Experiments

```bash
# Check dependencies and prepare inputs without model or Calibre calls.
bash scripts/run.sh --arms full frozen without_m1 without_m2 without_m3 --prepare-only

# Main method, both layers, 10 optimization rounds per case.
bash scripts/run.sh --arms full

# Ablations, sharing the same empty-start protocol.
bash scripts/run.sh --arms frozen without_m1 without_m2 without_m3
```

Use `--layer poly` / `--layer metal`, `--case poly_01`, or `--workers N` to select
cases and concurrency. Full reuses and revises experience from its own trials.
Frozen disables online updates and exposes only the current recipe, latest
feedback, and fixed guidance. The other ablations replace domain reflection
(`without_m1`), condition-aware revision (`without_m2`), or prospective advice
(`without_m3`). Outputs and resumable state are written to `data/runs/`.

Fixed measurement points are generated from the supplied layouts and the settings
in `data/assets/cases.json`. They are independent of the optical model; Calibre
uses your model to produce the contours that are measured at those points.
Exact numerical agreement additionally requires matching process models and tool
versions. Empty-start runs are a different protocol from earlier source-seeded results.

## Layout

```text
src/vpevolve/        algorithm, Pi interface, and physical evaluation
configs/            model, site, and experiment configurations
experiments/run.py  common main/ablation entrypoint
scripts/            installation and launch helpers
data/assets/cases/  layouts and initial recipes; poly_01..10, metal_01..10
```

## License

This project is licensed under the [Apache License 2.0](LICENSE).
The adapted ACE prompt templates retain their bundled license. Calibre, its
licenses, and user-supplied process models are not included in this distribution.
