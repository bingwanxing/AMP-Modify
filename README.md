# AMP Modification Design

AMP-Modify is a research codebase for designing chemically modified antimicrobial peptides. It provides rule-constrained candidate generation, peptide structure compilation, matched-pair evidence retrieval, model-based screening, and agent workflows.

## What is included

- `generation/` defines modification rules and schemas, validates requests, and generates candidates.
- `smiles/` compiles normalized modification operations into stereochemistry-aware SMILES with RDKit.
- `knowledge/` builds, validates, and queries matched-pair evidence databases.
- `filtering/` adapts model features and screens peptide candidates.
- `single_agent/` contains planning, execution, and experiment runners.
- `agent_tools/` exposes the scientific modules through function tools.
- `experiments/` contains experiment implementations and their run logic.
- `run_*.sh` provides command-line entry points for setup, validation, and module tasks.

Model weights, generated results, local databases, and benchmark datasets are kept outside this public code release. Some experiment runners therefore require their documented input files and model assets before they can run.

## Requirements

- Linux or another Bash-compatible environment
- Conda or Miniconda
- Python 3.11 (created by the supplied environment file)

Optional workflows may also require RDKit, GPU-capable PyTorch, pretrained encoders, model checkpoints, an evidence database, and an API key for the selected language model provider.

## Install and check the environment

From the repository root:

```bash
./run_environment.sh setup
./run_environment.sh check
```

These commands create or update the `ampmodify` Conda environment and check the installed dependencies. If Conda is not on `PATH`, set `AMP_CONDA_SH` to the path of its shell hook. To use a different environment name, set `AMP_CONDA_ENV`.

Run module checks with the corresponding entry point:

```bash
./run_generation.sh test
./run_smiles.sh test
./run_knowledge.sh test
./run_filtering.sh test
./run_agent_tools.sh test
./single_agent/run_single_agent.sh test
```

## Common workflows

Validate the modification registry and inspect the example generation request:

```bash
./run_generation.sh validate
```

Generate candidates from the example request (requires an API key for the configured model provider):

```bash
export OPENAI_API_KEY="your-api-key"
export OPENAI_BASE_URL="https://your-provider.example/v1"
./run_generation.sh generate generation/examples/request.all-types.json \
  --output outputs/example/generation.json
```

`OPENAI_BASE_URL` may be omitted when the client’s default endpoint is appropriate. Keep credentials in environment variables or a local ignored environment file. Never commit API keys.

Compile generated candidates to structures:

```bash
./run_smiles.sh compile outputs/example/generation.json \
  --output outputs/example/structures.json \
  --smi-output outputs/example/candidates.smi
```

Screening needs the compatible encoder and model assets installed separately. After configuring those assets, run:

```bash
./run_filtering.sh validate
./run_filtering.sh screen outputs/example/structures.json \
  --target-family Staphylococcaceae \
  --output outputs/example/screening.json
```

Knowledge retrieval also needs a matched-pair database. Build one from suitable source tables with `./run_knowledge.sh build --help`, validate it, then query it with `./run_knowledge.sh query`. The source research datasets are not included in this release.

The single-agent runner provides state validation and policy inspection without starting a full experiment:

```bash
./single_agent/run_single_agent.sh validate single_agent/examples/toy_state.json
./single_agent/run_single_agent.sh policy single_agent/examples/toy_state.json
```

Full agent runs require model credentials and any evaluator or evidence assets referenced by the selected workflow. Experiment scripts document their own inputs, budgets, and output locations. Outputs are written under ignored local directories such as `outputs/` and `artifacts/`.

