# e1: Hardware-Aware LLM Quantization Benchmarking Suite

[![Python 3.14+](https://img.shields.io/badge/python-3.14+-blue.svg)](https://www.python.org/downloads/)
[![Package Manager: uv](https://img.shields.io/badge/managed%20by-uv-purple.svg)](https://github.com/astral-sh/uv)
[![Inference Engine: Ollama](https://img.shields.io/badge/engine-Ollama-black.svg)](https://ollama.ai)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**e1** is an automated, hardware-aware evaluation framework designed to characterize the trade-offs of Post-Training Quantization (PTQ) on Small Language Models (SLMs, 1B–3.8B parameters) running on resource-constrained consumer hardware (Edge APUs, Apple Silicon, and unified memory architectures).

Rather than evaluating quantization in isolation, e1 simultaneously captures **functional reasoning degradation**, **language modeling perplexity**, and **sub-second hardware resource utilization** to reveal where models hit the non-linear "reasoning cliff."

---

## Table of Contents

- [Core Evaluation Pillars](#core-evaluation-pillars)
- [Key Features](#key-features)
- [Repository Architecture](#repository-architecture)
- [Prerequisites](#prerequisites)
- [Installation & Quickstart](#installation--quickstart)
- [Interactive Setup Wizard](#interactive-setup-wizard)
- [Configuration Schema (`config.yaml`)](#configuration-schema-configyaml)
- [CLI Reference](#cli-reference)
  - [Hardware Diagnostic Probe (`e1 --probe`)](#1-hardware-diagnostic-probe)
  - [Interactive Setup (`e1 init`)](#2-interactive-setup)
  - [Benchmarking Execution (`e1 run`)](#3-benchmarking-execution)
  - [Failure Mode Categorization (`e1 analyze`)](#4-failure-mode-categorization)
- [Benchmark Results & Empirical Insights](#benchmark-results--empirical-insights)
- [Sandbox Safety Model](#sandbox-safety-model)
- [License & Citation](#license--citation)

---

## Core Evaluation Pillars

e1 structures LLM evaluation across three interdependent pillars:

```
                      ┌─────────────────────────────────────────┐
                      │                 CaRINE                  │
                      │ Hardware-Aware Quantization Benchmarking│
                      └────────────────────┬────────────────────┘
                                           │
         ┌─────────────────────────────────┼─────────────────────────────────┐
         ▼                                 ▼                                 ▼
┌──────────────────┐             ┌──────────────────┐             ┌──────────────────┐
│     Pillar 1     │             │     Pillar 2     │             │     Pillar 3     │
│    Reasoning &   │             │    Linguistic    │             │ Hardware Systems │
│ Functional Logic │             │    Coherence     │             │    Telemetry     │
└────────┬─────────┘             └────────┬─────────┘             └────────┬─────────┘
         │                                │                                │
         ├─ MBPP (Pass@1)                 ├─ WikiText-2 Perplexity        ├─ Peak RSS (GiB)
         ├─ Isolated Python Sandbox       ├─ Sliding-window Stride         ├─ Gen Throughput (tok/s)
         └─ AST Failure Classification    └─ Log-Likelihood Loss          └─ Prompt Speed (tok/s)
```

1. **Pillar 1: Functional Reasoning & Task Execution**
   - Evaluates code generation and reasoning over the sanitized split of the **MBPP** (Mostly Basic Python Problems) dataset.
   - Measures strict **pass@1** functional correctness within an isolated execution sandbox.
   - Performs automated AST-based qualitative failure triage into:
     - **Syntax / Formatting Errors** (AST parse failures, markdown fence bleed)
     - **Logical / Algorithmic Errors** (Assertion errors, incorrect return values)
     - **Timeout / Infinite Loops** (Subprocess watchdog triggers)

2. **Pillar 2: Linguistic Coherence & Continuous Loss**
   - Measures cross-entropy loss and **Perplexity (PPL)** over the WikiText-2 validation set.
   - Uses sliding-window stride contexts to isolate foundational token prediction stability from task prompt templating.

3. **Pillar 3: Hardware Systems Telemetry**
   - Continuously monitors memory footprint via OS process polling (`psutil`) to log true **Peak Resident Set Size (RSS)** for Ollama and background runner processes.
   - Accurately clocks prompt evaluation latency (`prompt_eval_duration`) and token generation throughput (`eval_duration`, `tokens/second`).

---

## Key Features

- **Zero-Hardcoding Configuration:** Fully driven by declarative YAML configs (`config.yaml`) with complete programmatic defaults and CLI flag overrides.
- **Interactive Setup Wizard (`e1 init` / `e1 --wizard`):** Auto-probes CPU topology, available RAM, and local accelerator devices, queries Ollama for local models, and generates an optimized configuration file.
- **Non-Destructive Workflows:** Complete isolation between benchmark output directories. Historical datasets and telemetry logs are protected from accidental overwrites.
- **Air-Gapped / Offline Dataset Support:** Pre-configures Hugging Face datasets to use local caches without network hangs (`HF_HUB_OFFLINE=1`).
- **Engine Memory Hygiene:** Automatically unloads models via Ollama API (`keep_alive: 0`) between benchmark iterations to avoid memory leakage between test conditions.
- **Multi-Quantization Matrix:** Supports testing across FP16, INT8 (`Q8_0`), intermediate k-quants (`Q6_K`, `Q5_K_M`), and 4-bit tiers (`Q4_K_M` vs. naive uniform `Q4_0`).

---

## Repository Architecture

```
.
├── pyproject.toml              # Project metadata, dependencies, and [project.scripts] CLI entry point
├── README.md                   # Repository documentation and benchmark results
├── uv.lock                     # Deterministic dependency lockfile
├── carine_exploratory_benchmark.ipynb # Exploratory notebooks and visualization prototypes
├── results/                    # Ground-truth benchmark telemetry CSVs (12 model conditions)
│   ├── mbpp_llama3.2_1b_instruct_q4_0_...csv
│   ├── mbpp_llama3.2_3b_instruct_q5_K_M_...csv
│   └── ...
├── scripts/                    # Standalone utility scripts for analysis
└── src/
    └── e1/                     # Modular Python package
        ├── __init__.py         # Package exports
        ├── __main__.py         # Enables `python -m e1` execution
        ├── analysis.py         # AST parser & sandbox failure mode categorizer
        ├── cli.py              # CLI entry point (`e1` command dispatcher)
        ├── config.py           # Dataclass configuration layer and YAML loader/serializer
        ├── evaluator.py        # MBPP benchmark loop, sample batching, and progress reporter
        ├── ollama_client.py    # Robust HTTP client for Ollama daemon API
        ├── perplexity.py       # WikiText-2 sliding-window perplexity evaluator
        ├── prompts.py          # Prompt formatting, code block extraction, and sanitization
        ├── sandbox.py          # Subprocess execution sandbox with timeout enforcement
        ├── telemetry.py        # Host hardware probe (CPU, RAM, GPU/Metal/ROCm/APU)
        └── wizard.py           # Interactive terminal onboarding wizard
```

---

## Prerequisites

1. **Python 3.14+**
2. **[uv](https://github.com/astral-sh/uv)** (recommended fast Python package manager):
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```
3. **[Ollama](https://ollama.ai)**:
   Ensure the Ollama daemon is running locally:
   ```bash
   ollama serve
   ```

---

## Installation & Quickstart

Clone the repository and install dependencies with `uv`:

```bash
git clone https://github.com/onkhida/carine-quant-harness.git
cd carine-quant-harness

# Sync and install virtual environment with CLI tool
uv sync
```

Verify the installation by running the hardware diagnostic probe:

```bash
uv run e1 --probe
```

---

## Interactive Setup Wizard

e1 provides an interactive terminal setup wizard that queries your system hardware, lists existing Ollama models, and outputs a ready-to-run `config.yaml`:

```bash
uv run e1 init
```

```
========================================================================
CaRINE INTERACTIVE SETUP WIZARD
========================================================================
[1/4] Hardware Environment Detection
------------------------------------------------------------------------
  Detected OS: linux (x86_64)
  CPU Cores: 8 physical, 16 logical
  System Memory: 29.02 GiB
  Suggested Profile: edge_apu

Select your hardware deployment profile:
  1) Edge APU / Unified Memory Laptop (Default)
  2) Apple Silicon (M1/M2/M3/M4)
  3) Workstation / Discrete GPU (CUDA / ROCm)
  4) Cloud / Server CPU-only
Selection [1]: 1
...
[✓] Configuration successfully written to: config.yaml
```

To bootstrap without interactive prompts, pass `--non-interactive`:
```bash
uv run e1 init --non-interactive --output config.yaml
```

---

## Configuration Schema (`config.yaml`)

Below is an annotated example of a generated `config.yaml`:

```yaml
version: 1

# Host hardware profile
hardware:
  profile: edge_apu               # Options: edge_apu, apple_silicon, workstation_gpu, server_cpu
  cpu_threads: 8                  # Thread allocation limit
  target_device: cpu

# Inference engine connection
engine:
  type: ollama
  host: http://localhost:11434
  timeout_seconds: 120
  unload_after_run: true          # Free memory between models (keep_alive: 0)

# Target benchmark tasks
benchmarks:
  mbpp:
    enabled: true
    samples: 50                   # Number of sanitized MBPP problems to evaluate
    timeout_seconds: 5            # Sandbox execution timeout per task
    dataset_name: mbpp
    dataset_split: test
  wikitext2:
    enabled: false
    stride: 256
    max_tokens: 10000

# Model matrix to evaluate
models:
  - tag: llama3.2:3b-instruct-q8_0
    architecture: llama3.2
    parameters_b: 3.21
    quant_method: Q8_0
    is_instruct: true
  - tag: llama3.2:3b
    architecture: llama3.2
    parameters_b: 3.21
    quant_method: Q4_K_M
    is_instruct: true
  - tag: qwen2.5-coder:1.5b
    architecture: qwen2.5
    parameters_b: 1.54
    quant_method: Q4_K_M
    is_instruct: true

# Runtime execution preferences
execution:
  output_dir: results
  auto_analyze_failures: true     # Run AST failure triage immediately after benchmark
  save_task_metrics: true
  temperature: 0.0
```

---

## CLI Reference

The `e1` executable provides four primary modes of operation.

### 1. Hardware Diagnostic Probe
Inspect host CPU, memory, accelerators, and active Ollama models:
```bash
uv run e1 --probe
```

### 2. Interactive Setup
Run the onboarding wizard to configure hardware profiles and model suites:
```bash
uv run e1 init [--output PATH] [--non-interactive]
```

### 3. Benchmarking Execution
Execute the evaluation sweep as defined in `config.yaml`:
```bash
uv run e1 run
```

You can override configuration settings on the fly without editing the YAML file:
```bash
# Run a single model across 10 samples into a custom test directory:
uv run e1 run --models llama3.2:1b --samples 10 --output-dir test_results

# Execute with a specific config file and custom sandbox timeout:
uv run e1 run --config my_custom_config.yaml --timeout 10
```

### 4. Failure Mode Categorization
Classify generated test CSVs into AST syntax, logic assertion, and timeout failures:
```bash
uv run e1 analyze [--results-dir PATH]
```

---

## Benchmark Results & Empirical Insights

Empirical results gathered across **12 model conditions** on an AMD Ryzen 7 5700U APU (8C/16T, 29.02 GiB Unified RAM) on 50 tasks from the MBPP sanitized split:

| Model Tag | Quant Method | Pass@1 (%) | Gen Speed (tok/s) | Prompt Speed (tok/s) | Peak RSS (GiB) | Primary Failure Mode |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **qwen2.5-coder:1.5b-instruct-q8_0** | INT8 (`Q8_0`) | **70.0%** (35/50) | 26.54 | 145.45 | 3.01 | Logical / Algorithmic (15) |
| **llama3.2:3b-instruct-q5_K_M** | 5-bit (`Q5_K_M`) | **66.0%** (33/50) | 19.82 | 87.72 | 4.39 | Logical / Algorithmic (17) |
| **qwen2.5-coder:1.5b** | 4-bit (`Q4_K_M`) | **66.0%** (33/50) | 39.88 | 185.19 | 2.14 | Logical / Algorithmic (17) |
| **llama3.2:3b-instruct-q6_K** | 6-bit (`Q6_K`) | **64.0%** (32/50) | 18.73 | 79.37 | 4.90 | Logical / Algorithmic (18) |
| **llama3.2:3b-instruct-q8_0** | INT8 (`Q8_0`) | **62.0%** (31/50) | 15.93 | 64.94 | 6.23 | Logical / Algorithmic (19) |
| **llama3.2:3b** | 4-bit (`Q4_K_M`) | **62.0%** (31/50) | 21.32 | 99.01 | 3.84 | Logical / Algorithmic (19) |
| **llama3.2:1b** | INT8 (`Q8_0`) | **58.0%** (29/50) | 32.74 | 200.00 | 2.29 | Logical / Algorithmic (21) |
| **llama3.2:1b-instruct-q6_K** | 6-bit (`Q6_K`) | **54.0%** (27/50) | 38.46 | 238.10 | 1.94 | Logical / Algorithmic (23) |
| **llama3.2:1b-instruct-q5_K_M** | 5-bit (`Q5_K_M`) | **54.0%** (27/50) | 41.67 | 250.00 | 1.89 | Logical / Algorithmic (23) |
| **llama3.2:1b-instruct-q4_K_M** | 4-bit (`Q4_K_M`) | **46.0%** (23/50) | 61.21 | 322.58 | 1.89 | Logical / Algorithmic (27) |
| **llama3.2:1b-instruct-q4_0** | 4-bit (`Q4_0`) | **44.0%** (22/50) | 57.94 | 312.50 | 1.87 | Syntax (1), Timeout (1), Logic (26) |
| *llama3.2:3b-text-q8_0 (Base)* | INT8 (`Q8_0`) | **0.0%** (0/50) | 15.65 | 68.49 | 6.18 | Syntax / Formatting (50) |

### Key Takeaways

1. **The 4-Bit Reasoning Cliff in 1B Models:**
   - In the 1B parameter regime, degrading from 5-bit (`Q5_K_M`, 54%) down to 4-bit (`Q4_K_M`, 46%) results in an **8% absolute drop** in functional correctness.
   - At 4-bit naive uniform quantization (`Q4_0`, 44%), structural collapse begins to emerge: AST parsing fails due to malformed code generation and infinite loop execution timeouts occur.
2. **Intermediate 5-Bit / 6-Bit Sweet Spot:**
   - In 3B models, 5-bit quantization (`Q5_K_M`, 66.0%) actually outperformed the 8-bit baseline (62.0%) while reducing peak memory by **29.5%** (4.39 GiB vs. 6.23 GiB) and accelerating throughput by **24.4%** (19.8 tok/s vs. 15.9 tok/s).
3. **Cross-Architecture Generalization:**
   - Architecture and code-specialized pretraining overpower raw parameter scale: **Qwen2.5-Coder 1.5B (4-bit)** achieves **66.0% pass@1**, outperforming the general-purpose **LLaMA-3.2 3B 8-bit (62.0%)** while consuming only 2.14 GiB of RAM (a **65.6% memory reduction**) and running nearly **2.5× faster** (39.88 tok/s vs. 15.93 tok/s).

---

## Sandbox Safety Model

Benchmarking code-generating LLMs presents inherent security risks when executing untrusted generated code. e1 implements a defense-in-depth sandbox:

1. **AST Extraction & Validation:** Python code blocks are extracted and parsed via the Python `ast` module prior to execution to detect syntax errors before spawning processes.
2. **Isolated Subprocess Isolation:** Each test case runs in a detached child subprocess with its own clean scope.
3. **Strict Timeouts & Watchdogs:** Every task execution is governed by a hard watchdog timer (default: 5 seconds) to prevent infinite loops, recursion depth explosions, or hanging subprocesses.
4. **Namespace Confinement:** Test harnesses wrap the model's generated function within a dedicated execution namespace and evaluate standard unit test assertions without granting filesystem write permissions.