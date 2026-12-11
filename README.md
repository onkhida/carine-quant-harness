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
├── results/                    # Ground-truth CSVs, Fedora runs (11 conditions + 1 pilot) + provenance README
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

All numbers below are generated from the measured CSVs by
[`scripts/summarize_results.py`](scripts/summarize_results.py) (full output in
[`derived/summary.md`](derived/summary.md)); see [`results/README.md`](results/README.md) for
provenance, column definitions and caveats.

**Setup:** Lenovo ThinkPad P14s Gen 7 AMD, AMD Ryzen AI 7 PRO 450 (8 cores / 16 threads),
32 GB DDR5-5600. The Radeon 860M integrated GPU was **not** used: Ollama ran 100% on CPU with
its default 4096-token context. MBPP sanitized test split, first 50 tasks, temperature 0,
at most 256 generated tokens, one attempt per task (pass@1).

**Conditions:** 11 instruct conditions (Llama 3.2 1B at Q4_0, Q4_K_M, Q5_K_M, Q6_K, Q8_0;
Llama 3.2 3B at Q4_K_M, Q5_K_M, Q6_K, Q8_0; Qwen2.5-Coder 1.5B at Q4_K_M, Q8_0), plus one
pilot. The untagged defaults are `llama3.2:1b` = Q8_0 and `llama3.2:3b` /
`qwen2.5-coder:1.5b` = Q4_K_M. The pilot `llama3.2:3b-text-q8_0` is a base (non-instruct)
model used as an early sanity check; it is not one of the 11 conditions.

**Columns:** *Gen tok/s* and *Prompt tok/s* are means of the per-task rates reported by
Ollama. *Latency* is Ollama's total request time per task (not including running the tests).
*Peak RSS* is the largest of 50 memory samples, each taken once right after a generation
request (see the caveats in `results/README.md`).

### Fedora Linux (2, 10 and 15 Nov 2026)

| Model tag | Model | Quant | pass@1 | Gen tok/s | Prompt tok/s | Mean latency (s) | Median latency (s) | Peak RSS (GiB) |
| :--- | :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| `llama3.2:1b-instruct-q4_0` | Llama 3.2 1B | Q4_0 | 44.0% (22/50) | 57.91 | 626.92 | 1.38 | 1.07 | 1.87 |
| `llama3.2:1b-instruct-q4_K_M` | Llama 3.2 1B | Q4_K_M | 46.0% (23/50) | 61.18 | 571.74 | 1.02 | 0.90 | 1.89 |
| `llama3.2:1b-instruct-q5_K_M` | Llama 3.2 1B | Q5_K_M | 54.0% (27/50) | 54.06 | 305.45 | 1.11 | 0.95 | 1.95 |
| `llama3.2:1b-instruct-q6_K` | Llama 3.2 1B | Q6_K | 54.0% (27/50) | 46.98 | 377.00 | 1.13 | 1.00 | 2.05 |
| `llama3.2:1b` | Llama 3.2 1B | Q8_0 | 58.0% (29/50) | 32.65 | 398.04 | 1.40 | 1.24 | 2.29 |
| `llama3.2:3b` | Llama 3.2 3B | Q4_K_M | 62.0% (31/50) | 21.28 | 178.28 | 3.18 | 2.39 | 3.84 |
| `llama3.2:3b-instruct-q5_K_M` | Llama 3.2 3B | Q5_K_M | 66.0% (33/50) | 20.73 | 102.98 | 3.48 | 2.60 | 4.14 |
| `llama3.2:3b-instruct-q6_K` | Llama 3.2 3B | Q6_K | 64.0% (32/50) | 20.09 | 137.33 | 3.45 | 2.95 | 4.46 |
| `llama3.2:3b-instruct-q8_0` | Llama 3.2 3B | Q8_0 | 62.0% (31/50) | 15.88 | 158.68 | 4.44 | 3.43 | 6.23 |
| `qwen2.5-coder:1.5b` | Qwen2.5-Coder 1.5B | Q4_K_M | 66.0% (33/50) | 45.04 | 414.98 | 1.39 | 1.02 | 1.97 |
| `qwen2.5-coder:1.5b-instruct-q8_0` | Qwen2.5-Coder 1.5B | Q8_0 | 70.0% (35/50) | 28.36 | 324.09 | 2.34 | 1.83 | 2.60 |
| *`llama3.2:3b-text-q8_0` (pilot)* | *Llama 3.2 3B base* | Q8_0 | 0.0% (0/50) | 14.91 | 128.28 | 18.05 | 19.33 | 6.06 |

### Windows 11 Pro repeats (24 Nov 2026)

Four Fedora conditions were re-run on the same laptop under Windows 11 Pro.

| Model tag | Model | Quant | pass@1 | Gen tok/s | Prompt tok/s | Mean latency (s) | Median latency (s) | Peak RSS (GiB) |
| :--- | :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| `llama3.2:1b-instruct-q4_K_M` | Llama 3.2 1B | Q4_K_M | 50.0% (25/50) | 62.54 | 447.81 | 1.11 | 0.88 | 1.62 |
| `llama3.2:1b-instruct-q5_K_M` | Llama 3.2 1B | Q5_K_M | 50.0% (25/50) | 58.01 | 481.74 | 0.97 | 0.83 | 1.70 |
| `llama3.2:3b-instruct-q5_K_M` | Llama 3.2 3B | Q5_K_M | 64.0% (32/50) | 21.06 | 128.76 | 7.35 | 2.36 | 3.86 |
| `qwen2.5-coder:1.5b` | Qwen2.5-Coder 1.5B | Q4_K_M | 66.0% (33/50) | 43.18 | 214.04 | 1.70 | 1.29 | 1.72 |

Per-task agreement with the Fedora run of the same model:

| Model tag | Same outcome | Fedora pass@1 | Windows pass@1 | Only Fedora passed | Only Windows passed | McNemar p |
| :--- | :---: | :---: | :---: | ---: | ---: | ---: |
| `llama3.2:1b-instruct-q4_K_M` | 48/50 | 23/50 | 25/50 | 0 | 2 | 0.5000 |
| `llama3.2:1b-instruct-q5_K_M` | 48/50 | 27/50 | 25/50 | 2 | 0 | 0.5000 |
| `llama3.2:3b-instruct-q5_K_M` | 47/50 | 33/50 | 32/50 | 2 | 1 | 1.0000 |
| `qwen2.5-coder:1.5b` | 48/50 | 33/50 | 33/50 | 1 | 1 | 1.0000 |

The Windows `llama3.2:3b-instruct-q5_K_M` mean latency (7.35 s) is driven by a single stall:
task 61 took 216.98 s. Its median (2.36 s) is in line with Fedora.

### Figures

![MBPP pass@1 by quantization level](derived/fig_bitwidth.png)

![Accuracy vs latency and peak RSS: Qwen2.5-Coder 1.5B vs Llama 3.2 3B](derived/fig_tradeoff.png)

### Key Takeaways

With 50 tasks, one task is 2 percentage points and a 95% interval on a single pass@1 is
roughly ±13 points, so differences of a few tasks should be read as trends, not proof.

| Comparison | Only A passed | Only B passed | Discordant | p (two-sided) |
| :--- | ---: | ---: | ---: | ---: |
| 1B Q4_0 (A) vs 1B Q8_0 (B) | 2 | 9 | 11 | 0.0654 |
| 1B Q4_0 (A) vs 1B Q4_K_M (B) | 3 | 4 | 7 | 1.0000 |
| Qwen 1.5B Q4_K_M (A) vs Llama 3B Q5_K_M (B) | 7 | 7 | 14 | 1.0000 |

1. **Lower-bit quantization costs the 1B model accuracy, but the evidence is weak.**
   Llama 3.2 1B goes from 58% (Q8_0) to 54% (Q5_K_M and Q6_K) to 46% (Q4_K_M) and 44% (Q4_0).
   The Q4_0 vs Q8_0 gap (22 vs 29 passes) has p = 0.065 (exact McNemar), just above the usual
   0.05 threshold; Q4_0 vs Q4_K_M is indistinguishable (p = 1.0). In exchange, 1B Q4_K_M
   generates 1.87× faster than Q8_0 (61.18 vs 32.65 tok/s) with 17.5% lower peak RSS
   (1.89 vs 2.29 GiB). One Q4_0 task hit the 5 s sandbox timeout.
2. **For the 3B model, 5-bit was as accurate as 8-bit and much cheaper.**
   Llama 3.2 3B Q5_K_M scored 66% vs 62% for Q8_0 (2 tasks apart, within noise), while
   using 33.5% less peak RSS (4.14 vs 6.23 GiB), generating 30.5% faster (20.73 vs
   15.88 tok/s) and cutting mean latency by 21.6% (3.48 vs 4.44 s). All four 3B levels fall
   between 62% and 66%.
3. **A small code-specialised model matched the larger general model.**
   Qwen2.5-Coder 1.5B Q4_K_M scored 66%, the same as the best Llama 3B condition (Q5_K_M);
   the two disagree on 14 tasks, split 7/7 (p = 1.0). Qwen used 52.4% less peak RSS (1.97 vs
   4.14 GiB), generated 2.17× faster (45.04 vs 20.73 tok/s) and had 60.1% lower mean latency
   (1.39 vs 3.48 s). Against Llama 3B Q8_0 (62%) the savings are 68.4% RSS and 2.84× speed.
   Qwen2.5-Coder 1.5B Q8_0 had the highest pass@1 of all conditions (70%).
4. **Results repeated across operating systems.** On Windows, each repeated model agreed with
   its Fedora run on 47 or 48 of 50 tasks, and pass@1 moved by at most 2 tasks.

---

## Sandbox Safety Model

Benchmarking code-generating LLMs presents inherent security risks when executing untrusted generated code. e1 implements a defense-in-depth sandbox:

1. **AST Extraction & Validation:** Python code blocks are extracted and parsed via the Python `ast` module prior to execution to detect syntax errors before spawning processes.
2. **Isolated Subprocess Isolation:** Each test case runs in a detached child subprocess with its own clean scope.
3. **Strict Timeouts & Watchdogs:** Every task execution is governed by a hard watchdog timer (default: 5 seconds) to prevent infinite loops, recursion depth explosions, or hanging subprocesses.
4. **Namespace Confinement:** Test harnesses wrap the model's generated function within a dedicated execution namespace and evaluate standard unit test assertions without granting filesystem write permissions.