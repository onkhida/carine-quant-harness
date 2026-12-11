# e1: Hardware-Aware LLM Quantization Benchmarking Suite

[![Python 3.14+](https://img.shields.io/badge/python-3.14+-blue.svg)](https://www.python.org/downloads/)
[![Package Manager: uv](https://img.shields.io/badge/managed%20by-uv-purple.svg)](https://github.com/astral-sh/uv)
[![Inference Engine: Ollama](https://img.shields.io/badge/engine-Ollama-black.svg)](https://ollama.ai)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**e1** is the benchmarking harness for the CaRINE research project (Ashesi University, SOAN328). It measures how post-training quantization of small language models (1B to 3B parameters), served locally by [Ollama](https://ollama.com), trades code-generation accuracy against speed and memory on a consumer laptop.

For each model it records, from the same run: **MBPP pass@1** (does the generated Python function pass the task's unit tests), **generation and prompt-processing speed** (tokens/s, from Ollama's own timers), **latency** per request, and **peak resident memory (RSS)** of the Ollama processes.

The reported results were measured on one machine only: a Lenovo ThinkPad P14s Gen 7 AMD (AMD Ryzen AI 7 PRO 450, 32 GB DDR5-5600) running Ollama on the CPU, under Fedora Linux and Windows 11 Pro. The code is not tied to that machine, but other hardware (Apple Silicon, discrete GPUs) has not been tested.

---

## Table of Contents

- [What Is Measured](#what-is-measured)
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
- [Sandbox: What It Does and Does Not Do](#sandbox-what-it-does-and-does-not-do)
- [License & Citation](#license--citation)

---

## What Is Measured

1. **Functional correctness (MBPP pass@1).**
   - The first 50 tasks of the **MBPP** (Mostly Basic Python Problems) `sanitized` test split.
   - The prompt names the function the tests expect. The first Python code block in the reply is extracted and run together with the task's `assert` statements in a separate Python process with a 5-second timeout (see [Sandbox](#sandbox-what-it-does-and-does-not-do)).
   - A task passes only if every assertion passes. Decoding is greedy (temperature 0), with at most 256 generated tokens.
   - `e1 analyze` can afterwards sort failures into *syntax/formatting*, *logical/algorithmic* and *timeout* by re-running the saved code. These categories are not part of the reported results.

2. **Speed and latency.** Generation speed (`eval_count / eval_duration`), prompt-processing speed (`prompt_eval_count / prompt_eval_duration`) and total request time (`total_duration`) are taken from Ollama's own response fields for every task.

3. **Memory (peak RSS).** After each generation request returns, `psutil` reads the resident memory of the processes that look like Ollama (`e1.telemetry.get_ollama_rss_gib`). This is **one sample per task**, not continuous monitoring, and peak RSS is the largest of the 50 samples. See [`results/README.md`](results/README.md) for the limitations of this measurement.

**Perplexity was planned but not run.** `src/e1/perplexity.py` contains a WikiText-2 sliding-window perplexity function for Hugging Face models, but it is not wired into the CLI and no perplexity numbers are part of the reported results.

---

## Key Features

- **YAML configuration** (`config.yaml`) with built-in defaults and command-line overrides for models, sample count, output folder and timeout.
- **Setup wizard (`e1 init`):** detects CPU cores and RAM, lists the models installed in Ollama, and writes a `config.yaml`.
- **Timestamped outputs:** every run writes new CSV files whose names include the date and time, so earlier results are not overwritten.
- **Offline-first dataset loading:** MBPP is read from the local Hugging Face cache; if it is not cached yet, it is downloaded once.
- **Model unloading between conditions:** each model is unloaded through the Ollama API (`keep_alive: 0`) after its 50 tasks, so the next condition starts from a clean memory state. A short warm-up request is sent before the first task of each model.
- **Any Ollama tag:** quantization levels are simply different Ollama tags (for example `Q4_0`, `Q4_K_M`, `Q5_K_M`, `Q6_K`, `Q8_0`).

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

`e1 init` detects your CPU and memory, lists the models already installed in Ollama, asks which
models and how many tasks to use, and writes a `config.yaml`:

```bash
uv run e1 init                                          # interactive
uv run e1 init --non-interactive --output config.yaml   # no questions; uses detected values
```

In non-interactive mode it picks the first four installed Ollama models (or four default tags
if none are installed) and 50 tasks. The "hardware profile" it records (`edge_apu`,
`apple_silicon`, ...) is a label only; it does not change how the benchmark runs. `config.yaml`
is machine-specific and is ignored by git.

---

## Configuration Schema (`config.yaml`)

This is the unedited output of `uv run e1 init --non-interactive` on the study laptop under
Windows (the detected memory and the model list depend on the machine; Windows reports
29.66 GiB of the 32 GB as usable):

```yaml
version: '1.0'
hardware:
  profile: edge_apu
  detected_cores: 8
  detected_threads: 16
  total_memory_gib: 29.66
  memory_guard_threshold_gib: 3.0
engine:
  provider: ollama
  base_url: http://localhost:11434
  request_timeout_sec: 240
  warm_up_mitigation: true
  unload_after_eval: true
benchmarks:
  mbpp:
    enabled: true
    split: sanitized
    sample_count: 50
    timeout_per_task_sec: 5
  humaneval:
    enabled: false
    split: test
    sample_count: 50
    timeout_per_task_sec: 5
  gsm8k:
    enabled: false
    split: test
    sample_count: 50
    timeout_per_task_sec: 10
models:
- tag: llama3.2:1b
  temperature: 0.0
  max_tokens: 256
- tag: qwen2.5-coder:1.5b
  temperature: 0.0
  max_tokens: 256
- tag: llama3.2:3b-instruct-q5_K_M
  temperature: 0.0
  max_tokens: 256
- tag: llama3.2:1b-instruct-q5_K_M
  temperature: 0.0
  max_tokens: 256
execution:
  results_dir: results
  auto_analyze_failures: true
  save_task_level_csv: true
  save_summary_markdown: true
```

What the harness actually reads from this file:

| Key | Used? | Notes |
| :--- | :--- | :--- |
| `engine.base_url` | yes | Where Ollama is listening |
| `engine.warm_up_mitigation` | yes | Send one short request before the first task of each model |
| `engine.unload_after_eval` | yes | Unload each model after its tasks (`--no-unload` turns it off) |
| `benchmarks.mbpp.sample_count` | yes | Tasks per model (`--samples` overrides) |
| `benchmarks.mbpp.timeout_per_task_sec` | yes | Sandbox timeout (`--timeout` overrides) |
| `models[].tag` | yes | Ollama tags to benchmark, in order (`--models` overrides) |
| `execution.results_dir` | yes | Output folder (`--output-dir` overrides) |
| `execution.auto_analyze_failures` | yes | Run `e1 analyze` at the end (`--no-analyze` turns it off) |
| `execution.save_task_level_csv` | yes | Write the per-task CSV |
| `models[].temperature`, `models[].max_tokens` | **no** | The evaluator always uses temperature 0.0 and 256 tokens |
| `engine.request_timeout_sec` | **no** | The HTTP timeout is fixed at 240 s in `OllamaClient.generate` |
| `benchmarks.mbpp.split` | **no** | Always the `sanitized` configuration, `test` split |
| `benchmarks.humaneval`, `benchmarks.gsm8k` | **no** | Placeholders; these benchmarks are not implemented |
| `hardware.*`, `execution.save_summary_markdown`, `engine.provider` | **no** | Recorded for information only |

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

## Sandbox: What It Does and Does Not Do

> **Warning:** model-generated code runs on your computer **with your user account's
> permissions**. It can read and write your files and use the network. Only run benchmarks on a
> machine and account you are comfortable exposing to that risk, ideally a disposable VM or
> container.

What `e1.sandbox.sandbox_execute_code` actually does:

1. Builds one script: the task's test imports, the extracted model code, the task's `assert`
   lines, then `print('PASS_ALL')`.
2. Runs it with the same Python interpreter in a **separate process**
   (`subprocess.run([sys.executable, "-c", script])`), so a crash or exception cannot take down
   the harness.
3. Kills it after **5 seconds** (configurable), which catches infinite loops.
4. Counts the task as passed only if the process exits with code 0 and printed `PASS_ALL`.

It does **not** restrict file system access, network access, memory use or child processes.
There is no container, chroot or permission drop. `e1 analyze` re-runs saved generated code in
the same way.
