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
- [Reproducing the Results](#reproducing-the-results)
- [Interactive Setup Wizard](#interactive-setup-wizard)
- [Configuration Schema (`config.yaml`)](#configuration-schema-configyaml)
- [CLI Reference](#cli-reference)
  - [Hardware Diagnostic Probe (`e1 --probe`)](#1-hardware-diagnostic-probe)
  - [Setup Wizard (`e1 init`)](#2-setup-wizard)
  - [Benchmark Run (`e1 run`)](#3-benchmark-run)
  - [Failure Categorisation (`e1 analyze`)](#4-failure-categorisation)
- [Benchmark Results & Empirical Insights](#benchmark-results--empirical-insights)
- [Sandbox: What It Does and Does Not Do](#sandbox-what-it-does-and-does-not-do)
- [Known Limitations & Suggested Fixes (Not Applied)](#known-limitations--suggested-fixes-not-applied)
- [Exploratory Notebook](#exploratory-notebook)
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
├── README.md                   # This file
├── LICENSE                     # MIT licence
├── pyproject.toml              # Package metadata, dependencies, `e1` command entry point
├── uv.lock                     # Exact dependency versions (used by `uv sync`)
├── carine_exploratory_benchmark.ipynb  # Early 5-task prototype notebook (see below); not the source of reported results
├── results/                    # Measured CSVs, Fedora Linux (11 conditions + 1 pilot); do not edit
│   └── README.md               # Provenance, column units and caveats for every CSV
├── results_windows/            # Measured CSVs, Windows 11 Pro repeats (4 conditions); do not edit
├── derived/                    # Tables, statistics and charts generated from the CSVs
├── tests/                      # pytest unit tests for the pure helper functions (`uv run pytest`)
├── scripts/
│   ├── summarize_results.py    # Rebuilds everything in derived/ from the CSVs (no Ollama needed)
│   ├── analyze_failures.py     # Older standalone version of `e1 analyze` (kept for history)
│   └── categorize_failures.py  # Helper for analyze_failures.py (duplicates e1.analysis)
└── src/
    └── e1/                     # The Python package behind the `e1` command
        ├── __init__.py         # Package exports
        ├── __main__.py         # Enables `python -m e1`
        ├── analysis.py         # `e1 analyze`: failure categories by re-running saved code
        ├── cli.py              # Command-line interface (`e1`)
        ├── config.py           # config.yaml schema, loading and saving
        ├── evaluator.py        # MBPP loop: prompt, generate, measure, run tests
        ├── ollama_client.py    # HTTP client for the Ollama API
        ├── perplexity.py       # WikiText-2 perplexity (planned; not used by the CLI)
        ├── prompts.py          # Prompt text, function-name and code extraction
        ├── sandbox.py          # Runs generated code in a subprocess with a timeout
        ├── telemetry.py        # Hardware detection and Ollama RSS sampling
        └── wizard.py           # `e1 init` setup wizard
```

---

## Prerequisites

1. **[uv](https://docs.astral.sh/uv/)**, the Python package manager used by this project:
   ```bash
   # Linux / macOS
   curl -LsSf https://astral.sh/uv/install.sh | sh
   # Windows (PowerShell)
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```
2. **Python 3.14.** uv installs it automatically on `uv sync` (the version is pinned in
   `.python-version`), or explicitly with `uv python install 3.14`.
3. **[Ollama](https://ollama.com/download)**, running in the background. The desktop installers
   start it automatically; on Linux you can also run `ollama serve`.

---

## Installation & Quickstart

```bash
git clone https://github.com/onkhida/carine-quant-harness.git
cd carine-quant-harness
uv sync                  # creates .venv and installs the exact versions in uv.lock
uv run e1 --probe        # shows detected hardware and whether Ollama is reachable
uv run pytest            # unit tests (no Ollama or internet needed)
```

---

## Reproducing the Results

### Regenerate the tables, statistics and charts (no Ollama needed)

Everything in the results section below, in `derived/`, and the statistics quoted in the
report can be rebuilt from the committed CSVs alone:

```bash
uv sync
uv run python scripts/summarize_results.py
```

This reads `results/` and `results_windows/`, checks that every summary CSV agrees with its
per-task CSV, and rewrites `derived/summary.md`, `derived/summary_fedora.csv`,
`derived/summary_windows.csv`, `derived/fig_bitwidth.png` and `derived/fig_tradeoff.png`.

### Re-run the benchmark (requires Ollama)

1. Install the prerequisites above and run `uv sync`.
2. Pull the 11 model tags used in the study (roughly 18 GB of downloads):
   ```bash
   for m in llama3.2:1b-instruct-q4_0 llama3.2:1b-instruct-q4_K_M llama3.2:1b-instruct-q5_K_M llama3.2:1b-instruct-q6_K llama3.2:1b llama3.2:3b llama3.2:3b-instruct-q5_K_M llama3.2:3b-instruct-q6_K llama3.2:3b-instruct-q8_0 qwen2.5-coder:1.5b qwen2.5-coder:1.5b-instruct-q8_0; do ollama pull "$m"; done
   ```
   (On Windows PowerShell, run `ollama pull <tag>` once per tag.) The pilot
   `llama3.2:3b-text-q8_0` is optional.
3. Run 50 tasks per model, writing into a new folder so the original CSVs stay untouched:
   ```bash
   uv run e1 run --samples 50 --output-dir my_results --models \
     llama3.2:1b-instruct-q4_0 llama3.2:1b-instruct-q4_K_M llama3.2:1b-instruct-q5_K_M \
     llama3.2:1b-instruct-q6_K llama3.2:1b \
     llama3.2:3b llama3.2:3b-instruct-q5_K_M llama3.2:3b-instruct-q6_K llama3.2:3b-instruct-q8_0 \
     qwen2.5-coder:1.5b qwen2.5-coder:1.5b-instruct-q8_0
   ```
   To avoid the RSS caveat described in `results/README.md` (the harness's own process being
   counted because its command line contains `llama`), you can instead list the tags under
   `models:` in `config.yaml` (create one with `uv run e1 init`) and run
   `uv run e1 run --samples 50 --output-dir my_results`.
4. Each run writes one `mbpp_tasks_*.csv` per model and one `mbpp_summary_*.csv` into
   `my_results/`. (`scripts/summarize_results.py` only reads the study's own `results/` and
   `results_windows/` folders.)

Things to know:

- **MBPP is downloaded from Hugging Face on the first run** (`google-research-datasets/mbpp`,
  `sanitized`, `test` split), so the first run needs internet access. Later runs use the cache.
- **Decoding is fixed:** temperature 0 and at most 256 generated tokens for every model,
  with Ollama's default context (4096 tokens in the study). These values are set in the code,
  not in `config.yaml`.
- **Expect small differences.** Even with temperature 0, the same model on the same laptop
  agreed on 47 or 48 of 50 tasks between Fedora and Windows. A different Ollama version, model
  build or CPU will change speeds and may change a few pass/fail outcomes.
- **Run on a quiet machine.** Other programs affect tokens/s and latency (see the 217 s stall
  in the Windows data).
- At the end of a run, `e1 analyze` runs automatically and re-executes the saved code (pass
  `--no-analyze` to skip it).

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

Put options **after** the subcommand they belong to (`e1 run --samples 10`). The only options
that go **before** the subcommand are `--config`, `--probe` and `--wizard`.

### 1. Hardware Diagnostic Probe
```bash
uv run e1 --probe
```

### 2. Setup Wizard
```bash
uv run e1 init [--output PATH] [--non-interactive]
```

### 3. Benchmark Run
```bash
uv run e1 run                                   # everything from config.yaml (or built-in defaults)

# One model, 10 tasks, into a separate folder:
uv run e1 run --models llama3.2:1b --samples 10 --output-dir test_results

# A specific config file and a 10 s sandbox timeout (--config goes before `run`):
uv run e1 --config my_config.yaml run --timeout 10
```

Options for `run`: `--models TAG [TAG ...]`, `--samples N`, `--output-dir DIR`,
`--timeout SECONDS`, `--no-unload`, `--no-analyze`.

> **Known quirk:** the same options are also accepted before the subcommand
> (`e1 --samples 10 run`), but there they are silently replaced by the subcommand's defaults and
> have no effect. Always use the `e1 run --samples 10` form.

### 4. Failure Categorisation
```bash
uv run e1 analyze [--results-dir PATH]
```

Sorts every failed task in the folder's `mbpp_tasks_*.csv` files into *syntax/formatting*,
*logical/algorithmic* or *timeout* and prints a table. It needs the MBPP dataset (downloaded on
first use) and **re-runs the saved model code** to inspect the error, with the same sandbox
caveats as the benchmark. `scripts/analyze_failures.py` and `scripts/categorize_failures.py`
are an earlier standalone version of the same analysis, kept for history; use `e1 analyze`.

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

---

## Known Limitations & Suggested Fixes (Not Applied)

The items below were found while preparing this repository for submission. **None of them has
been changed in the code**, because changing them would change how future measurements are
taken and make new runs incomparable with the reported ones. They are listed so a follow-up
study can fix them deliberately.

1. **RSS may include non-Ollama processes.** `telemetry.get_ollama_processes()` sums every
   process whose name *or command line* contains `llama` or `ollama`. When the harness is
   started as `uv run e1 run --models llama3.2:...`, its own Python process (which has PyTorch
   loaded) matches too, so its memory may be added to *Peak RSS*. It is not recorded which runs
   were started this way, so the inflation is *possible*, not confirmed.
   *Suggested fix:* match only Ollama executables by process name (`ollama`, `ollama.exe`,
   `ollama_llama_server`, `llama-server`), always exclude `os.getpid()` and its parent
   processes, and save the matched PIDs and names with each sample.
2. **RSS is sampled once per task, after generation.** *Suggested fix:* sample in a background
   thread every ~100 ms during each request and record the true maximum.
3. **Options placed before the subcommand are ignored.** `e1 --samples 10 run` silently runs
   with the default sample count, because the `run` subcommand's defaults (`None`) overwrite the
   root values. *Suggested fix:* remove the duplicate root-level options, or give the subcommand
   options `default=argparse.SUPPRESS`.
4. **Several `config.yaml` settings are not used:** per-model `temperature` and `max_tokens`
   (the evaluator always uses 0.0 and 256), `engine.request_timeout_sec` (fixed at 240 s),
   `benchmarks.mbpp.split`, and the HumanEval/GSM8K placeholders. *Suggested fix:* pass
   `ModelSpec.temperature`/`max_tokens` and the timeout through `run_sweep` to
   `evaluate_mbpp_model` and `OllamaClient.generate`, and reject unknown keys with a warning.
5. **Run metadata is not recorded.** The Ollama version, model digests, OS, CPU, harness git
   commit and MBPP dataset revision were not saved with the results. *Suggested fix:* write a
   `run_metadata.json` next to each summary CSV using Ollama's `/api/version` and `/api/tags`
   (which includes the digest), `platform`, `git rev-parse HEAD`, and pin the dataset revision
   in `load_dataset(..., revision=...)`.
6. **Truncated replies keep their opening code fence.** If a reply hits the 256-token limit
   before its closing ```` ``` ````, `extract_python_code` falls back to the prose filter and
   keeps the ```` ```python ```` line, which is a syntax error. This happened in 3 measured
   tasks (Fedora `llama3.2:1b-instruct-q4_0`: 1; `qwen2.5-coder:1.5b` on Fedora: 1 and on
   Windows: 1), all scored as failures; the replies were cut off mid-answer and would likely have
   failed anyway. *Suggested fix:* also strip an unclosed leading fence.
7. **Function-name extraction with wrapper calls.** For assertions such as
   `assert set(f(x)) == ...`, `extract_target_function_name` returns `set` instead of `f`. None
   of the 50 tasks used is affected (all 50 extracted names are correct); later MBPP tasks are.
   A strict `xfail` test documents it. *Suggested fix:* skip known built-ins and descend into
   the wrapper's arguments.
8. **The sandbox is not isolated** (see above). *Suggested fix:* run each test in a throwaway
   container or under a separate low-privilege user, with a temporary working directory, no
   network, and a memory limit; at minimum use `python -I` and `cwd=tempfile.mkdtemp()`.
9. **Heavy dependencies load on every command.** `e1/__init__.py` imports
   `e1.perplexity`, which imports PyTorch, so even `e1 --help` loads it, and torch,
   transformers, notebook, ipykernel, seaborn and matplotlib are all required installs.
   *Suggested fix:* import `evaluate_wikitext_perplexity` lazily and move those packages to
   optional extras (`[project.optional-dependencies] perplexity = [...]`, `notebook = [...]`).
   The trade-off: a much smaller and faster default install, but `uv sync --extra notebook` is
   then needed for the notebook and charts.
10. **Throughput is a mean of per-task rates.** Short replies weigh as much as long ones.
    *Suggested fix:* also report total tokens divided by total generation time.
11. **Duplicate analysis scripts.** `scripts/analyze_failures.py` and
    `scripts/categorize_failures.py` duplicate `e1 analyze` / `e1.analysis` and can be removed
    once nobody depends on them.

---

## Exploratory Notebook

`carine_exploratory_benchmark.ipynb` is the early prototype written before the `e1` package. It
ran a **5-task** demo on two models with a shorter prompt and a simpler memory measurement, and
includes a draft perplexity cell that was never used. Its saved outputs (including one failed
request for a model that was not yet installed) are kept as a record of that exploration. **None
of the reported results come from the notebook**; they all come from `e1 run` and the CSVs in
`results/` and `results_windows/`.

---

## License & Citation

Released under the [MIT License](LICENSE). Copyright (c) 2026 Daniel Eta.

If you use this harness or its data, please cite it as:

> Eta, D. (2026). *e1: a harness for measuring quantization trade-offs of small language models
> on a CPU-only laptop* (CaRINE project, SOAN328, Ashesi University). Software and data.
