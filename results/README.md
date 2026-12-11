# Results provenance

The CSV files in `results/` (Fedora Linux) and `results_windows/` (Windows 11 Pro) are the
**measured ground truth** of this study. They are committed exactly as the harness wrote them
and must not be edited, regenerated or renamed. Everything else (README tables, statistics,
charts in `derived/`) is derived from them by `scripts/summarize_results.py`.

## Test machine and setup

| Item | Value |
| :--- | :--- |
| Laptop | Lenovo ThinkPad P14s Gen 7 AMD |
| CPU | AMD Ryzen AI 7 PRO 450, 8 cores / 16 threads |
| Memory | 32 GB DDR5-5600 |
| GPU | Radeon 860M integrated GPU, **not used**: Ollama ran 100% on CPU |
| Inference engine | Ollama, default context length 4096 |
| Operating systems | Fedora Linux (2, 10 and 15 Nov 2026, `results/`); Windows 11 Pro (24 Nov 2026, `results_windows/`) |
| Benchmark | MBPP, `sanitized` configuration, `test` split, first 50 tasks (task IDs 11 to 102) |
| Decoding | temperature 0.0, at most 256 generated tokens (`num_predict`), one sample per task (pass@1) |
| Sandbox timeout | 5 s per task |

## File inventory

Timestamps in file names (`YYYYMMDD_HHMMSS`) are the local time at which the file was written,
i.e. when that model's 50 tasks had finished. Quantization for the untagged default Ollama
tags is: `llama3.2:1b` = Q8_0, `llama3.2:3b` = Q4_K_M, `qwen2.5-coder:1.5b` = Q4_K_M.

### Fedora Linux (`results/`)

| Date | File | Model tag | Model | Quant |
| :--- | :--- | :--- | :--- | :--- |
| 2 Nov 2026 | `mbpp_tasks_llama3_2_3b-text-q8_0_50tasks_20261102_083536.csv` | `llama3.2:3b-text-q8_0` | Llama 3.2 3B **base (pilot)** | Q8_0 |
| 2 Nov 2026 | `mbpp_tasks_llama3_2_3b_50tasks_20261102_085049.csv` | `llama3.2:3b` | Llama 3.2 3B instruct | Q4_K_M |
| 2 Nov 2026 | `mbpp_tasks_llama3_2_1b_50tasks_20261102_085337.csv` | `llama3.2:1b` | Llama 3.2 1B instruct | Q8_0 |
| 2 Nov 2026 | `mbpp_summary_50tasks_20261102_085454.csv` | (summary of the three above) | | |
| 10 Nov 2026 | `mbpp_tasks_llama3_2_3b-instruct-q8_0_50tasks_20261110_091136.csv` | `llama3.2:3b-instruct-q8_0` | Llama 3.2 3B instruct | Q8_0 |
| 10 Nov 2026 | `mbpp_tasks_llama3_2_1b-instruct-q4_K_M_50tasks_20261110_091529.csv` | `llama3.2:1b-instruct-q4_K_M` | Llama 3.2 1B instruct | Q4_K_M |
| 10 Nov 2026 | `mbpp_tasks_llama3_2_1b-instruct-q4_0_50tasks_20261110_091626.csv` | `llama3.2:1b-instruct-q4_0` | Llama 3.2 1B instruct | Q4_0 |
| 10 Nov 2026 | `mbpp_summary_50tasks_20261110_091747.csv` | (summary of the three above) | | |
| 15 Nov 2026 | `mbpp_tasks_llama3_2_1b-instruct-q5_K_M_50tasks_20261115_075207.csv` | `llama3.2:1b-instruct-q5_K_M` | Llama 3.2 1B instruct | Q5_K_M |
| 15 Nov 2026 | `mbpp_tasks_llama3_2_1b-instruct-q6_K_50tasks_20261115_075309.csv` | `llama3.2:1b-instruct-q6_K` | Llama 3.2 1B instruct | Q6_K |
| 15 Nov 2026 | `mbpp_tasks_llama3_2_3b-instruct-q5_K_M_50tasks_20261115_075412.csv` | `llama3.2:3b-instruct-q5_K_M` | Llama 3.2 3B instruct | Q5_K_M |
| 15 Nov 2026 | `mbpp_tasks_llama3_2_3b-instruct-q6_K_50tasks_20261115_075714.csv` | `llama3.2:3b-instruct-q6_K` | Llama 3.2 3B instruct | Q6_K |
| 15 Nov 2026 | `mbpp_tasks_qwen2_5-coder_1_5b_50tasks_20261115_080015.csv` | `qwen2.5-coder:1.5b` | Qwen2.5-Coder 1.5B instruct | Q4_K_M |
| 15 Nov 2026 | `mbpp_tasks_qwen2_5-coder_1_5b-instruct-q8_0_50tasks_20261115_080131.csv` | `qwen2.5-coder:1.5b-instruct-q8_0` | Qwen2.5-Coder 1.5B instruct | Q8_0 |
| 15 Nov 2026 | `mbpp_summary_50tasks_20261115_080335.csv` | (summary of the six above) | | |

Together these are the **11 instruct conditions** of the study (Llama 3.2 1B at Q4_0, Q4_K_M,
Q5_K_M, Q6_K, Q8_0; Llama 3.2 3B at Q4_K_M, Q5_K_M, Q6_K, Q8_0; Qwen2.5-Coder 1.5B at Q4_K_M,
Q8_0) plus one **pilot**: `llama3.2:3b-text-q8_0` is a base (non-instruct) model run on 2 Nov as
an early sanity check. It scored 0/50 because it does not follow the instruction format, and it
is not one of the 11 conditions.

### Windows 11 Pro (`results_windows/`), repeat runs

| Date | File | Model tag | Quant |
| :--- | :--- | :--- | :--- |
| 24 Nov 2026 | `mbpp_tasks_llama3_2_1b-instruct-q4_K_M_50tasks_20261124_105507.csv` | `llama3.2:1b-instruct-q4_K_M` | Q4_K_M |
| 24 Nov 2026 | `mbpp_tasks_llama3_2_1b-instruct-q5_K_M_50tasks_20261124_105803.csv` | `llama3.2:1b-instruct-q5_K_M` | Q5_K_M |
| 24 Nov 2026 | `mbpp_tasks_llama3_2_3b-instruct-q5_K_M_50tasks_20261124_110054.csv` | `llama3.2:3b-instruct-q5_K_M` | Q5_K_M |
| 24 Nov 2026 | `mbpp_tasks_qwen2_5-coder_1_5b_50tasks_20261124_110904.csv` | `qwen2.5-coder:1.5b` | Q4_K_M |
| 24 Nov 2026 | `mbpp_summary_50tasks_20261124_111231.csv` | (summary of the four above) | |

These repeat four of the Fedora conditions on the same laptop under Windows.

## Column reference

### Per-task files (`mbpp_tasks_*.csv`), one row per MBPP task

| Column | Meaning | Unit |
| :--- | :--- | :--- |
| `model` | Ollama model tag | |
| `task_index` | Position of the task in the evaluated slice (0 to 49) | |
| `task_id` | MBPP task ID (11 to 102) | |
| `function_name` | Function name the prompt asked for, taken from the task's test assertions (`unknown` if none found) | |
| `status` | `PASS`, `FAIL (Assertion/Syntax)` (any non-zero exit: wrong answer, exception or syntax error), `TIMEOUT (Loop Guard)` (exceeded 5 s) | |
| `passed` | 1 if `status` is `PASS`, else 0 | 0/1 |
| `eval_rate_tok_sec` | Generation speed: `eval_count / eval_duration_sec` | tokens/s |
| `eval_count` | Number of tokens generated (capped at 256) | tokens |
| `eval_duration_sec` | Time Ollama spent generating tokens | seconds |
| `prompt_eval_rate_tok_sec` | Prompt processing speed: `prompt_eval_count / prompt_eval_duration_sec` | tokens/s |
| `prompt_eval_count` | Number of prompt tokens processed | tokens |
| `prompt_eval_duration_sec` | Time Ollama spent processing the prompt | seconds |
| `total_duration_sec` | Ollama's `total_duration` for the request (prompt + generation + any load). Does **not** include running the code in the sandbox | seconds |
| `rss_gib` | Resident memory of the matched Ollama processes, sampled **once, right after** the request returned (see caveats) | GiB (1024³ bytes) |
| `generated_code` | The code extracted from the model's reply, which was executed against the tests | text |

All timing values come from Ollama's own response fields (`eval_duration`, `prompt_eval_duration`,
`total_duration`, reported in nanoseconds and converted to seconds).

### Summary files (`mbpp_summary_*.csv`), one row per model

| Column | How it is computed from the per-task file | Unit |
| :--- | :--- | :--- |
| `Total Tasks` | number of rows (50) | tasks |
| `Passed Tasks` | sum of `passed` | tasks |
| `MBPP pass@1 (%)` | `Passed Tasks / Total Tasks × 100` | % |
| `Gen Throughput (tok/s)` | **mean** of `eval_rate_tok_sec` over the 50 tasks | tokens/s |
| `Prompt Eval Speed (tok/s)` | **mean** of `prompt_eval_rate_tok_sec` | tokens/s |
| `Avg Latency (s)` | **mean** of `total_duration_sec` | seconds |
| `Peak RSS (GiB)` | **maximum** of `rss_gib` over the 50 samples | GiB |

Every summary row has been checked to match its per-task file exactly (to two decimals).

## Known caveats

1. **Peak RSS is a maximum of 50 point samples, not continuous monitoring.** Memory is read
   once after each generation request (`e1.telemetry.get_ollama_rss_gib`), so short spikes
   during generation are not captured.
2. **Peak RSS may include processes other than Ollama.** `get_ollama_processes()` counts every
   process whose name or command line contains `llama` or `ollama`. If a run was launched as
   `uv run e1 run --models llama3.2:...`, the harness's own Python process matches too (its
   command line contains `llama3.2`), and its memory (which includes PyTorch, imported at
   start-up) is added to the figure. It is not recorded which runs were launched this way, so
   this inflation is **possible** for any row, including Qwen rows run in the same command as
   Llama tags. Runs whose model list came from `config.yaml` are not affected this way.
3. **RSS is not directly comparable between Fedora and Windows.** `psutil` reports the
   resident set on Linux and the working set on Windows; the two operating systems account
   for memory-mapped model weights differently.
4. **Means are sensitive to outliers.** In the Windows `llama3.2:3b-instruct-q5_K_M` run,
   task 61 took 216.98 s (76 tokens generated in 216.12 s, about 0.35 tok/s). The stall was
   inside generation, not model loading. It lifts the mean latency to 7.35 s; the median is
   2.36 s, and the mean of the other 49 tasks is 3.08 s. It also slightly lowers that run's
   mean tok/s. The cause is unknown (likely OS scheduling or power management).
5. **Timeouts.** One task hit the 5 s sandbox limit in each of: Fedora
   `llama3.2:1b-instruct-q4_0` (task 100) and Windows `llama3.2:1b-instruct-q5_K_M` (task 71).
6. **Decoding settings are fixed in code.** Every run used temperature 0.0 and at most 256
   tokens, because the evaluator always uses those values. `temperature`/`max_tokens` written
   per model in `config.yaml` are not passed through.
7. **The pilot got shorter prompts.** The `3b-text-q8_0` base model processed 61 to 79 prompt
   tokens per task versus 85 to 103 for the instruct models. The pilot is excluded from all
   comparisons.
8. **One run per condition.** Each condition was run once on Fedora; four were repeated on
   Windows. With temperature 0, Fedora and Windows agreed on 47 to 48 of 50 tasks per model,
   so small pass@1 differences (a few tasks) are within run-to-run noise.
9. **Code version for the 2 Nov runs.** The first git commit is dated 10 Nov 2026, so the
   exact harness code used on 2 Nov is not in the history. The CSV columns are identical to
   later runs.
10. **Dataset version not pinned.** MBPP was loaded from Hugging Face
    (`google-research-datasets/mbpp`, `sanitized`) without recording a revision.

## Ollama version and model digests (not recorded at run time)

The Ollama version and the exact model digests were **not recorded** for any run. If you still
have them (for example from `ollama --version` and `ollama list` on the Fedora install), please
add them here.

The output below was captured **on 11 Dec 2026, on the Windows install, after all runs had
finished**. It is the best available evidence for the Windows runs, but a model may have been
re-pulled since (for example, `llama3.2:1b` shows as modified "7 days ago"), and it says
nothing about the Fedora install.

```
$ ollama --version
ollama version is 0.40.19

$ ollama list
NAME                           ID              SIZE      MODIFIED
llama3.2:1b                    baf6a787fdff    1.3 GB    7 days ago
qwen2.5-coder:1.5b             d7372fd82851    986 MB    2 weeks ago
llama3.2:3b-instruct-q5_K_M    7709c7357e6d    2.3 GB    2 weeks ago
llama3.2:1b-instruct-q5_K_M    3df5a9009be6    911 MB    2 weeks ago
llama3.2:1b-instruct-q4_K_M    22bc6b92eb01    807 MB    2 weeks ago
```
