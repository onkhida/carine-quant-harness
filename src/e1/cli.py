"""Command line interface for CaRINE MBPP benchmarking sweeps, setup wizard, and diagnostics."""

import argparse
import os
import sys
import time
from pathlib import Path
from typing import List, Optional
import pandas as pd

from e1.analysis import run_failure_mode_analysis
from e1.config import AppConfig, ModelSpec, load_config
from e1.evaluator import evaluate_mbpp_model, load_mbpp_dataset
from e1.ollama_client import OllamaClient
from e1.telemetry import detect_host_environment
from e1.wizard import run_wizard


def sanitize_filename(name: str) -> str:
    """Replaces unsafe characters in model name for filenames."""
    return name.replace(":", "_").replace("/", "_").replace(".", "_")


def run_sweep(
    models: Optional[List[str]] = None,
    num_samples: Optional[int] = None,
    output_dir: Optional[str] = None,
    timeout_sec: Optional[int] = None,
    unload_after_eval: Optional[bool] = None,
    config: Optional[AppConfig] = None,
    auto_analyze: bool = True,
) -> pd.DataFrame:
    """Executes benchmark sweep across specified models and saves CSV outputs."""
    if config is None:
        config = load_config()

    # Apply parameter overrides over config
    target_models = models or [m.tag for m in config.models]
    samples = num_samples or config.benchmarks.mbpp.sample_count
    out_dir = output_dir or config.execution.results_dir
    timeout = timeout_sec or config.benchmarks.mbpp.timeout_per_task_sec
    do_unload = (
        unload_after_eval
        if unload_after_eval is not None
        else config.engine.unload_after_eval
    )

    os.makedirs(out_dir, exist_ok=True)
    hw = detect_host_environment()

    print("=" * 72)
    print("CaRINE BENCHMARK: QUANTIZATION HARDWARE & REASONING SWEEP")
    print(f"Host Profile   : {config.hardware.profile.upper()} ({hw['physical_cores']}C/{hw['logical_cores']}T, {hw['total_memory_gib']} GiB RAM)")
    print(f"Models to Test : {target_models}")
    print(f"Task Count     : {samples} MBPP tasks per condition")
    print(f"Execution Guard: {timeout}s timeout")
    print(f"Destination    : {out_dir}")
    print("=" * 72)

    client = OllamaClient(base_url=config.engine.base_url)
    available_models = client.list_models()
    print(f"[*] Detected local Ollama models: {available_models}")

    # Load dataset once
    print("[*] Loading MBPP (sanitized, test split)...")
    dataset = load_mbpp_dataset()
    print(f"[✓] Dataset loaded with {len(dataset)} total tasks.")

    all_summaries = []

    for model_name in target_models:
        slug = sanitize_filename(model_name)
        timestamp = time.strftime("%Y%m%d_%H%M%S")

        df_tasks, summary = evaluate_mbpp_model(
            model_name=model_name,
            dataset=dataset,
            num_samples=samples,
            client=client,
            timeout_sec=timeout,
            warm_up_mitigation=config.engine.warm_up_mitigation,
            unload_after_eval=do_unload,
            verbose=True,
        )

        # Save per-task detailed results
        if config.execution.save_task_level_csv:
            task_csv_path = os.path.join(out_dir, f"mbpp_tasks_{slug}_{samples}tasks_{timestamp}.csv")
            df_tasks.to_csv(task_csv_path, index=False)
            print(f"    [+] Saved task metrics: {task_csv_path}")

        all_summaries.append(summary)

    # Save aggregate summary
    df_summary = pd.DataFrame(all_summaries)
    summary_csv_path = os.path.join(out_dir, f"mbpp_summary_{samples}tasks_{time.strftime('%Y%m%d_%H%M%S')}.csv")
    df_summary.to_csv(summary_csv_path, index=False)

    print("\n" + "=" * 72)
    print("FINAL BENCHMARK SUMMARY")
    print("=" * 72)
    print(df_summary.to_markdown(index=False))
    print(f"\n[✓] Summary saved to: {summary_csv_path}")

    # Optional failure analysis
    if auto_analyze and config.execution.auto_analyze_failures:
        print("\n[*] Running automated failure mode classification across output directory...")
        run_failure_mode_analysis(results_dir=out_dir, dataset=dataset, verbose=True)

    return df_summary


def handle_probe():
    """Prints diagnostic inspection of host hardware and Ollama status."""
    print("=" * 72)
    print("CaRINE HOST DIAGNOSTIC PROBE")
    print("=" * 72)
    hw = detect_host_environment()
    for k, v in hw.items():
        print(f"  • {k:<25}: {v}")

    print("\n[*] Probing Ollama Engine...")
    client = OllamaClient()
    models = client.list_models()
    if models:
        print(f"  [✓] Connected. {len(models)} local model(s) available: {models}")
    else:
        print("  [!] Could not connect to Ollama daemon on http://localhost:11434")
    print("=" * 72)


def main():
    parser = argparse.ArgumentParser(
        description="CaRINE Quantization Benchmark CLI for Ollama on MBPP"
    )
    # Global flags
    parser.add_argument("--wizard", action="store_true", help="Launch interactive configuration wizard")
    parser.add_argument("--probe", action="store_true", help="Probe host hardware and Ollama daemon status")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml configuration file")

    subparsers = parser.add_subparsers(dest="command", help="Subcommand to execute")

    # Subcommand: init
    init_parser = subparsers.add_parser("init", help="Run interactive setup wizard to generate config.yaml")
    init_parser.add_argument("--output", type=str, default="config.yaml", help="Output destination for config.yaml")
    init_parser.add_argument("--non-interactive", action="store_true", help="Bootstrap config with detected hardware without prompting")

    # Subcommand: run
    run_parser = subparsers.add_parser("run", help="Execute quantization benchmark sweep")
    run_parser.add_argument("--models", nargs="+", default=None, help="Override models to benchmark")
    run_parser.add_argument("--samples", type=int, default=None, help="Override number of tasks per model")
    run_parser.add_argument("--output-dir", type=str, default=None, help="Override results destination directory")
    run_parser.add_argument("--timeout", type=int, default=None, help="Override subprocess execution timeout in seconds")
    run_parser.add_argument("--no-unload", action="store_true", help="Do not unload model after each benchmark run")
    run_parser.add_argument("--no-analyze", action="store_true", help="Skip automated failure mode classification")

    # Subcommand: analyze
    analyze_parser = subparsers.add_parser("analyze", help="Run failure mode categorization on results directory")
    analyze_parser.add_argument("--results-dir", type=str, default="results", help="Directory containing task CSVs")

    # Backward compatibility options on root parser for direct flags (e.g. e1 --models ...)
    parser.add_argument("--models", nargs="+", default=None, help="Models to benchmark")
    parser.add_argument("--samples", type=int, default=None, help="Number of tasks per model")
    parser.add_argument("--output-dir", type=str, default=None, help="Results output directory")
    parser.add_argument("--timeout", type=int, default=None, help="Subprocess timeout in seconds")
    parser.add_argument("--no-unload", action="store_true", help="Do not unload model after benchmark")
    parser.add_argument("--no-analyze", action="store_true", help="Skip failure classification")

    args = parser.parse_args()

    # Route 1: Probe
    if args.probe:
        handle_probe()
        return

    # Route 2: Wizard / Init
    if args.wizard or args.command == "init":
        out = getattr(args, "output", "config.yaml") if hasattr(args, "output") else "config.yaml"
        non_interactive = getattr(args, "non_interactive", False)
        run_wizard(output_path=out, non_interactive=non_interactive)
        return

    # Route 3: Failure Analysis
    if args.command == "analyze":
        r_dir = getattr(args, "results_dir", "results")
        run_failure_mode_analysis(results_dir=r_dir, verbose=True)
        return

    # Route 4: Run sweep
    # Check if config.yaml exists; if not and interactive, offer wizard
    cfg_file = Path(args.config) if args.config else Path("config.yaml")
    if not cfg_file.is_file() and not args.models and sys.stdin.isatty():
        print(f"[*] No configuration found at '{cfg_file}'. Launching Setup Wizard...")
        config = run_wizard(output_path=str(cfg_file))
    else:
        config = load_config(args.config)

    # Determine overrides from args or run subcommand args
    models = args.models
    samples = args.samples
    out_dir = args.output_dir
    timeout = args.timeout
    no_unload = args.no_unload
    no_analyze = args.no_analyze

    run_sweep(
        models=models,
        num_samples=samples,
        output_dir=out_dir,
        timeout_sec=timeout,
        unload_after_eval=not no_unload if no_unload else None,
        config=config,
        auto_analyze=not no_analyze,
    )


if __name__ == "__main__":
    main()
