"""Interactive CLI setup wizard for CaRINE e1 benchmarking harness."""

import sys
from pathlib import Path
from typing import List, Optional

from e1.config import (
    AppConfig,
    BenchmarkCorpusConfig,
    BenchmarksConfig,
    EngineConfig,
    ExecutionConfig,
    HardwareConfig,
    ModelSpec,
    save_config,
)
from e1.ollama_client import OllamaClient
from e1.telemetry import detect_host_environment


def _prompt_choice(prompt: str, options: List[str], default_index: int = 0) -> int:
    """Prompts user to select from a list of options."""
    print(f"\n{prompt}")
    for i, opt in enumerate(options, 1):
        marker = " (Recommended)" if i == default_index + 1 else ""
        print(f"  [{i}] {opt}{marker}")

    while True:
        try:
            choice = input(f"\nSelect an option [default: {default_index + 1}]: ").strip()
            if not choice:
                return default_index
            val = int(choice) - 1
            if 0 <= val < len(options):
                return val
            print(f"Please enter a number between 1 and {len(options)}.")
        except (ValueError, EOFError):
            print("Invalid input. Using default.")
            return default_index


def _prompt_multiselect(
    prompt: str, options: List[str], default_indices: Optional[List[int]] = None
) -> List[int]:
    """Prompts user to select multiple items by comma-separated indices."""
    if default_indices is None:
        default_indices = [0]

    print(f"\n{prompt}")
    for i, opt in enumerate(options, 1):
        marker = " (*)" if (i - 1) in default_indices else ""
        print(f"  [{i}] {opt}{marker}")

    while True:
        try:
            raw = input(
                f"\nEnter selections separated by commas [default: {', '.join(str(x+1) for x in default_indices)}]: "
            ).strip()
            if not raw:
                return default_indices

            selected = []
            for part in raw.split(","):
                val = int(part.strip()) - 1
                if 0 <= val < len(options) and val not in selected:
                    selected.append(val)

            if selected:
                return selected
            print(f"Please enter valid numbers between 1 and {len(options)}.")
        except (ValueError, EOFError):
            print("Invalid input. Using defaults.")
            return default_indices


def _prompt_int(prompt: str, default: int, min_val: int = 1, max_val: int = 1000) -> int:
    """Prompts for an integer within range."""
    while True:
        try:
            raw = input(f"{prompt} [default: {default}]: ").strip()
            if not raw:
                return default
            val = int(raw)
            if min_val <= val <= max_val:
                return val
            print(f"Value must be between {min_val} and {max_val}.")
        except (ValueError, EOFError):
            return default


def run_wizard(output_path: str = "config.yaml", non_interactive: bool = False) -> AppConfig:
    """Executes the interactive or automated configuration wizard."""
    print("=" * 72)
    print("CaRINE BENCHMARK HARNESS: INTERACTIVE SETUP WIZARD")
    print("=" * 72)

    # 1. Hardware Autodetection
    print("\n[*] Probing local host specifications...")
    host = detect_host_environment()
    print(f"    - Operating System : {host['os']} ({host['arch']})")
    print(f"    - Compute Hardware : {host['physical_cores']} Physical Cores / {host['logical_cores']} Threads")
    print(f"    - System Memory    : {host['total_memory_gib']} GiB Total ({host['available_memory_gib']} GiB Available)")
    print(f"    - Accelerator Type : {host['accelerator'].upper()}")
    print(f"    - Inferred Profile : {host['suggested_profile']}")

    # 2. Ollama Daemon Probing
    print("\n[*] Checking local Ollama inference runner...")
    client = OllamaClient()
    available_models = client.list_models()
    if available_models:
        print(f"    [✓] Ollama active at http://localhost:11434 with {len(available_models)} model(s) installed:")
        for m in available_models[:6]:
            print(f"        • {m}")
        if len(available_models) > 6:
            print(f"        ... and {len(available_models) - 6} more.")
    else:
        print("    [!] No active Ollama runner detected or library is empty. Defaulting to standard model recommendations.")

    # Non-interactive / headless fallback
    is_interactive = sys.stdin.isatty() and not non_interactive
    if not is_interactive:
        print("\n[*] Non-interactive environment detected. Bootstrapping with optimal auto-detected profile...")
        target_profile = host["suggested_profile"]
        selected_model_tags = (
            available_models[:4]
            if available_models
            else [
                "llama3.2:1b-instruct-q4_0",
                "llama3.2:1b-instruct-q4_K_M",
                "llama3.2:3b-instruct-q5_K_M",
                "qwen2.5-coder:1.5b",
            ]
        )
        sample_count = 50
    else:
        # Step 3: Hardware Profile Selection
        profiles = [
            "edge_apu (Integrated APU, shared DDR memory bus, aggressive allocator reclaim)",
            "apple_silicon (Apple unified UMA memory with Metal acceleration)",
            "discrete_gpu (Dedicated PCIe VRAM card e.g. NVIDIA RTX/CUDA/ROCm)",
            "cloud_workstation (Multi-socket server / high-capacity host >= 64 GiB)",
        ]
        profile_keys = ["edge_apu", "apple_silicon", "discrete_gpu", "cloud_workstation"]

        default_prof_idx = 0
        if host["suggested_profile"] in profile_keys:
            default_prof_idx = profile_keys.index(host["suggested_profile"])

        prof_choice = _prompt_choice("Step 1: Select Target Hardware Profile", profiles, default_prof_idx)
        target_profile = profile_keys[prof_choice]

        # Step 4: Model Queue Selection
        candidate_pool = list(available_models) if available_models else []
        recommended_defaults = [
            "llama3.2:1b-instruct-q4_0",
            "llama3.2:1b-instruct-q4_K_M",
            "llama3.2:1b-instruct-q5_K_M",
            "llama3.2:3b-instruct-q5_K_M",
            "llama3.2:3b-instruct-q6_K",
            "qwen2.5-coder:1.5b",
            "qwen2.5-coder:1.5b-instruct-q8_0",
        ]
        for rec in recommended_defaults:
            if rec not in candidate_pool:
                candidate_pool.append(rec)

        # Default pre-select top 4
        default_model_indices = list(range(min(4, len(candidate_pool))))
        chosen_indices = _prompt_multiselect(
            "Step 2: Select Model Tiers to Benchmark", candidate_pool, default_model_indices
        )
        selected_model_tags = [candidate_pool[i] for i in chosen_indices]

        # Step 5: Benchmark Corpora Selection
        corpora_options = [
            "MBPP (Mostly Basic Python Problems - Python Code Reasoning Retention)",
            "HumanEval (OpenAI Code Completion & Function Synthesis - Extensibility Hook)",
            "GSM8K (Grade School Math Multi-step Reasoning - Extensibility Hook)",
        ]
        chosen_corpora = _prompt_multiselect(
            "Step 3: Select Benchmark Corpora", corpora_options, [0]
        )
        sample_count = _prompt_int("\nStep 4: Enter default sample count per benchmark", default=50, min_val=1, max_val=500)

    # Build AppConfig object
    hw_config = HardwareConfig(
        profile=target_profile,
        detected_cores=host["physical_cores"],
        detected_threads=host["logical_cores"],
        total_memory_gib=host["total_memory_gib"],
        memory_guard_threshold_gib=3.0 if target_profile == "edge_apu" else 2.0,
    )

    eng_config = EngineConfig(
        provider="ollama",
        base_url="http://localhost:11434",
        request_timeout_sec=240,
        warm_up_mitigation=True,
        unload_after_eval=True,
    )

    bm_config = BenchmarksConfig(
        mbpp=BenchmarkCorpusConfig(
            enabled=True,
            split="sanitized",
            sample_count=sample_count,
            timeout_per_task_sec=5,
        ),
        humaneval=BenchmarkCorpusConfig(
            enabled=False,
            split="test",
            sample_count=sample_count,
            timeout_per_task_sec=5,
        ),
        gsm8k=BenchmarkCorpusConfig(
            enabled=False,
            split="test",
            sample_count=sample_count,
            timeout_per_task_sec=10,
        ),
    )

    models = [ModelSpec(tag=tag, temperature=0.0, max_tokens=256) for tag in selected_model_tags]
    exec_config = ExecutionConfig(
        results_dir="results",
        auto_analyze_failures=True,
        save_task_level_csv=True,
        save_summary_markdown=True,
    )

    config = AppConfig(
        version="1.0",
        hardware=hw_config,
        engine=eng_config,
        benchmarks=bm_config,
        models=models,
        execution=exec_config,
    )

    saved_path = save_config(config, output_path)
    print("\n" + "=" * 72)
    print(f"[✓] Setup Complete! Configuration successfully written to: {saved_path}")
    print("=" * 72)
    print(f"Active Hardware Profile : {config.hardware.profile}")
    print(f"Target Models ({len(config.models)})     : {[m.tag for m in config.models]}")
    print(f"Default Sample Count    : {config.benchmarks.mbpp.sample_count} tasks")
    print("\nYou can now execute the sweep with:")
    print("    uv run e1 run")
    print("=" * 72 + "\n")

    return config
