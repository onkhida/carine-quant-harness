"""System telemetry, hardware autodetection, and resource tracking for LLM processes."""

import os
import platform
from typing import Any, Dict, List, Optional
import psutil


def detect_host_environment() -> Dict[str, Any]:
    """Probes host hardware architecture, OS, memory, and accelerator capabilities."""
    system_os = platform.system()
    machine_arch = platform.machine()
    phys_cores = psutil.cpu_count(logical=False) or 1
    log_cores = psutil.cpu_count(logical=True) or 1
    vm = psutil.virtual_memory()
    total_ram_gib = round(vm.total / (1024 ** 3), 2)
    avail_ram_gib = round(vm.available / (1024 ** 3), 2)

    accelerator = "cpu_apu"
    suggested_profile = "edge_apu"

    # 1. Check for Apple Silicon
    if system_os == "Darwin" and ("arm" in machine_arch.lower() or "aarch" in machine_arch.lower()):
        accelerator = "apple_metal"
        suggested_profile = "apple_silicon"

    # 2. Check for CUDA / ROCm via torch if available
    try:
        import torch
        if torch.cuda.is_available():
            device_name = torch.cuda.get_device_name(0).lower()
            if "radeon" in device_name or "rocm" in device_name:
                accelerator = "rocm"
            else:
                accelerator = "cuda"
            suggested_profile = "discrete_gpu"
    except Exception:
        pass

    # 3. Classify CPU/APU profile based on RAM capacity
    if accelerator == "cpu_apu":
        if total_ram_gib >= 64.0:
            suggested_profile = "cloud_workstation"
        else:
            suggested_profile = "edge_apu"

    return {
        "os": system_os,
        "arch": machine_arch,
        "physical_cores": phys_cores,
        "logical_cores": log_cores,
        "total_memory_gib": total_ram_gib,
        "available_memory_gib": avail_ram_gib,
        "accelerator": accelerator,
        "suggested_profile": suggested_profile,
    }


def get_hardware_info() -> dict:
    """Returns basic host hardware telemetry for backward compatibility."""
    return detect_host_environment()


def get_ollama_processes() -> List[psutil.Process]:
    """Finds all active Ollama daemon, server, and model runner processes."""
    matched = []
    for proc in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            name = (proc.info.get("name") or "").lower()
            cmdline = " ".join(proc.info.get("cmdline") or []).lower()
            if "ollama" in name or "llama" in name or "ollama" in cmdline or "llama" in cmdline:
                matched.append(proc)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return matched


def get_ollama_rss_gib() -> float:
    """
    Captures the aggregate physical resident memory footprint (RSS in GiB)
    of all active Ollama engine runner and daemon processes.
    Falls back to current process RSS if no Ollama process is detected.
    """
    total_rss_bytes = 0
    found_ollama = False

    for proc in get_ollama_processes():
        try:
            mem = proc.memory_info()
            if mem and mem.rss > 0:
                total_rss_bytes += mem.rss
                found_ollama = True
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue

    if found_ollama:
        return total_rss_bytes / (1024 ** 3)

    # Fallback to current process if Ollama runs in-process or unreachable
    try:
        return psutil.Process(os.getpid()).memory_info().rss / (1024 ** 3)
    except Exception:
        return 0.0

