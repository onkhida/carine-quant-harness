"""Configuration schema, validation, and YAML persistence for CaRINE e1."""

from dataclasses import asdict, dataclass, field
import os
from pathlib import Path
from typing import Any, Dict, List, Optional
import yaml


@dataclass
class HardwareConfig:
    profile: str = "edge_apu"  # edge_apu, apple_silicon, discrete_gpu, cloud_workstation
    detected_cores: int = 8
    detected_threads: int = 16
    total_memory_gib: float = 32.0
    memory_guard_threshold_gib: float = 3.0


@dataclass
class EngineConfig:
    provider: str = "ollama"
    base_url: str = "http://localhost:11434"
    request_timeout_sec: int = 240
    warm_up_mitigation: bool = True
    unload_after_eval: bool = True


@dataclass
class BenchmarkCorpusConfig:
    enabled: bool = False
    split: str = "test"
    sample_count: int = 50
    timeout_per_task_sec: int = 5


@dataclass
class BenchmarksConfig:
    mbpp: BenchmarkCorpusConfig = field(
        default_factory=lambda: BenchmarkCorpusConfig(
            enabled=True, split="sanitized", sample_count=50, timeout_per_task_sec=5
        )
    )
    humaneval: BenchmarkCorpusConfig = field(
        default_factory=lambda: BenchmarkCorpusConfig(
            enabled=False, split="test", sample_count=50, timeout_per_task_sec=5
        )
    )
    gsm8k: BenchmarkCorpusConfig = field(
        default_factory=lambda: BenchmarkCorpusConfig(
            enabled=False, split="test", sample_count=50, timeout_per_task_sec=10
        )
    )


@dataclass
class ModelSpec:
    tag: str
    temperature: float = 0.0
    max_tokens: int = 256


@dataclass
class ExecutionConfig:
    results_dir: str = "results"
    auto_analyze_failures: bool = True
    save_task_level_csv: bool = True
    save_summary_markdown: bool = True


@dataclass
class AppConfig:
    version: str = "1.0"
    hardware: HardwareConfig = field(default_factory=HardwareConfig)
    engine: EngineConfig = field(default_factory=EngineConfig)
    benchmarks: BenchmarksConfig = field(default_factory=BenchmarksConfig)
    models: List[ModelSpec] = field(
        default_factory=lambda: [
            ModelSpec(tag="llama3.2:1b-instruct-q4_0"),
            ModelSpec(tag="llama3.2:1b-instruct-q4_K_M"),
            ModelSpec(tag="llama3.2:3b-instruct-q5_K_M"),
            ModelSpec(tag="qwen2.5-coder:1.5b"),
        ]
    )
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AppConfig":
        hw_raw = data.get("hardware", {})
        hw = HardwareConfig(
            profile=hw_raw.get("profile", "edge_apu"),
            detected_cores=int(hw_raw.get("detected_cores", 8)),
            detected_threads=int(hw_raw.get("detected_threads", 16)),
            total_memory_gib=float(hw_raw.get("total_memory_gib", 32.0)),
            memory_guard_threshold_gib=float(hw_raw.get("memory_guard_threshold_gib", 3.0)),
        )

        eng_raw = data.get("engine", {})
        eng = EngineConfig(
            provider=eng_raw.get("provider", "ollama"),
            base_url=eng_raw.get("base_url", "http://localhost:11434"),
            request_timeout_sec=int(eng_raw.get("request_timeout_sec", 240)),
            warm_up_mitigation=bool(eng_raw.get("warm_up_mitigation", True)),
            unload_after_eval=bool(eng_raw.get("unload_after_eval", True)),
        )

        bm_raw = data.get("benchmarks", {})
        mbpp_raw = bm_raw.get("mbpp", {})
        mbpp = BenchmarkCorpusConfig(
            enabled=bool(mbpp_raw.get("enabled", True)),
            split=str(mbpp_raw.get("split", "sanitized")),
            sample_count=int(mbpp_raw.get("sample_count", 50)),
            timeout_per_task_sec=int(mbpp_raw.get("timeout_per_task_sec", 5)),
        )

        humaneval_raw = bm_raw.get("humaneval", {})
        humaneval = BenchmarkCorpusConfig(
            enabled=bool(humaneval_raw.get("enabled", False)),
            split=str(humaneval_raw.get("split", "test")),
            sample_count=int(humaneval_raw.get("sample_count", 50)),
            timeout_per_task_sec=int(humaneval_raw.get("timeout_per_task_sec", 5)),
        )

        gsm8k_raw = bm_raw.get("gsm8k", {})
        gsm8k = BenchmarkCorpusConfig(
            enabled=bool(gsm8k_raw.get("enabled", False)),
            split=str(gsm8k_raw.get("split", "test")),
            sample_count=int(gsm8k_raw.get("sample_count", 50)),
            timeout_per_task_sec=int(gsm8k_raw.get("timeout_per_task_sec", 10)),
        )

        bm = BenchmarksConfig(mbpp=mbpp, humaneval=humaneval, gsm8k=gsm8k)

        models_raw = data.get("models", [])
        models = [
            ModelSpec(
                tag=str(m["tag"] if isinstance(m, dict) else m),
                temperature=float(m.get("temperature", 0.0)) if isinstance(m, dict) else 0.0,
                max_tokens=int(m.get("max_tokens", 256)) if isinstance(m, dict) else 256,
            )
            for m in models_raw
        ]

        exec_raw = data.get("execution", {})
        exe = ExecutionConfig(
            results_dir=str(exec_raw.get("results_dir", "results")),
            auto_analyze_failures=bool(exec_raw.get("auto_analyze_failures", True)),
            save_task_level_csv=bool(exec_raw.get("save_task_level_csv", True)),
            save_summary_markdown=bool(exec_raw.get("save_summary_markdown", True)),
        )

        return cls(
            version=str(data.get("version", "1.0")),
            hardware=hw,
            engine=eng,
            benchmarks=bm,
            models=models,
            execution=exe,
        )


def find_config_file(explicit_path: Optional[str] = None) -> Optional[Path]:
    """Finds active config.yaml checking explicit path, local directory, or user config."""
    if explicit_path:
        p = Path(explicit_path)
        if p.is_file():
            return p
        raise FileNotFoundError(f"Specified configuration file not found: {explicit_path}")

    cwd_config = Path("config.yaml")
    if cwd_config.is_file():
        return cwd_config

    home_config = Path.home() / ".config" / "e1" / "config.yaml"
    if home_config.is_file():
        return home_config

    return None


def load_config(path: Optional[str] = None) -> AppConfig:
    """Loads configuration from YAML file or returns default AppConfig."""
    config_file = find_config_file(path)
    if not config_file:
        return AppConfig()

    with open(config_file, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    return AppConfig.from_dict(data)


def save_config(config: AppConfig, path: str = "config.yaml") -> Path:
    """Saves AppConfig dataclass to YAML file."""
    target_path = Path(path)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    data = config.to_dict()
    with open(target_path, "w", encoding="utf-8") as f:
        yaml.dump(data, f, default_flow_style=False, sort_keys=False)

    return target_path.resolve()
