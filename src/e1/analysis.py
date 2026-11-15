"""Automated failure mode categorization and reporting for MBPP benchmark tasks."""

import ast
import glob
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict, List, Optional
import pandas as pd

from e1.evaluator import load_mbpp_dataset


def categorize_task_failure(
    code: str, assertions: List[str], test_imports: Optional[List[str]] = None, timeout_sec: int = 5
) -> str:
    """Categorizes failed code into Syntax/Formatting, Logical/Algorithmic, or Timeout."""
    # 1. Check for Syntax or Indentation errors via AST parser
    try:
        ast.parse(code)
    except (SyntaxError, IndentationError):
        return "Syntax / Formatting Errors"
    except Exception:
        return "Syntax / Formatting Errors"

    # 2. Re-execute in isolated subprocess to inspect stderr exception type
    import_header = "\n".join(test_imports) if test_imports else ""
    assert_str = "\n".join(assertions)
    full_script = f"{import_header}\n\n{code}\n\n{assert_str}\nprint('PASS_ALL')"

    try:
        proc = subprocess.run(
            [sys.executable, "-c", full_script],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        if proc.returncode == 0 and "PASS_ALL" in proc.stdout:
            return "PASS"

        stderr = proc.stderr or ""
        if "AssertionError" in stderr:
            return "Logical / Algorithmic Errors"
        elif "SyntaxError" in stderr or "IndentationError" in stderr or "NameError" in stderr:
            return "Syntax / Formatting Errors"
        else:
            # Runtime exceptions (IndexError, TypeError, ZeroDivisionError, ValueError) during execution
            return "Logical / Algorithmic Errors"
    except subprocess.TimeoutExpired:
        return "Timeout / Infinite Loops"
    except Exception:
        return "Logical / Algorithmic Errors"


def run_failure_mode_analysis(
    results_dir: str = "results", dataset=None, verbose: bool = True
) -> pd.DataFrame:
    """Scans all task-level CSVs in results directory and summarizes failure mode distributions."""
    # Ensure offline mode is active
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

    if dataset is None:
        dataset = load_mbpp_dataset()

    task_lookup = {item["task_id"]: item for item in dataset}
    csv_pattern = os.path.join(results_dir, "mbpp_tasks_*.csv")
    csv_files = sorted(glob.glob(csv_pattern))

    if not csv_files:
        if verbose:
            print(f"[!] No task-level CSVs found matching: {csv_pattern}")
        return pd.DataFrame()

    results_breakdown: List[Dict[str, Any]] = []

    for csv_path in csv_files:
        fname = os.path.basename(csv_path)
        try:
            df = pd.read_csv(csv_path)
        except Exception:
            continue

        model_name = df["model"].iloc[0] if "model" in df.columns and len(df) > 0 else fname

        total = len(df)
        passed = int(df["passed"].sum()) if "passed" in df.columns else 0
        failed = total - passed

        syntax_err = 0
        logic_err = 0
        timeout_err = 0

        for _, row in df.iterrows():
            if row.get("passed", 0) == 1:
                continue

            task_id = row.get("task_id")
            item = task_lookup.get(task_id, {})
            assertions = item.get("test_list", [])
            imports = item.get("test_imports", [])
            code = str(row.get("generated_code", ""))

            mode = categorize_task_failure(code, assertions, imports)
            if mode == "Syntax / Formatting Errors":
                syntax_err += 1
            elif mode == "Logical / Algorithmic Errors":
                logic_err += 1
            elif mode == "Timeout / Infinite Loops":
                timeout_err += 1
            else:
                logic_err += 1

        modes = {
            "Syntax / Formatting Errors": syntax_err,
            "Logical / Algorithmic Errors": logic_err,
            "Timeout / Infinite Loops": timeout_err,
        }
        primary_mode = max(modes, key=modes.get) if failed > 0 else "None"

        results_breakdown.append(
            {
                "Model": model_name,
                "Total Tasks": total,
                "Passed": passed,
                "Pass Rate (%)": round((passed / total) * 100, 1) if total > 0 else 0.0,
                "Syntax / Formatting": syntax_err,
                "Logical / Algorithmic": logic_err,
                "Timeout / Infinite Loops": timeout_err,
                "Primary Failure Mode": primary_mode,
            }
        )

    df_summary = pd.DataFrame(results_breakdown)

    if verbose and not df_summary.empty:
        print("\n" + "=" * 80)
        print("FAILURE MODE CATEGORIZATION SUMMARY")
        print("=" * 80)
        print(df_summary.to_markdown(index=False))

    return df_summary
