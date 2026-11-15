import os
import sys

# Force offline mode to use local cache immediately
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

import glob
from pathlib import Path

# Ensure script dir and src are importable
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(REPO_ROOT / "src"))

import pandas as pd
from e1.evaluator import load_mbpp_dataset
from categorize_failures import categorize_task_failure

print("[*] Loading MBPP dataset for assertion matching...")
dataset = load_mbpp_dataset()
task_lookup = {item["task_id"]: item for item in dataset}

csv_files = sorted(glob.glob("results/mbpp_tasks_*.csv"))

results_breakdown = []

for csv_path in csv_files:
    fname = os.path.basename(csv_path)
    # Extract model name
    # e.g. mbpp_tasks_llama3_2_1b-instruct-q4_0_50tasks_...
    df = pd.read_csv(csv_path)
    model_name = df["model"].iloc[0] if "model" in df.columns else fname
    
    total = len(df)
    passed = int(df["passed"].sum())
    failed = total - passed
    
    syntax_err = 0
    logic_err = 0
    timeout_err = 0
    
    for _, row in df.iterrows():
        if row["passed"] == 1:
            continue
        
        task_id = row["task_id"]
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
            
    # Determine primary failure mode
    modes = {
        "Syntax / Formatting Errors": syntax_err,
        "Logical / Algorithmic Errors": logic_err,
        "Timeout / Infinite Loops": timeout_err
    }
    primary_mode = max(modes, key=modes.get) if failed > 0 else "None"
    
    results_breakdown.append({
        "Model": model_name,
        "Total": total,
        "Passed": passed,
        "Pass Rate (%)": round((passed / total) * 100, 1),
        "Syntax / Formatting": syntax_err,
        "Logical / Algorithmic": logic_err,
        "Timeout / Infinite Loops": timeout_err,
        "Primary Failure Mode": primary_mode
    })

df_summary = pd.DataFrame(results_breakdown)
print("\n" + "="*80)
print("FAILURE MODE CATEGORIZATION SUMMARY")
print("="*80)
print(df_summary.to_markdown(index=False))
