"""
Categorizes failed MBPP tasks into:
1. Syntax / Formatting Errors (SyntaxError, IndentationError, NameError, etc.)
2. Logical / Algorithmic Errors (AssertionError, wrong return value/type)
3. Timeout / Infinite Loops (TimeoutExpired)
"""
import ast
import subprocess
import sys
import pandas as pd
from datasets import load_dataset
from e1.evaluator import load_mbpp_dataset


def categorize_task_failure(code: str, assertions: list, test_imports: list = None, timeout_sec: int = 5) -> str:
    # Check 1: AST parsing (Syntax / Indentation)
    try:
        ast.parse(code)
    except (SyntaxError, IndentationError) as e:
        return "Syntax / Formatting Errors"
    except Exception:
        return "Syntax / Formatting Errors"

    # Check 2: Execute in sandbox to inspect stderr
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
        elif "TypeError" in stderr or "ValueError" in stderr or "IndexError" in stderr or "ZeroDivisionError" in stderr:
            # Runtime exceptions during execution of logic
            return "Logical / Algorithmic Errors"
        else:
            return "Logical / Algorithmic Errors"
    except subprocess.TimeoutExpired:
        return "Timeout / Infinite Loops"
    except Exception:
        return "Logical / Algorithmic Errors"


def analyze_csv_failures(csv_path: str, dataset=None):
    if dataset is None:
        dataset = load_mbpp_dataset()
    
    task_lookup = {item["task_id"]: item for item in dataset}
    df = pd.read_csv(csv_path)
    
    categories = []
    for _, row in df.iterrows():
        if row["passed"] == 1:
            categories.append("PASS")
            continue
        
        task_id = row["task_id"]
        item = task_lookup.get(task_id, {})
        assertions = item.get("test_list", [])
        imports = item.get("test_imports", [])
        code = str(row.get("generated_code", ""))
        
        cat = categorize_task_failure(code, assertions, imports)
        categories.append(cat)
        
    df["failure_mode"] = categories
    return df
