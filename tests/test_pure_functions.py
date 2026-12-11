"""Unit tests for the pure helper functions of e1.

No Ollama, no internet and no dataset download are needed. The sandbox and failure-category
tests start short Python subprocesses with trivial, hand-written code.
"""

import pytest

from e1.analysis import categorize_task_failure
from e1.cli import sanitize_filename
from e1.config import AppConfig, ModelSpec
from e1.prompts import extract_python_code, extract_target_function_name
from e1.sandbox import sandbox_execute_code


# --------------------------------------------------------------- extract_target_function_name
def test_function_name_from_plain_assert():
    assert extract_target_function_name(['assert remove_Occ("hello","l") == "heo"']) == "remove_Occ"


def test_function_name_from_math_isclose_wrapper():
    tests = ["assert math.isclose(volume_cone(5,12), 314.15926535897927, rel_tol=0.001)"]
    assert extract_target_function_name(tests) == "volume_cone"


def test_function_name_from_method_style_call():
    assert extract_target_function_name(["assert mod.my_func(1) == 2"]) == "my_func"


def test_function_name_skips_blank_lines():
    assert extract_target_function_name(["", "  ", "assert is_odd(3) == True"]) == "is_odd"


def test_function_name_none_when_no_assertions():
    assert extract_target_function_name([]) is None


def test_function_name_regex_fallback_on_unparseable_line():
    # Not valid Python (unbalanced bracket), so the regex fallback is used.
    assert extract_target_function_name(["assert my_fn(1, [2) == 3"]) == "my_fn"


@pytest.mark.xfail(strict=True, reason="Known limitation: a wrapper on the left of == (e.g. set(...)) "
                   "is returned instead of the inner function. Does not affect the 50 tasks used.")
def test_function_name_inside_set_wrapper():
    tests = ["assert set(similar_elements((3, 4, 5, 6),(5, 7, 4, 10))) == set((4, 5))"]
    assert extract_target_function_name(tests) == "similar_elements"


# --------------------------------------------------------------- extract_python_code
def test_code_from_python_fence():
    text = "Here is the code:\n```python\ndef f(x):\n    return x + 1\n```\nHope this helps."
    assert extract_python_code(text) == "def f(x):\n    return x + 1"


def test_code_from_unlabelled_fence():
    assert extract_python_code("```\nx = 1\n```") == "x = 1"


def test_code_takes_first_fenced_block():
    text = "```python\na = 1\n```\nand also\n```python\nb = 2\n```"
    assert extract_python_code(text) == "a = 1"


def test_code_without_fence_drops_chatty_lines():
    text = "Sure, here you go.\nHere is the function:\ndef g():\n    return 2\nNote: simple."
    assert extract_python_code(text) == "def g():\n    return 2"


def test_code_empty_input():
    assert extract_python_code("") == ""


# --------------------------------------------------------------- sandbox_execute_code
def test_sandbox_pass():
    res = sandbox_execute_code("def add(a, b):\n    return a + b", ["assert add(1, 2) == 3"])
    assert res["status"] == "PASS"
    assert res["returncode"] == 0


def test_sandbox_fail_on_wrong_answer():
    res = sandbox_execute_code("def add(a, b):\n    return a - b", ["assert add(1, 2) == 3"])
    assert res["status"] == "FAIL (Assertion/Syntax)"
    assert "AssertionError" in res["stderr"]


def test_sandbox_fail_on_syntax_error():
    res = sandbox_execute_code("def add(a, b)\n    return a + b", ["assert add(1, 2) == 3"])
    assert res["status"] == "FAIL (Assertion/Syntax)"


def test_sandbox_uses_test_imports():
    res = sandbox_execute_code(
        "def root(x):\n    return math.sqrt(x)", ["assert root(9) == 3"], test_imports=["import math"]
    )
    assert res["status"] == "PASS"


def test_sandbox_timeout():
    res = sandbox_execute_code("def spin():\n    while True:\n        pass", ["spin()"], timeout_sec=1)
    assert res["status"] == "TIMEOUT (Loop Guard)"
    assert res["returncode"] is None


# --------------------------------------------------------------- categorize_task_failure
def test_category_syntax_from_ast():
    assert categorize_task_failure("def f(:\n  pass", ["assert f() == 1"]) == "Syntax / Formatting Errors"


def test_category_logical_from_assertion():
    assert categorize_task_failure("def f():\n    return 2", ["assert f() == 1"]) == "Logical / Algorithmic Errors"


def test_category_name_error_counts_as_syntax():
    # Calling a function under the wrong name raises NameError, which is grouped with syntax/formatting.
    assert categorize_task_failure("def g():\n    return 1", ["assert f() == 1"]) == "Syntax / Formatting Errors"


def test_category_runtime_error_counts_as_logical():
    assert categorize_task_failure("def f():\n    return 1 / 0", ["assert f() == 1"]) == "Logical / Algorithmic Errors"


def test_category_timeout():
    code = "def f():\n    while True:\n        pass"
    assert categorize_task_failure(code, ["f()"], timeout_sec=1) == "Timeout / Infinite Loops"


def test_category_pass():
    assert categorize_task_failure("def f():\n    return 1", ["assert f() == 1"]) == "PASS"


# --------------------------------------------------------------- AppConfig.from_dict
def test_config_round_trip_defaults():
    cfg = AppConfig()
    assert AppConfig.from_dict(cfg.to_dict()) == cfg


def test_config_round_trip_custom_values():
    cfg = AppConfig()
    cfg.engine.base_url = "http://example:1234"
    cfg.benchmarks.mbpp.sample_count = 7
    cfg.benchmarks.mbpp.timeout_per_task_sec = 9
    cfg.execution.results_dir = "elsewhere"
    cfg.models = [ModelSpec(tag="a:1b", temperature=0.5, max_tokens=64), ModelSpec(tag="b:3b")]
    assert AppConfig.from_dict(cfg.to_dict()) == cfg


def test_config_empty_dict_gives_defaults_except_models():
    cfg = AppConfig.from_dict({})
    assert cfg.benchmarks.mbpp.sample_count == 50
    assert cfg.benchmarks.mbpp.timeout_per_task_sec == 5
    assert cfg.engine.base_url == "http://localhost:11434"
    assert cfg.models == []  # from_dict does not fall back to the default model list


def test_config_accepts_plain_string_models():
    cfg = AppConfig.from_dict({"models": ["llama3.2:1b"]})
    assert cfg.models == [ModelSpec(tag="llama3.2:1b", temperature=0.0, max_tokens=256)]


def test_config_ignores_unknown_keys():
    cfg = AppConfig.from_dict({"benchmarks": {"mbpp": {"samples": 10}}, "execution": {"output_dir": "x"}})
    assert cfg.benchmarks.mbpp.sample_count == 50
    assert cfg.execution.results_dir == "results"


# --------------------------------------------------------------- sanitize_filename
@pytest.mark.parametrize(
    "tag, expected",
    [
        ("llama3.2:1b-instruct-q4_K_M", "llama3_2_1b-instruct-q4_K_M"),
        ("qwen2.5-coder:1.5b", "qwen2_5-coder_1_5b"),
        ("org/model:tag", "org_model_tag"),
        ("plain", "plain"),
    ],
)
def test_sanitize_filename(tag, expected):
    assert sanitize_filename(tag) == expected
