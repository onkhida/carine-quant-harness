"""Rebuild every table, statistic and chart in the report from the measured CSVs.

Reads only the CSV files in results/ (Fedora) and results_windows/ (Windows); it never
contacts Ollama, never downloads data and never modifies a CSV. Outputs go to derived/:

    derived/summary.md              all tables and statistics below, in Markdown
    derived/summary_fedora.csv      the Fedora table
    derived/summary_windows.csv     the Windows table
    derived/fig_bitwidth.png        MBPP pass@1 by quantization level, Llama 3.2 1B and 3B
    derived/fig_tradeoff.png        pass@1 vs mean latency and vs peak RSS, Qwen 1.5B vs Llama 3B

Usage:
    uv run python scripts/summarize_results.py
"""

from __future__ import annotations

import glob
import os
import sys
from math import comb, sqrt
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
FEDORA_DIR = REPO / "results"
WINDOWS_DIR = REPO / "results_windows"
OUT_DIR = REPO / "derived"

# Model tag -> (family label, parameter size, quantization). Untagged Ollama defaults:
# llama3.2:1b is Q8_0; llama3.2:3b and qwen2.5-coder:1.5b are Q4_K_M.
MODELS = {
    "llama3.2:1b-instruct-q4_0": ("Llama 3.2", "1B", "Q4_0"),
    "llama3.2:1b-instruct-q4_K_M": ("Llama 3.2", "1B", "Q4_K_M"),
    "llama3.2:1b-instruct-q5_K_M": ("Llama 3.2", "1B", "Q5_K_M"),
    "llama3.2:1b-instruct-q6_K": ("Llama 3.2", "1B", "Q6_K"),
    "llama3.2:1b": ("Llama 3.2", "1B", "Q8_0"),
    "llama3.2:3b": ("Llama 3.2", "3B", "Q4_K_M"),
    "llama3.2:3b-instruct-q5_K_M": ("Llama 3.2", "3B", "Q5_K_M"),
    "llama3.2:3b-instruct-q6_K": ("Llama 3.2", "3B", "Q6_K"),
    "llama3.2:3b-instruct-q8_0": ("Llama 3.2", "3B", "Q8_0"),
    "qwen2.5-coder:1.5b": ("Qwen2.5-Coder", "1.5B", "Q4_K_M"),
    "qwen2.5-coder:1.5b-instruct-q8_0": ("Qwen2.5-Coder", "1.5B", "Q8_0"),
    "llama3.2:3b-text-q8_0": ("Llama 3.2 base (pilot)", "3B", "Q8_0"),
}
PILOT = "llama3.2:3b-text-q8_0"
QUANT_ORDER = ["Q4_0", "Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0"]
FAMILY_ORDER = [("Llama 3.2", "1B"), ("Llama 3.2", "3B"), ("Qwen2.5-Coder", "1.5B"), ("Llama 3.2 base (pilot)", "3B")]

# Palette: first two categorical slots of the default validated palette, text inks.
BLUE, ORANGE = "#257de0", "#f47230"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"


# --------------------------------------------------------------------------- loading
def load_tasks(folder: Path) -> dict[str, pd.DataFrame]:
    tasks = {}
    for f in sorted(glob.glob(str(folder / "mbpp_tasks_*.csv"))):
        df = pd.read_csv(f)
        tag = df["model"].iloc[0]
        if tag in tasks:
            sys.exit(f"Two task files for {tag} in {folder}; refusing to guess which one is used.")
        tasks[tag] = df
    return tasks


def load_summaries(folder: Path) -> pd.DataFrame:
    files = sorted(glob.glob(str(folder / "mbpp_summary_*.csv")))
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def check_consistency(summary: pd.DataFrame, tasks: dict[str, pd.DataFrame], label: str) -> None:
    """Every summary row must equal what its per-task file gives (stop otherwise)."""
    for _, s in summary.iterrows():
        t = tasks[s["Model"]]
        recomputed = (
            int(t["passed"].sum()),
            round(t["eval_rate_tok_sec"].mean(), 2),
            round(t["prompt_eval_rate_tok_sec"].mean(), 2),
            round(t["total_duration_sec"].mean(), 2),
            round(t["rss_gib"].max(), 2),
        )
        stored = (
            int(s["Passed Tasks"]),
            float(s["Gen Throughput (tok/s)"]),
            float(s["Prompt Eval Speed (tok/s)"]),
            float(s["Avg Latency (s)"]),
            float(s["Peak RSS (GiB)"]),
        )
        if recomputed != stored:
            sys.exit(f"[{label}] {s['Model']}: summary CSV {stored} != per-task CSV {recomputed}. Stopping.")


# --------------------------------------------------------------------------- tables
def build_table(summary: pd.DataFrame, tasks: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for _, s in summary.iterrows():
        tag = s["Model"]
        family, size, quant = MODELS[tag]
        t = tasks[tag]
        rows.append(
            {
                "Model tag": tag,
                "Model": f"{family} {size}",
                "Quant": quant,
                "Passed": int(s["Passed Tasks"]),
                "Total": int(s["Total Tasks"]),
                "pass@1 (%)": float(s["MBPP pass@1 (%)"]),
                "Gen tok/s (mean)": float(s["Gen Throughput (tok/s)"]),
                "Prompt tok/s (mean)": float(s["Prompt Eval Speed (tok/s)"]),
                "Latency mean (s)": float(s["Avg Latency (s)"]),
                "Latency median (s)": round(float(t["total_duration_sec"].median()), 2),
                "Peak RSS (GiB)": float(s["Peak RSS (GiB)"]),
                "Timeouts": int(t["status"].str.startswith("TIMEOUT").sum()),
                "_order": (FAMILY_ORDER.index((family, size)), QUANT_ORDER.index(quant)),
            }
        )
    df = pd.DataFrame(rows).sort_values("_order").drop(columns="_order").reset_index(drop=True)
    return df


def to_markdown(df: pd.DataFrame) -> str:
    cols = ["Model tag", "Model", "Quant", "pass@1", "Gen tok/s", "Prompt tok/s",
            "Mean latency (s)", "Median latency (s)", "Peak RSS (GiB)"]
    align = [":---", ":---", ":---", ":---:", "---:", "---:", "---:", "---:", "---:"]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(align) + " |"]
    for _, r in df.iterrows():
        tag = f"`{r['Model tag']}`"
        model = r["Model"]
        if r["Model tag"] == PILOT:
            tag, model = f"*{tag} (pilot)*", "*Llama 3.2 3B base*"
        lines.append(
            f"| {tag} | {model} | {r['Quant']} | {r['pass@1 (%)']:.1f}% ({r['Passed']}/{r['Total']}) | "
            f"{r['Gen tok/s (mean)']:.2f} | {r['Prompt tok/s (mean)']:.2f} | {r['Latency mean (s)']:.2f} | "
            f"{r['Latency median (s)']:.2f} | {r['Peak RSS (GiB)']:.2f} |"
        )
    return "\n".join(lines)


# --------------------------------------------------------------------------- statistics
def exact_mcnemar(a: pd.DataFrame, b: pd.DataFrame) -> tuple[int, int, float]:
    """Exact (binomial) two-sided McNemar test on paired pass/fail outcomes.

    Returns (tasks only A passed, tasks only B passed, p-value)."""
    m = a[["task_id", "passed"]].merge(b[["task_id", "passed"]], on="task_id", suffixes=("_a", "_b"))
    if len(m) != len(a) or len(m) != len(b):
        sys.exit("McNemar: the two runs do not cover the same tasks.")
    only_a = int(((m.passed_a == 1) & (m.passed_b == 0)).sum())
    only_b = int(((m.passed_a == 0) & (m.passed_b == 1)).sum())
    n = only_a + only_b
    if n == 0:
        return only_a, only_b, 1.0
    k = min(only_a, only_b)
    p = 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n
    return only_a, only_b, min(1.0, p)


def wilson(passed: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95% Wilson score interval for a proportion, in percent."""
    p = passed / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100 * (centre - half), 100 * (centre + half)


# --------------------------------------------------------------------------- charts
def style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_2)
    ax.tick_params(colors=TEXT_2, labelcolor=TEXT)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def chart_bitwidth(table: pd.DataFrame, path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.0, 4.2), dpi=200)
    x = {q: i for i, q in enumerate(QUANT_ORDER)}
    series = [("1B", BLUE, "o", -0.06, -15), ("3B", ORANGE, "s", 0.06, 9)]  # 1B labels below, 3B above
    for size, color, marker, dx, label_dy in series:
        d = table[(table["Model"] == f"Llama 3.2 {size}")]
        d = d.sort_values("Quant", key=lambda s: s.map(x))
        xs = [x[q] + dx for q in d["Quant"]]
        ys = d["pass@1 (%)"].tolist()
        lo_hi = [wilson(p, n) for p, n in zip(d["Passed"], d["Total"])]
        yerr = [[y - lo for y, (lo, _) in zip(ys, lo_hi)], [hi - y for y, (_, hi) in zip(ys, lo_hi)]]
        ax.errorbar(xs, ys, yerr=yerr, fmt="none", ecolor=color, elinewidth=1, capsize=3, alpha=0.45)
        ax.plot(xs, ys, color=color, linewidth=2, marker=marker, markersize=8,
                markeredgecolor="white", markeredgewidth=1.5, label=f"Llama 3.2 {size} instruct")
        for xi, yi, p in zip(xs, ys, d["Passed"]):
            ax.annotate(f"{p}/50", (xi, yi), textcoords="offset points", xytext=(0, label_dy),
                        ha="center", fontsize=8, color=TEXT)
    ax.set_xticks(range(len(QUANT_ORDER)), QUANT_ORDER)
    ax.set_xlabel("Quantization level (fewer bits per weight on the left)", color=TEXT)
    ax.set_ylabel("MBPP pass@1 (%)", color=TEXT)
    ax.set_ylim(0, 100)
    ax.set_title("MBPP pass@1 by quantization level (Fedora, 50 tasks)", color=TEXT, loc="left", fontsize=11)
    style_axes(ax)
    ax.legend(frameon=False, loc="lower right", labelcolor=TEXT)
    fig.text(0.01, 0.01, "Whiskers: 95% Wilson interval for n = 50. No 3B Q4_0 run. Source: results/*.csv",
             fontsize=7, color=TEXT_2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def chart_tradeoff(table: pd.DataFrame, path: Path) -> None:
    import matplotlib.pyplot as plt

    d = table[table["Model"].isin(["Qwen2.5-Coder 1.5B", "Llama 3.2 3B"])]
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.9), dpi=200, sharey=True)
    panels = [("Latency mean (s)", "Mean latency per task (s)"), ("Peak RSS (GiB)", "Peak RSS (GiB)")]
    groups = [("Qwen2.5-Coder 1.5B", BLUE, "o"), ("Llama 3.2 3B", ORANGE, "s")]
    for ax, (col, xlabel) in zip(axes, panels):
        for name, color, marker in groups:
            g = d[d["Model"] == name]
            ax.scatter(g[col], g["pass@1 (%)"], s=70, color=color, marker=marker,
                       edgecolors="white", linewidths=1.5, label=f"{name} instruct", zorder=3)
            for _, r in g.iterrows():
                ax.annotate(r["Quant"], (r[col], r["pass@1 (%)"]), textcoords="offset points",
                            xytext=(7, -3), fontsize=8, color=TEXT)
        ax.set_xlabel(xlabel, color=TEXT)
        ax.set_xlim(0, d[col].max() * 1.25)
        style_axes(ax)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
    axes[0].set_ylabel("MBPP pass@1 (%)", color=TEXT)
    axes[0].set_ylim(50, 80)
    axes[0].legend(frameon=False, loc="lower right", labelcolor=TEXT)
    fig.suptitle("Accuracy vs cost: Qwen2.5-Coder 1.5B against Llama 3.2 3B (Fedora, 50 tasks)",
                 color=TEXT, x=0.01, ha="left", fontsize=11)
    fig.text(0.01, 0.01, "Up and to the left is better. Source: results/*.csv", fontsize=7, color=TEXT_2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------- main
def main() -> None:
    fed_tasks, win_tasks = load_tasks(FEDORA_DIR), load_tasks(WINDOWS_DIR)
    fed_sum, win_sum = load_summaries(FEDORA_DIR), load_summaries(WINDOWS_DIR)
    check_consistency(fed_sum, fed_tasks, "Fedora")
    check_consistency(win_sum, win_tasks, "Windows")

    fed = build_table(fed_sum, fed_tasks)
    win = build_table(win_sum, win_tasks)

    out = []
    out.append("# Derived results (generated by scripts/summarize_results.py; do not edit by hand)\n")
    out.append("## Fedora Linux (2, 10 and 15 Nov 2026): 11 instruct conditions + 1 pilot\n")
    out.append(to_markdown(fed) + "\n")
    out.append("## Windows 11 Pro repeats (24 Nov 2026)\n")
    out.append(to_markdown(win) + "\n")

    # McNemar tests used in the report
    out.append("## Paired comparisons (exact McNemar test, Fedora runs)\n")
    out.append("| Comparison | Only A passed | Only B passed | Discordant | p (two-sided) |")
    out.append("| :--- | ---: | ---: | ---: | ---: |")
    comparisons = [
        ("llama3.2:1b-instruct-q4_0", "llama3.2:1b", "1B Q4_0 (A) vs 1B Q8_0 (B)"),
        ("llama3.2:1b-instruct-q4_0", "llama3.2:1b-instruct-q4_K_M", "1B Q4_0 (A) vs 1B Q4_K_M (B)"),
        ("qwen2.5-coder:1.5b", "llama3.2:3b-instruct-q5_K_M", "Qwen 1.5B Q4_K_M (A) vs Llama 3B Q5_K_M (B)"),
    ]
    for a, b, label in comparisons:
        oa, ob, p = exact_mcnemar(fed_tasks[a], fed_tasks[b])
        out.append(f"| {label} | {oa} | {ob} | {oa + ob} | {p:.4f} |")
    out.append("")

    # Fedora vs Windows agreement
    out.append("## Fedora vs Windows: per-task agreement on the same model\n")
    out.append("| Model tag | Same outcome | Fedora pass@1 | Windows pass@1 | Only Fedora passed | Only Windows passed | McNemar p |")
    out.append("| :--- | :---: | :---: | :---: | ---: | ---: | ---: |")
    for tag in win["Model tag"]:
        f_t, w_t = fed_tasks[tag], win_tasks[tag]
        m = f_t[["task_id", "passed"]].merge(w_t[["task_id", "passed"]], on="task_id")
        same = int((m.passed_x == m.passed_y).sum())
        oa, ob, p = exact_mcnemar(f_t, w_t)
        out.append(f"| `{tag}` | {same}/{len(m)} | {int(f_t.passed.sum())}/50 | {int(w_t.passed.sum())}/50 | {oa} | {ob} | {p:.4f} |")
    out.append("")

    # Mean vs median latency, with the single slowest task
    out.append("## Latency: mean vs median, and the slowest task\n")
    out.append("| Run | Model tag | Mean (s) | Median (s) | Slowest task | Slowest (s) | Mean without slowest (s) |")
    out.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: |")
    for run, tasks in (("Fedora", fed_tasks), ("Windows", win_tasks)):
        for tag in (fed if run == "Fedora" else win)["Model tag"]:
            t = tasks[tag]
            i = t["total_duration_sec"].idxmax()
            rest = t.drop(index=i)["total_duration_sec"].mean()
            out.append(
                f"| {run} | `{tag}` | {t.total_duration_sec.mean():.2f} | {t.total_duration_sec.median():.2f} | "
                f"{t.loc[i, 'task_id']} | {t.loc[i, 'total_duration_sec']:.2f} | {rest:.2f} |"
            )
    out.append("")
    out.append("Charts: `fig_bitwidth.png`, `fig_tradeoff.png` (Fedora data).\n")

    text = "\n".join(out)
    OUT_DIR.mkdir(exist_ok=True)
    # Fixed "\n" line endings so the outputs are byte-identical on Windows and Linux.
    (OUT_DIR / "summary.md").write_text(text, encoding="utf-8", newline="\n")
    fed.to_csv(OUT_DIR / "summary_fedora.csv", index=False, lineterminator="\n")
    win.to_csv(OUT_DIR / "summary_windows.csv", index=False, lineterminator="\n")

    try:
        chart_bitwidth(fed, OUT_DIR / "fig_bitwidth.png")
        chart_tradeoff(fed, OUT_DIR / "fig_tradeoff.png")
    except ImportError:
        print("[!] matplotlib not installed; skipped charts.", file=sys.stderr)

    sys.stdout.reconfigure(encoding="utf-8")
    print(text)
    print(f"[ok] Wrote tables, statistics and charts to {OUT_DIR.relative_to(REPO)}/")


if __name__ == "__main__":
    main()
