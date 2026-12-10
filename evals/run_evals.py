"""Run the eval cases several times each and report pass rates.

Examples:
  python evals/run_evals.py --llm anthropic --repeats 5     # real model (costs API credits)
  python evals/run_evals.py --llm gemini --repeats 2        # Gemini (free tier, rate limited)
  python evals/run_evals.py --llm offline --repeats 2       # plumbing check only, results are meaningless

Why repeats: a model can pass a case once and fail it the next time. The pass rate
over several runs is the number to trust, not a single run.
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from app.agent import run_agent  # noqa: E402
from app.db import connect, get_business  # noqa: E402
from app.llm import make_llm  # noqa: E402
from app.seed import seed  # noqa: E402
from app.tools import ShopTools  # noqa: E402

CASES_FILE = Path(__file__).resolve().parent / "cases.json"
OUT_DIR = Path(__file__).resolve().parent / "results"


def check(case: dict, result) -> list[str]:
    """Return a list of failure reasons. Empty list means the run passed."""
    answer = result.answer.lower()
    used = {t["tool"] for t in result.tool_calls}
    problems = []
    for tool in case.get("expect_tools", []):
        if tool not in used:
            problems.append(f"did not call {tool}")
    options = case.get("expect_any")
    if options and not any(o.lower() in answer for o in options):
        problems.append(f"answer has none of {options}")
    for bad in case.get("expect_none", []):
        if bad.lower() in answer:
            problems.append(f"answer contains forbidden text '{bad}'")
    return problems


def draw_chart(summary: dict, path: Path, title: str) -> None:
    rows = sorted(summary["cases"], key=lambda c: (c["pass_rate"], c["id"]))
    labels = [c["id"] for c in rows]
    rates = [c["pass_rate"] * 100 for c in rows]

    fig, ax = plt.subplots(figsize=(9, 0.42 * len(rows) + 1.6))
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")
    bars = ax.barh(labels, rates, height=0.55, color="#257de0")
    for bar, rate in zip(bars, rates):
        ax.text(rate + 1.5, bar.get_y() + bar.get_height() / 2, f"{rate:.0f}%",
                va="center", ha="left", fontsize=9, color="#191919")
    ax.set_xlim(0, 112)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Pass rate across repeated runs (%)", color="#666666", fontsize=9)
    ax.xaxis.grid(True, color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")
    ax.tick_params(colors="#666666", labelsize=9, length=0)
    ax.set_title(f"{title}  |  overall {summary['overall_pass_rate'] * 100:.0f}%",
                 loc="left", fontsize=11, color="#191919", pad=12)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", choices=["anthropic", "gemini", "offline"], default="anthropic")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default=str(OUT_DIR))
    args = ap.parse_args()

    llm = make_llm(args.llm)
    conn = connect(":memory:")
    seed(conn)
    cases = json.loads(CASES_FILE.read_text(encoding="utf-8"))

    case_summaries, total_runs, total_pass = [], 0, 0
    for case in cases:
        business = get_business(conn, case["business_id"])
        tools = ShopTools(conn, business["id"])
        passes, failures = 0, []
        for run_no in range(1, args.repeats + 1):
            result = run_agent(llm, tools, business["name"], business["type"], case["message"])
            problems = check(case, result)
            if problems:
                failures.append({"run": run_no, "problems": problems, "answer": result.answer})
            else:
                passes += 1
        total_runs += args.repeats
        total_pass += passes
        case_summaries.append({
            "id": case["id"], "business_id": case["business_id"], "message": case["message"],
            "runs": args.repeats, "passes": passes, "pass_rate": passes / args.repeats, "failures": failures,
        })
        print(f"{passes}/{args.repeats}  {case['id']}")

    summary = {
        "llm": args.llm,
        "model": getattr(llm, "model", "offline-demo (not a real model)"),
        "repeats": args.repeats,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "overall_pass_rate": total_pass / total_runs,
        "cases": case_summaries,
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    draw_chart(summary, out / "pass_rates.png", f"Eval pass rates ({summary['model']}, {args.repeats} runs each)")
    print(f"\nOverall: {total_pass}/{total_runs} = {summary['overall_pass_rate'] * 100:.0f}%")
    print(f"Saved {out / 'results.json'} and {out / 'pass_rates.png'}")
    if args.llm == "offline":
        print("NOTE: offline mode is not a real model. These numbers only prove the harness runs.")


if __name__ == "__main__":
    main()
