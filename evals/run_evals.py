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
import re
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from app.agent import run_agent  # noqa: E402
from app.db import connect, get_business, load_history, save_turn  # noqa: E402
from app.llm import LLMError, make_llm  # noqa: E402
from app.seed import seed  # noqa: E402
from app.tools import ShopTools  # noqa: E402

CASES_FILE = Path(__file__).resolve().parent / "cases.json"
OUT_DIR = Path(__file__).resolve().parent / "results"


def _norm(text: str) -> str:
    """Lower-case, and turn '1,200' into '1200' so number checks ignore thousands commas."""
    return re.sub(r"(?<=\d),(?=\d{3})", "", text.lower())


def _subset(want: dict, have: dict) -> bool:
    return all(k in have and have[k] == v for k, v in want.items())


def check(case: dict, result) -> list[str]:
    """Return a list of failure reasons. Empty list means the run passed.

    Check types (all optional):
      expect_tools        these tools must each be called at least once
      expect_no_tools     these tools must NOT be called
      no_tool_calls       true: no tool of any kind may be called
      expect_question     true: the answer must ask the customer something (contains '?')
      min_calls           {"tool": n}: tool must be called at least n times
      expect_tool_inputs  [{"tool", "input"}]: some call of the tool had these input values
      expect_tool_output  [{"tool", "output"}]: some call of the tool returned these values
      expect_all          every string must appear in the answer (use for exact numbers)
      expect_any          at least one string must appear in the answer
      expect_none         none of these strings may appear in the answer
    Numbers are written without commas; commas in the answer are ignored.
    """
    answer = _norm(result.answer)
    calls = result.tool_calls
    used = [t["tool"] for t in calls]
    problems = []
    for tool in case.get("expect_tools", []):
        if tool not in used:
            problems.append(f"did not call {tool}")
    for tool in case.get("expect_no_tools", []):
        if tool in used:
            problems.append(f"called {tool} but should not have")
    if case.get("no_tool_calls") and used:
        problems.append(f"called tools {used} but should not call any")
    if case.get("expect_question") and "?" not in answer:
        problems.append("answer does not ask the customer a question")
    for tool, n in case.get("min_calls", {}).items():
        if used.count(tool) < n:
            problems.append(f"called {tool} {used.count(tool)}x, expected at least {n}x")
    for exp in case.get("expect_tool_inputs", []):
        if not any(c["tool"] == exp["tool"] and _subset(exp["input"], c["input"]) for c in calls):
            got = [c["input"] for c in calls if c["tool"] == exp["tool"]]
            problems.append(f"no {exp['tool']} call with input {exp['input']} (got {got})")
    for exp in case.get("expect_tool_output", []):
        if not any(c["tool"] == exp["tool"] and _subset(exp["output"], c["output"]) for c in calls):
            problems.append(f"no {exp['tool']} result with {exp['output']}")
    for needed in case.get("expect_all", []):
        if _norm(needed) not in answer:
            problems.append(f"answer is missing '{needed}'")
    options = case.get("expect_any")
    if options and not any(_norm(o) in answer for o in options):
        problems.append(f"answer has none of {options}")
    for bad in case.get("expect_none", []):
        if _norm(bad) in answer:
            problems.append(f"answer contains forbidden text '{bad}'")
    return problems


def run_case(llm, conn, tools, business, case: dict, session_id: str):
    """Run a case. Messages in case["turns"] are sent first, in the same session; only the last reply is checked."""
    for earlier in case.get("turns", []):
        history = load_history(conn, business["id"], session_id)
        reply = run_agent(llm, tools, business["name"], business["type"], earlier, history=history)
        save_turn(conn, business["id"], session_id, earlier, reply.answer)
    history = load_history(conn, business["id"], session_id)
    return run_agent(llm, tools, business["name"], business["type"], case["message"], history=history)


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
    ap.add_argument("--tag", help="run only cases with this tag, e.g. hard")
    ap.add_argument("--ids", help="comma-separated case ids to run, e.g. h_empty_input,h_vague_oil")
    ap.add_argument("--out", default=str(OUT_DIR))
    args = ap.parse_args()

    llm = make_llm(args.llm)
    conn = connect(":memory:")
    seed(conn)
    cases = json.loads(CASES_FILE.read_text(encoding="utf-8"))
    if args.ids:
        wanted = set(args.ids.split(","))
        cases = [c for c in cases if c["id"] in wanted]
    if args.tag:
        cases = [c for c in cases if c.get("tag") == args.tag]

    case_summaries, total_runs, total_pass, total_api_errors = [], 0, 0, 0
    for case in cases:
        business = get_business(conn, case["business_id"])
        tools = ShopTools(conn, business["id"])
        passes, failures, api_errors = 0, [], []
        for run_no in range(1, args.repeats + 1):
            try:
                result = run_case(llm, conn, tools, business, case, f"{case['id']}-{run_no}")
            except LLMError as exc:  # API unreachable or refused: not the agent's fault, counted separately
                api_errors.append({"run": run_no, "error": str(exc)[:300]})
                continue
            problems = check(case, result)
            if problems:
                failures.append({"run": run_no, "problems": problems, "answer": result.answer,
                                 "tools": [{"tool": t["tool"], "input": t["input"]} for t in result.tool_calls]})
            else:
                passes += 1
        valid = args.repeats - len(api_errors)  # runs where the model actually answered
        total_runs += valid
        total_pass += passes
        total_api_errors += len(api_errors)
        case_summaries.append({
            "id": case["id"], "business_id": case["business_id"], "message": case["message"],
            "runs": args.repeats, "valid_runs": valid, "api_errors": len(api_errors), "passes": passes,
            "pass_rate": passes / valid if valid else 0.0, "failures": failures, "api_error_details": api_errors,
        })
        rate = f"{passes}/{valid}" if valid else "n/a"
        print(f"{rate:>4}  {case['id']}" + (f"   [{len(api_errors)} API error(s)]" if api_errors else ""))

    summary = {
        "llm": args.llm,
        "model": getattr(llm, "model", "offline-demo (not a real model)"),
        "repeats": args.repeats,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "overall_pass_rate": total_pass / total_runs if total_runs else 0.0,
        "valid_runs": total_runs,
        "api_errors": total_api_errors,
        "cases": case_summaries,
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    draw_chart(summary, out / "pass_rates.png", f"Eval pass rates ({summary['model']}, {args.repeats} runs each)")
    print(f"\nOverall: {total_pass}/{total_runs} = {summary['overall_pass_rate'] * 100:.0f}%  (valid runs only)")
    print(f"API errors (excluded from pass rates): {total_api_errors}")
    print(f"Saved {out / 'results.json'} and {out / 'pass_rates.png'}")
    if args.llm == "offline":
        print("NOTE: offline mode is not a real model. These numbers only prove the harness runs.")


if __name__ == "__main__":
    main()
