\
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from agent import ReActAgent

BENCHMARK_TASKS = [
    "What fraction of Japan's population is Taiwan's population as of 2025?",
    "Compare the main display specs of iPhone 15 and Samsung S24.",
    'Who is the CEO of the startup "Morphic" AI search?',
]


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def save_trace(output_dir: Path, name: str, trace_text: str) -> Path:
    ensure_dir(output_dir)
    path = output_dir / name
    path.write_text(trace_text, encoding="utf-8")
    return path


def print_banner(title: str) -> None:
    print("=" * 80)
    print(title)
    print("=" * 80)


def run_benchmark(save_dir: str = "runs") -> None:
    agent = ReActAgent()  # same instance for all three tasks
    output_dir = Path(save_dir)
    ensure_dir(output_dir)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    for idx, task in enumerate(BENCHMARK_TASKS, start=1):
        print_banner(f"Task {idx}")
        print(f"Question: {task}\n")
        trace = agent.execute(task)
        text = trace.to_pretty_text()
        print(text)
        save_trace(output_dir, f"{timestamp}_task{idx}.txt", text)

    summary_lines = [
        "Benchmark complete.",
        f"Saved trace files to: {output_dir.resolve()}",
        "",
        "Tip: paste these traces into report.pdf / report_source.md.",
    ]
    summary_text = "\n".join(summary_lines)
    print(summary_text)
    save_trace(output_dir, f"{timestamp}_summary.txt", summary_text)


def run_single_question(question: str, save_dir: str = "runs") -> None:
    agent = ReActAgent()
    output_dir = Path(save_dir)
    ensure_dir(output_dir)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    print_banner("Custom Question")
    print(f"Question: {question}\n")
    trace = agent.execute(question)
    text = trace.to_pretty_text()
    print(text)
    save_trace(output_dir, f"{timestamp}_custom.txt", text)
    print(f"Saved trace to: {output_dir.resolve()}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Assignment 2 ReAct Agent.")
    parser.add_argument("--benchmark", action="store_true", help="Run the 3 required tasks.")
    parser.add_argument("--ask", type=str, default="", help="Run one custom question.")
    parser.add_argument(
        "--save-dir",
        type=str,
        default="runs",
        help="Directory where traces will be saved.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.benchmark:
        run_benchmark(save_dir=args.save_dir)
        return

    if args.ask.strip():
        run_single_question(args.ask.strip(), save_dir=args.save_dir)
        return

    print("Nothing to run.")
    print('Use --benchmark or --ask "your question".')


if __name__ == "__main__":
    main()
