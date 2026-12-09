import argparse
import json
from pathlib import Path


def read_summary(folder: Path, concurrency: int) -> dict:
    path = folder / f"c{concurrency}_formal.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    return report["summary"]


def relative_change(baseline: float, measured: float) -> float | None:
    if baseline == 0:
        return None
    return (measured - baseline) / baseline


def print_comparison(folder: Path):
    c1 = read_summary(folder, 1)
    c2 = read_summary(folder, 2)
    rows = (
        ("Output (tokens/s)", c1["output_tokens_per_second"], c2["output_tokens_per_second"]),
        ("Mean TTFT (ms)", c1["ttft"]["mean"], c2["ttft"]["mean"]),
        ("Mean latency (ms)", c1["client_duration"]["mean"], c2["client_duration"]["mean"]),
    )

    print(f"Results: {folder}")
    print(f"{'Metric':<20} {'Concurrency 1':>14} {'Concurrency 2':>14} {'Change':>12}")
    for label, baseline, measured in rows:
        left = "N/A" if baseline is None else f"{baseline:.3f}"
        right = "N/A" if measured is None else f"{measured:.3f}"

        change = None
        if baseline is not None and measured is not None:
            change = relative_change(baseline, measured)

        change_text = "N/A" if change is None else f"{change:+.2%}"
        print(f"{label:<20} {left:>14} {right:>14} {change_text:>12}")


def main():
    parser = argparse.ArgumentParser(description="Compare benchmark rounds.")
    parser.add_argument("folders", type=Path, nargs="+", metavar="FOLDER")
    args = parser.parse_args()
    for index, folder in enumerate(args.folders):
        if index:
            print()
        print_comparison(folder)


if __name__ == "__main__":
    main()
