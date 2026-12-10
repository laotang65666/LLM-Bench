#!/usr/bin/env python3
"""Plot the results of one concurrency sweep produced by LLM-Bench.

Input: a sweep result directory holding four fixed files.

    config.json   run configuration (read for the plot title only)
    summary.json  per-concurrency aggregates; every entry of "groups" is one
                  concurrency level and carries metric objects shaped like
                  {"count": n, "median": x, "min": a, "max": b}.  Any count may
                  be 0 with median/min/max null; such metrics are skipped.
    rounds.json   ordered per-round records, each with a "warmup" and a
                  "formal" block whose "results" list holds one record per
                  request (timing, started_at, finished_at, success, ...).
    gpu.csv       one row per GPU sample, tagged with round_index; numeric
                  cells may be empty strings and are then ignored.

Output: four PNG files at 300 dpi, written to <sweep dir>/figures unless
--out overrides the location.

    01_throughput.png           output tokens/s vs concurrency (median + min/max)
    02_latency_ttft_tpot.png    TTFT medians on a log y axis and TPOT medians on
                                a linear y axis (their value spans differ widely)
    03_latency_percentiles.png  request latency median and P95 vs concurrency
    04_timeline.png             per-request spans plus GPU utilization per round

Usage:
    python plot_sweep.py <sweep-result-dir> [--out <figure-dir>]

Time alignment: rounds.json holds timezone-aware ISO timestamps while gpu.csv
holds naive local wall-clock strings.  Both are produced on the same host, so
timestamps are compared after dropping the UTC offset (see parse_iso_local)
instead of being converted between zones.
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

FIG_DPI = 300
GPU_TS_FORMATS = (
    "%Y/%m/%d %H:%M:%S.%f",
    "%Y/%m/%d %H:%M:%S",
    "%Y-%m-%d %H:%M:%S.%f",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%dT%H:%M:%S.%f",
    "%Y-%m-%dT%H:%M:%S",
)
COLOR_MEDIAN = "#1f5fa8"
COLOR_SECOND = "#b5651d"
COLOR_FAIL = "#c62828"
COLOR_GPU = "#e07b00"
# Distinct colors per GPU when a host exposes more than one card
GPU_COLORS = ("#e07b00", "#7b4fbf", "#1f9d8f", "#b03a55")


# --------------------------------------------------------------------------- #
# Loading helpers
# --------------------------------------------------------------------------- #
def safe_float(value):
    """Coerce a JSON or CSV scalar to float; return None when unusable."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            number = float(text)
        except ValueError:
            return None
    else:
        return None
    return None if number != number else number  # drop NaN


def load_json(path):
    """Return the parsed JSON object, or None when the file is absent/invalid."""
    try:
        with path.open(encoding="utf-8-sig") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def parse_iso_local(value):
    """Parse an ISO-8601 string and return a naive datetime with the offset dropped.

    Time alignment assumption: rounds.json timestamps are timezone-aware while
    gpu.csv timestamps are naive local strings from the same machine, so the
    offset is stripped rather than converted.  Subtracting two timestamps parsed
    by this helper therefore yields the local wall-clock difference.
    """
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    return parsed.replace(tzinfo=None)


def parse_gpu_timestamp(value):
    """Parse a gpu.csv timestamp (naive local time) into a naive datetime."""
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    for fmt in GPU_TS_FORMATS:
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    return None


def load_gpu_samples(path):
    """Map (round_index, gpu_index) -> sorted [(naive local datetime, util_pct), ...].

    Keying on the pair keeps a multi-GPU host from collapsing two cards into
    one misleading utilization line.
    """
    samples = {}
    if not path.is_file():
        return samples
    try:
        handle = path.open(newline="", encoding="utf-8-sig")
    except OSError:
        return samples
    with handle:
        try:
            rows = list(csv.DictReader(handle))
        except (OSError, csv.Error):
            return samples
    for row in rows:
        if not isinstance(row, dict):
            continue
        util = safe_float(row.get("utilization_pct"))
        stamp = parse_gpu_timestamp(row.get("timestamp"))
        key = safe_float(row.get("round_index"))
        if util is None or stamp is None or key is None:
            continue
        gpu = safe_float(row.get("gpu_index"))
        samples.setdefault((int(key), int(gpu) if gpu is not None else None), []).append(
            (stamp, util)
        )
    for series in samples.values():
        series.sort(key=lambda item: item[0])
    return samples


def summary_groups(summary):
    """Return the usable group list from summary.json."""
    groups = summary.get("groups") if isinstance(summary, dict) else None
    if not isinstance(groups, list):
        return []
    return [group for group in groups if isinstance(group, dict)]


def metric_points(groups, key):
    """Collect (concurrency, median, min, max) per group, skipping empty metrics."""
    points = []
    for group in groups or []:
        if not isinstance(group, dict):
            continue
        metric = group.get(key)
        concurrency = safe_float(group.get("concurrency"))
        if not isinstance(metric, dict) or concurrency is None:
            continue
        if safe_float(metric.get("count")) == 0.0:
            continue
        median = safe_float(metric.get("median"))
        if median is None:
            continue
        points.append(
            (concurrency, median, safe_float(metric.get("min")), safe_float(metric.get("max")))
        )
    points.sort(key=lambda item: item[0])
    return points


def error_bars(points, log_scale=False):
    """Build asymmetric yerr from min/max; keep a zero-length whisker zero."""
    lower, upper = [], []
    for _, median, low, high in points:
        down = median - low if low is not None else 0.0
        up = high - median if high is not None else 0.0
        if log_scale:
            # A log axis cannot render a non-positive lower bound, so only a
            # crossing whisker is clamped. Nothing is invented for zero spread.
            down = max(0.0, min(down, median * 0.999))
            up = max(up, 0.0)
        else:
            down = max(down, 0.0)
            up = max(up, 0.0)
        lower.append(down)
        upper.append(up)
    return lower, upper


# --------------------------------------------------------------------------- #
# Drawing helpers
# --------------------------------------------------------------------------- #
def format_value(value):
    """Pick a readable number format for an in-plot annotation."""
    magnitude = abs(value)
    if magnitude >= 1000.0:
        return f"{value:.0f}"
    if magnitude >= 100.0:
        return f"{value:.1f}"
    if magnitude >= 1.0:
        return f"{value:.2f}"
    return f"{value:.3f}"


def empty_message(ax, message):
    """Render a placeholder panel for a figure that has no usable data."""
    ax.set_axis_off()
    ax.text(0.5, 0.5, message, transform=ax.transAxes, ha="center", va="center",
            fontsize=11, color="#888888")


def style_axes(ax, title, xlabel, ylabel):
    """Apply shared axis cosmetics."""
    ax.set_title(title, fontsize=11)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.grid(True, which="major", linestyle=":", linewidth=0.7, alpha=0.6)
    ax.tick_params(labelsize=9)


def plain_number(value, _position=None):
    """Format a tick value without exponent notation."""
    return f"{value:g}"


def nice_step(span, intervals):
    """Pick a 1/2/2.5/5 x 10^k step that splits `span` into at most `intervals` gaps."""
    if span <= 0.0:
        return 1.0
    raw = span / max(intervals, 1)
    magnitude = 1.0
    while magnitude * 10.0 <= raw:
        magnitude *= 10.0
    while magnitude > raw:
        magnitude /= 10.0
    for multiple in (1.0, 2.0, 2.5, 5.0):
        if span / (magnitude * multiple) <= intervals:
            return magnitude * multiple
    return magnitude * 10.0


def round_ticks(low, high, intervals=5):
    """Return round tick values covering [low, high]."""
    if not 0.0 < low <= high:
        return []
    step = nice_step(high - low, intervals)
    start = -(-low // step)  # ceil(low / step) for positive values
    ticks = []
    value = start * step
    while value <= high * (1.0 + 1e-9) and len(ticks) < 10:
        if value > 0:
            ticks.append(round(value, 10))
        value += step
    return ticks


def decorate_log_axis(ax, points):
    """Give a log y axis plain-number ticks and tight, padded limits.

    A log axis over a narrow value range (TPOT moves only a few percent) makes
    matplotlib fall back to sub-decade scientific labels, so the ticks are
    derived from the medians and the labels are formatted plainly.
    """
    lows = [point[2] if point[2] is not None and point[2] > 0 else point[1]
            for point in points]
    highs = [point[3] if point[3] is not None and point[3] > 0 else point[1]
             for point in points]
    medians = [point[1] for point in points]
    low, high = min(lows), max(highs)
    if high <= low:
        low, high = low / 1.35, high * 1.35
    span = high - low
    if high < low * 3.0:
        # Narrow range (e.g. TPOT): pad proportionally, otherwise log padding
        # squeezes the few ticks into an unreadable stack.
        ax.set_ylim(max(low - span * 0.12, low * 0.45), high + span * 0.15)
    else:
        # Wide range (e.g. TTFT): pad multiplicatively so both ends stay visible.
        ax.set_ylim(low / 1.30, high * 1.32)
    ticks = round_ticks(min(medians), max(medians))
    if ticks:
        ax.set_yticks(ticks)
    ax.yaxis.set_major_formatter(FuncFormatter(plain_number))
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda value, _pos: ""))


def draw_series(ax, points, label, color, log_scale=False, with_errors=True, unit="",
                annotation_offset=None):
    """Draw one median line with a min/max whisker set."""
    if not points:
        return
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    ax.errorbar(
        xs, ys,
        yerr=error_bars(points, log_scale) if with_errors else None,
        fmt="o-", color=color, ecolor="#8c8c8c", elinewidth=1.0, capsize=4,
        markersize=6, linewidth=1.8, label=label, zorder=3,
    )
    ax.set_xticks(xs)
    if log_scale:
        ax.set_yscale("log")
    ax.margins(x=0.10, y=0.18)
    if log_scale:
        decorate_log_axis(ax, points)
    for index, (x, y) in enumerate(zip(xs, ys)):
        if annotation_offset is not None:
            offset, align = annotation_offset, "center"
        elif len(xs) > 1 and index == 0:
            offset, align = (9, 6), "left"
        elif len(xs) > 1 and index == len(xs) - 1:
            offset, align = (-9, 6), "right"
        else:
            offset, align = (0, 9), "center"
        ax.annotate(format_value(y) + unit, (x, y), textcoords="offset points",
                    xytext=offset, ha=align, fontsize=8, color="#333333", zorder=5,
                    bbox=dict(boxstyle="round,pad=0.12", facecolor="white",
                              edgecolor="none", alpha=0.92))


def save_figure(fig, path):
    """Write one figure at the fixed DPI and release it."""
    fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Figure 1: throughput
# --------------------------------------------------------------------------- #
def plot_throughput(groups, path, title_suffix=""):
    """Median output tokens/s vs concurrency with min-max whiskers."""
    points = metric_points(groups, "output_tokens_per_second")
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    if not points:
        empty_message(ax, "no throughput samples (count == 0 or missing)")
    else:
        draw_series(ax, points, "median (whiskers: min-max over rounds)", COLOR_MEDIAN,
                    unit=" tok/s")
        ax.legend(fontsize=8, loc="best")
        style_axes(ax, f"Output throughput vs concurrency{title_suffix}",
                   "Concurrency", "Output tokens per second")
    save_figure(fig, path)


# --------------------------------------------------------------------------- #
# Figure 2: TTFT and TPOT
# --------------------------------------------------------------------------- #
def spread_note(points, unit=" ms"):
    """Describe the median range of a series for an in-panel scale hint."""
    if not points:
        return ""
    medians = [point[1] for point in points]
    low, high = min(medians), max(medians)
    if low <= 0:
        return ""
    growth = (high / low - 1.0) * 100.0
    return f"linear y-axis | median spread {low:.2f}-{high:.2f}{unit} ({growth:.1f}%)"


def plot_ttft_tpot(groups, path, title_suffix=""):
    """TTFT on a log y axis (spans decades) and TPOT on a linear y axis.

    TPOT moves only a few percent across concurrency levels, so a log axis
    would exaggerate its whiskers into an apparent order-of-magnitude swing;
    a linear axis keeps the magnitude honest and the panel carries a note
    saying so.
    """
    ttft = metric_points(groups, "ttft_mean_ms")
    tpot = metric_points(groups, "tpot_mean_ms")

    # A genuine zero cannot be drawn on a log axis; fall back to linear then
    log_scale = bool(ttft) and all(point[1] > 0 for point in ttft)
    ttft_label = (
        "TTFT (ms, log scale)" if log_scale else "TTFT (ms, linear scale)"
    )

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4))
    panels = (
        (axes[0], ttft, "TTFT median (whiskers: min-max)", COLOR_MEDIAN,
         ttft_label, log_scale, ""),
        (axes[1], tpot, "TPOT median (whiskers: min-max)", COLOR_SECOND,
         "TPOT (ms/token, linear scale)", False, spread_note(tpot, " ms/token")),
    )
    for ax, points, label, color, ylabel, log_scale, note in panels:
        title = ylabel.split(" (", 1)[0] + " vs concurrency" + title_suffix
        if not points:
            empty_message(ax, "no samples (count == 0 or missing)")
            ax.set_title(title, fontsize=11)
            continue
        draw_series(ax, points, label, color, log_scale=log_scale)
        ax.legend(fontsize=8, loc="best")
        style_axes(ax, title, "Concurrency", ylabel)
        if note:
            ax.text(0.02, 0.03, note, transform=ax.transAxes, ha="left", va="bottom",
                    fontsize=8, color="#555555", zorder=6,
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="white",
                              edgecolor="#cccccc", alpha=0.9))
    fig.tight_layout()
    save_figure(fig, path)


# --------------------------------------------------------------------------- #
# Figure 3: latency median and P95
# --------------------------------------------------------------------------- #
def plot_latency_percentiles(groups, path, title_suffix=""):
    """Median request latency and P95 (medians across rounds) vs concurrency.

    The first series is the median of each round's median latency. Older
    sweeps only recorded the round mean, so they fall back to it and the
    legend says which one is drawn.
    """
    median_points = metric_points(groups, "latency_median_ms")
    mean_points = metric_points(groups, "latency_mean_ms")
    p95_points = metric_points(groups, "latency_p95_ms")

    if median_points:
        first_points, first_label = median_points, "median request latency"
    else:
        first_points, first_label = mean_points, "mean request latency (legacy sweep)"

    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    if not first_points and not p95_points:
        empty_message(ax, "no latency samples (count == 0 or missing)")
    else:
        # Convert to seconds: request latencies here are tens of seconds.
        first_s = [(c, m / 1000.0, lo / 1000.0 if lo is not None else None,
                    hi / 1000.0 if hi is not None else None)
                   for c, m, lo, hi in first_points]
        p95_s = [(c, m / 1000.0, lo / 1000.0 if lo is not None else None,
                  hi / 1000.0 if hi is not None else None)
                 for c, m, lo, hi in p95_points]
        draw_series(ax, first_s, first_label, COLOR_MEDIAN, unit=" s",
                    annotation_offset=(26, -10))
        draw_series(ax, p95_s, "P95 request latency", COLOR_SECOND, unit=" s",
                    annotation_offset=(4, 12))
        ax.legend(fontsize=8, loc="best")
        style_axes(ax, f"Request latency median and P95 vs concurrency{title_suffix}",
                   "Concurrency", "Request latency (s)")
    save_figure(fig, path)


# --------------------------------------------------------------------------- #
# Figure 4: timeline
# --------------------------------------------------------------------------- #
def select_rounds(rounds):
    """Pick every round from the last repeat, or all rounds if repeats are absent."""
    usable = [item for item in rounds if isinstance(item, dict)]
    repeats = [safe_float(item.get("repeat")) for item in usable]
    repeats = [value for value in repeats if value is not None]
    repeat = max(repeats) if repeats else None
    if repeat is not None:
        usable = [item for item in usable if safe_float(item.get("repeat")) == repeat]
    usable.sort(key=lambda item: safe_float(item.get("index")) or 0.0)
    return usable, repeat


def round_start_time(round_obj):
    """Return the naive local start of a round, falling back to the formal block."""
    start = parse_iso_local(round_obj.get("started_at"))
    if start is not None:
        return start
    formal = round_obj.get("formal")
    if isinstance(formal, dict):
        return parse_iso_local(formal.get("started_at"))
    return None


def request_span(result):
    """Return (start, end) naive datetimes for one request, or None.

    Nothing is inferred from the round start: a request whose own timestamps
    are missing cannot be placed on the timeline, and drawing it at t=0 would
    claim it ran first.
    """
    start = parse_iso_local(result.get("started_at"))
    if start is None:
        return None
    end = parse_iso_local(result.get("finished_at"))
    if end is None:
        timing = result.get("timing")
        duration_ms = safe_float(timing.get("client_duration_ms")) if isinstance(timing, dict) else None
        if duration_ms is not None:
            end = start + timedelta(milliseconds=duration_ms)
    if end is None or end < start:
        return start, start
    return start, end


def draw_round(ax, round_obj, gpu_map):
    """Draw request spans for one round plus its GPU utilization curves.

    Returns the largest positive x (seconds since round start), or None.
    """
    start = round_start_time(round_obj)
    if start is None:
        empty_message(ax, "round has no usable start timestamp")
        return None
    formal = round_obj.get("formal") if isinstance(round_obj.get("formal"), dict) else {}
    results = formal.get("results") if isinstance(formal.get("results"), list) else []
    span_max = 0.0
    bars = 0
    skipped = 0
    for index, result in enumerate(results):
        if not isinstance(result, dict):
            skipped += 1
            continue
        span = request_span(result)
        if span is None:
            skipped += 1
            continue
        begin, finish = span
        left = (begin - start).total_seconds()
        width = (finish - start).total_seconds() - left
        failed = bool(result.get("error_type")) or result.get("success") is False
        color = COLOR_FAIL if failed else COLOR_MEDIAN
        if width > 0.01:
            ax.barh(index, width, left=left, height=0.62,
                    color=color, alpha=0.85 if failed else 0.75,
                    edgecolor="none", zorder=2)
        else:
            # A sub-10 ms request keeps its true duration as a tick mark
            ax.plot([left], [index], marker="|", color=color, markersize=7,
                    markeredgewidth=1.6, zorder=3)
            width = 0.0
        if failed:
            label = str(result.get("error_type") or "failed")
            ax.annotate(label, (left + width, index), xytext=(4, 0),
                        textcoords="offset points", va="center", fontsize=7,
                        color=COLOR_FAIL)
        span_max = max(span_max, left + width)
        bars += 1
    if bars:
        ax.set_yticks(range(bars))
        ax.set_yticklabels([str(i) for i in range(bars)], fontsize=8)
        ax.set_ylabel("request", fontsize=9)
    else:
        ax.text(0.5, 0.5, "no formal requests", transform=ax.transAxes,
                ha="center", va="center", fontsize=9, color="#888888")
    if skipped:
        ax.text(0.5, -0.16, f"{skipped} request(s) without timestamps not drawn",
                transform=ax.transAxes, ha="center", va="top", fontsize=7,
                color="#888888")
    ax.invert_yaxis()
    ax.grid(True, which="major", axis="x", linestyle=":", linewidth=0.7, alpha=0.6)

    # One line per GPU: a two-card host must not look like one wild curve
    round_index = safe_float(round_obj.get("index"))
    series = []
    if round_index is not None:
        series = sorted(
            ((gpu, values) for (rid, gpu), values in gpu_map.items()
             if rid == int(round_index) and values),
            key=lambda item: (item[0] is None, item[0]),
        )
    if series:
        twin = ax.twinx()
        for position, (gpu, values) in enumerate(series):
            xs = [(stamp - start).total_seconds() for stamp, _ in values]
            ys = [util for _, util in values]
            twin.plot(xs, ys, linewidth=1.0, alpha=0.9, zorder=4,
                      color=GPU_COLORS[position % len(GPU_COLORS)],
                      label=f"GPU {gpu}" if gpu is not None else "GPU unknown")
            span_max = max(span_max, max(xs))
        twin.set_ylim(-3.0, 105.0)
        twin.set_ylabel("GPU util (%)", fontsize=9, color=COLOR_GPU)
        twin.tick_params(axis="y", labelsize=8, colors=COLOR_GPU)
        if len(series) > 1 or series[0][0] is None:
            twin.legend(fontsize=7, loc="lower right")
    else:
        ax.text(0.995, 0.06, "no GPU samples for this round", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=8, color="#888888")

    concurrency = safe_float(formal.get("concurrency"))
    if concurrency is None:
        concurrency = safe_float(round_obj.get("concurrency"))
    repeat = safe_float(round_obj.get("repeat"))
    parts = [f"round {int(round_index) if round_index is not None else '?'}"]
    if concurrency is not None:
        parts.append(f"concurrency {int(concurrency)}")
    if repeat is not None:
        parts.append(f"repeat {int(repeat)}")
    if series:
        parts.append(
            f"{sum(len(values) for _, values in series)} GPU samples"
        )
    ax.set_title("  |  ".join(parts), fontsize=10)
    return span_max if span_max > 0 else None


def plot_timeline(rounds_doc, gpu_map, path):
    """Per-request horizontal spans with GPU utilization overlay, shared x axis."""
    rounds = rounds_doc.get("rounds") if isinstance(rounds_doc, dict) else None
    rounds = rounds if isinstance(rounds, list) else []
    selected, repeat = select_rounds(rounds)
    if not selected:
        fig, ax = plt.subplots(figsize=(9.0, 3.4))
        empty_message(ax, "no round records found in rounds.json")
        save_figure(fig, path)
        return

    fig, grid = plt.subplots(len(selected), 1, squeeze=False, sharex=True,
                             figsize=(11.0, 2.55 * len(selected) + 1.1))
    axes = [row[0] for row in grid]
    span_max = 0.0
    for ax, round_obj in zip(axes, selected):
        result = draw_round(ax, round_obj, gpu_map)
        if result is not None:
            span_max = max(span_max, result)

    for ax in axes[:-1]:
        ax.tick_params(labelbottom=False)
    axes[-1].set_xlabel("Seconds since round start (s, local wall clock)", fontsize=10)
    if span_max > 0:
        axes[-1].set_xlim(0.0, span_max * 1.03 + 0.2)

    handles = [
        Patch(facecolor=COLOR_MEDIAN, alpha=0.75, label="formal request"),
        Patch(facecolor=COLOR_FAIL, alpha=0.85, label="failed request"),
        Line2D([0], [0], color=COLOR_GPU, linewidth=1.4, label="GPU utilization (right axis)"),
    ]
    axes[0].legend(handles=handles, fontsize=8, loc="upper right")
    suffix = f" (repeat {int(repeat)})" if repeat is not None else ""
    fig.suptitle(f"Request timeline and GPU load per round{suffix}", fontsize=12)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    save_figure(fig, path)


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def build_figures(sweep_dir, out_dir):
    """Read one sweep directory and write all four figures; return their paths."""
    config = load_json(sweep_dir / "config.json") or {}
    summary = load_json(sweep_dir / "summary.json") or {}
    rounds_doc = load_json(sweep_dir / "rounds.json") or {}
    gpu_map = load_gpu_samples(sweep_dir / "gpu.csv")

    groups = summary_groups(summary)
    rounds = rounds_doc.get("rounds") if isinstance(rounds_doc.get("rounds"), list) else []
    title_suffix = ""
    if isinstance(config.get("model"), str) and config["model"]:
        title_suffix = f"\n{config['model']}"
        if isinstance(config.get("name"), str) and config["name"]:
            title_suffix += f" ({config['name']})"

    out_dir.mkdir(parents=True, exist_ok=True)
    targets = [
        out_dir / "01_throughput.png",
        out_dir / "02_latency_ttft_tpot.png",
        out_dir / "03_latency_percentiles.png",
        out_dir / "04_timeline.png",
    ]
    plot_throughput(groups, targets[0], title_suffix)
    plot_ttft_tpot(groups, targets[1], title_suffix)
    plot_latency_percentiles(groups, targets[2], title_suffix)
    plot_timeline(rounds_doc, gpu_map, targets[3])

    usable_rounds = [item for item in rounds if isinstance(item, dict)]
    gpu_total = sum(len(series) for series in gpu_map.values())
    round_ids = {rid for rid, _ in gpu_map}
    gpu_ids = {gid for _, gid in gpu_map}
    print(f"sweep dir          : {sweep_dir}")
    print(f"groups plotted     : {len(groups)}")
    print(f"rounds in json     : {len(usable_rounds)}")
    print(f"gpu samples loaded : {gpu_total} across {len(round_ids)} round id(s), "
          f"{len(gpu_ids)} gpu id(s)")
    for path in targets:
        size = path.stat().st_size if path.is_file() else 0
        print(f"  {path.name:<28} {size:>9} bytes")
    return targets


def main(argv=None):
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Plot LLM-Bench concurrency sweep results (four PNG figures)."
    )
    parser.add_argument("sweep_dir", type=Path, help="sweep result directory")
    parser.add_argument("--out", type=Path, default=None,
                        help="figure output directory (default: <sweep-dir>/figures)")
    args = parser.parse_args(argv)
    if not args.sweep_dir.is_dir():
        parser.error(f"sweep directory not found: {args.sweep_dir}")
    out_dir = args.out if args.out is not None else args.sweep_dir / "figures"
    build_figures(args.sweep_dir, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
