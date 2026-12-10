"""Render one run as a standalone HTML report.

The report has to survive being mailed to someone: no external stylesheet, no
script, no web font. Charts are drawn as inline SVG from the same medians the
JSON summary carries, so the file works offline and stays readable in a text
diff.
"""

import html
from datetime import datetime


def _escape(value) -> str:
    """Escape a value for text content."""

    return html.escape("" if value is None else str(value))


def _number(value, digits=1, missing="—") -> str:
    """Format a number, keeping missing values visibly missing."""

    if value is None:

        return missing

    try:

        return f"{float(value):.{digits}f}"

    except (TypeError, ValueError):

        return missing


def _rate_zh(value) -> str:
    """A qualifying share reads better as a percentage than as a ratio."""

    if not isinstance(value, (int, float)):

        return "—"

    return f"{value * 100:.0f}%"


def _median(metric) -> float | None:
    """Read the median out of one aggregated metric object."""

    if not isinstance(metric, dict):

        return None

    value = metric.get("median")

    return value if isinstance(value, (int, float)) else None


def _line_chart(
    series: list[tuple[str, list[float | None]]],
    labels: list[str],
    *,
    unit: str,
    log: bool = False,
    width: int = 520,
    height: int = 220,
) -> str:
    """Draw one line chart as inline SVG.

    Dashed series are used for the second metric, matching the interface: the
    report never relies on colour alone to tell two lines apart.
    """

    pad_left, pad_right, pad_top, pad_bottom = 46, 16, 26, 34

    plot_w = width - pad_left - pad_right

    plot_h = height - pad_top - pad_bottom

    values = [
        value
        for _, points in series
        for value in points
        if value is not None
    ]

    if not values or not labels:

        return (
            '<p class="empty">没有可画的数据。</p>'
        )

    if log:

        positives = [value for value in values if value > 0]

        low = min(positives) if positives else 1.0

        high = max(positives) if positives else 2.0

    else:

        low, high = min(values), max(values)

    if high <= low:

        high = low + 1.0

    def scale_y(value: float) -> float:

        if log:

            import math

            return pad_top + plot_h - (
                (math.log10(max(value, low * 0.999)) - math.log10(low))
                / (math.log10(high) - math.log10(low))
                * plot_h
            )

        return pad_top + plot_h - (value - low) / (high - low) * plot_h

    step = plot_w / max(len(labels) - 1, 1)

    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="{_escape(unit)} chart" class="chart">',
        f'<line x1="{pad_left}" y1="{pad_top + plot_h}" '
        f'x2="{width - pad_right}" y2="{pad_top + plot_h}" class="axis"/>',
        f'<line x1="{pad_left}" y1="{pad_top}" x2="{pad_left}" '
        f'y2="{pad_top + plot_h}" class="axis"/>',
        f'<text x="6" y="{pad_top + 4}" class="tick">{_escape(_number(high))}</text>',
        f'<text x="6" y="{pad_top + plot_h}" class="tick">{_escape(_number(low))}</text>',
    ]

    for index, label in enumerate(labels):

        x = pad_left + index * step

        parts.append(
            f'<text x="{x:.1f}" y="{height - 12}" class="tick" '
            f'text-anchor="middle">{_escape(label)}</text>'
        )

    for position, (name, points) in enumerate(series):

        drawn = [
            (pad_left + index * step, scale_y(value))
            for index, value in enumerate(points)
            if value is not None
        ]

        if len(drawn) < 2:

            continue

        path = " ".join(
            f"{x:.1f},{y:.1f}" for x, y in drawn
        )

        dash = ' stroke-dasharray="5 4"' if position else ""

        parts.append(
            f'<polyline points="{path}" class="line{ " alt" if position else "" }"'
            f'{dash}/>'
        )

        for x, y in drawn:

            parts.append(
                f'<rect x="{x - 2.5:.1f}" y="{y - 2.5:.1f}" width="5" '
                f'height="5" class="dot{ " alt" if position else "" }"/>'
            )

    legend = " ／ ".join(_escape(name) for name, _ in series)

    parts.append(
        f'<text x="{pad_left}" y="11" class="legend">{legend}</text>'
    )

    parts.append("</svg>")

    return "".join(parts)


def _sweep_section(summary: dict) -> str:
    """Table plus two charts for a sweep summary."""

    groups = summary.get("groups") or []

    if not groups:

        return '<p class="empty">这次扫描没有分组结果。</p>'

    labels = [str(group.get("concurrency")) for group in groups]

    throughput = [_median(group.get("output_tokens_per_second")) for group in groups]

    goodput = [
        _median((group.get("goodput") or {}).get("tokens_per_second"))
        if group.get("goodput")
        else None
        for group in groups
    ]

    ttft = [_median(group.get("ttft_mean_ms")) for group in groups]

    tpot = [_median(group.get("tpot_mean_ms")) for group in groups]

    rows = []

    for group in groups:

        detail = group.get("goodput")

        rows.append(
            "<tr>"
            f"<td>{_escape(group.get('concurrency'))}</td>"
            f"<td>{_escape(group.get('rounds'))}</td>"
            f"<td>{_escape(group.get('successful_requests'))}/"
            f"{_escape(group.get('total_requests'))}</td>"
            f"<td>{_number(_median(group.get('output_tokens_per_second')), 2)}</td>"
            f"<td>{_number(_median(group.get('ttft_mean_ms')), 0)}</td>"
            f"<td>{_number(_median(group.get('tpot_mean_ms')), 1)}</td>"
            f"<td>{_number(_median(group.get('latency_median_ms')), 0)}</td>"
            f"<td>{_number(_median(group.get('latency_p95_ms')), 0)}</td>"
            f"<td>{_number(_median((detail or {}).get('tokens_per_second')), 2)}</td>"
            f"<td>{_rate_zh((detail or {}).get('qualifying_rate'))}</td>"
            "</tr>"
        )

    has_goodput = any(value is not None for value in goodput)

    series_a = [("原始吞吐 tok/s", throughput)]

    if has_goodput:

        series_a.append(("goodput tok/s", goodput))

    return f"""
<section>
  <h2>各并发档位</h2>
  <table>
    <thead><tr>
      <th>并发</th><th>轮数</th><th>成功</th><th>吞吐 tok/s</th>
      <th>TTFT ms</th><th>TPOT ms</th><th>延迟中位 ms</th><th>延迟 P95 ms</th>
      <th>goodput</th><th>合格率</th>
    </tr></thead>
    <tbody>{''.join(rows)}</tbody>
  </table>
  <div class="charts">
    <figure>{_line_chart(series_a, labels, unit="吞吐")}
      <figcaption>吞吐随并发度的变化</figcaption></figure>
    <figure>{_line_chart([("TTFT", ttft), ("TPOT", tpot)], labels, unit="延迟", log=True)}
      <figcaption>首字与每 token 耗时（对数轴）</figcaption></figure>
  </div>
</section>"""


def _startup_section(summary: dict) -> str:
    """Ledger for one startup measurement."""

    cold = summary.get("cold")

    cold_text = "未知" if cold is None else ("是" if cold else "否")

    rows = [
        ("冷启动", cold_text),
        ("服务就绪", f"{_number(summary.get('ready_s'), 3)} s"),
        ("首字", f"{_number(summary.get('first_token_ms'), 1)} ms"),
        ("服务端加载", f"{_number(summary.get('load_ms'), 1)} ms"),
        ("是否卸载过", f"{_number(summary.get('unload_s'), 3)} s"),
    ]

    notes = summary.get("notes") or []

    body = "".join(
        f"<tr><th>{_escape(key)}</th><td>{_escape(value)}</td></tr>"
        for key, value in rows
    )

    note_html = (
        "<ul>" + "".join(f"<li>{_escape(note)}</li>" for note in notes) + "</ul>"
        if notes
        else ""
    )

    return f"""
<section>
  <h2>启动测量</h2>
  <table class="ledger"><tbody>{body}</tbody></table>
  {note_html}
</section>"""


def _context_section(run: dict, summary: dict, environment: dict) -> str:
    """What the numbers were measured on, and what would break a comparison."""

    config = run.get("config") or {}

    started = (environment or {}).get("started") or {}

    gpus = started.get("gpus") or []

    first_gpu = gpus[0] if gpus and isinstance(gpus[0], dict) else {}

    notes = list(started.get("notes") or [])

    rows = [
        ("模型", config.get("model") or summary.get("model")),
        ("协议", config.get("provider") or summary.get("provider")),
        ("部署标签", config.get("deployment") or summary.get("deployment")),
        ("服务端并行度", config.get("server_parallel")),
        ("GPU", first_gpu.get("name")),
        ("驱动", first_gpu.get("driver_version")),
        ("服务地址", run.get("base_url")),
        ("结果目录", run.get("folder")),
    ]

    slo = config.get("slo") or summary.get("slo")

    if isinstance(slo, dict):

        rows.append((
            "goodput 目标",
            f"TTFT ≤ {_number(slo.get('ttft_ms'), 0)} ms / "
            f"TPOT ≤ {_number(slo.get('tpot_ms'), 0)} ms / "
            f"成功率 ≥ {_number(slo.get('success_rate'), 2)}",
        ))

    body = "".join(
        f"<tr><th>{_escape(key)}</th><td>{_escape(value if value not in (None, '') else '未记录')}</td></tr>"
        for key, value in rows
    )

    note_html = (
        "<p class=\"note\">快照备注：" + _escape("；".join(notes)) + "</p>"
        if notes
        else ""
    )

    return f"""
<section>
  <h2>测量条件</h2>
  <table class="ledger"><tbody>{body}</tbody></table>
  {note_html}
</section>"""


STYLE = """
:root { color-scheme: light; }
* { box-sizing: border-box; }
body {
  margin: 0; padding: 32px 28px 56px; max-width: 60rem; margin-inline: auto;
  background: #F4F4F2; color: #161616;
  font: 14px/1.65 "Noto Sans SC", "Microsoft YaHei", system-ui, sans-serif;
}
h1 { font-size: 22px; margin: 0 0 4px; letter-spacing: .01em; }
h2 {
  font-size: 12px; letter-spacing: .14em; text-transform: uppercase;
  color: #6b6b6b; font-weight: 600; margin: 30px 0 10px;
  border-top: 1px solid #d8d8d4; padding-top: 14px;
}
.sub { color: #6b6b6b; margin: 0 0 6px; font-size: 13px; }
table { width: 100%; border-collapse: collapse; font-size: 13px; }
th, td { text-align: left; padding: 7px 8px; border-bottom: 1px solid #d8d8d4; }
thead th { font-size: 11px; letter-spacing: .1em; text-transform: uppercase; color: #6b6b6b; }
td { font-variant-numeric: tabular-nums; }
.ledger th { width: 10rem; color: #6b6b6b; font-weight: 400; }
.charts { display: grid; grid-template-columns: repeat(auto-fit, minmax(20rem, 1fr)); gap: 20px; }
figure { margin: 18px 0 0; }
figcaption { font-size: 12px; color: #6b6b6b; margin-top: 6px; }
.chart { width: 100%; height: auto; }
.axis { stroke: #161616; stroke-width: 1; }
.tick { font-size: 10px; fill: #6b6b6b; font-family: inherit; }
.legend { font-size: 10px; fill: #6b6b6b; letter-spacing: .08em; }
.line { fill: none; stroke: #161616; stroke-width: 2; }
.line.alt { stroke-width: 1.5; stroke-dasharray: 5 4; }
.dot { fill: #161616; }
.dot.alt { fill: #8a8a8a; }
.empty, .note { color: #6b6b6b; font-size: 12px; }
footer { margin-top: 34px; border-top: 1px solid #d8d8d4; padding-top: 12px;
         color: #6b6b6b; font-size: 12px; }
"""


def render_report(
    *,
    run: dict,
    summary: dict,
    environment: dict | None = None,
) -> str:
    """
    Build one self-contained HTML report.

    Args:
        run: The stored run row, including its configuration.
        summary: Parsed ``summary.json`` or ``startup.json``.
        environment: Parsed ``environment.json``, when the run saved one.

    Returns:
        A complete HTML document with no external references.
    """

    kind = run.get("kind", "sweep")

    body = (
        _sweep_section(summary)
        if kind == "sweep"
        else _startup_section(summary)
    )

    title = f"{run.get('name', 'run')} · {'并发扫描' if kind == 'sweep' else '启动测量'}"

    generated = datetime.now().strftime("%Y-%m-%d %H:%M")

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_escape(title)}</title>
<style>{STYLE}</style>
</head>
<body>
<h1>{_escape(title)}</h1>
<p class="sub">任务 {_escape(run.get('id'))} · 创建于 {_escape(run.get('created_at'))}
 · 状态 {_escape(run.get('status'))}</p>
{body}
{_context_section(run, summary, environment or {})}
<footer>由 LLM-Bench 生成于 {_escape(generated)}。报告中每个数字都可在同目录的
 JSON 文件里复核；阈值与并行度决定数字的含义，引用时请一并给出。</footer>
</body>
</html>
"""
