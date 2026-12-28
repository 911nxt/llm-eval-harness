"""Markdown summary and self-contained HTML leaderboard report generators."""

from __future__ import annotations

import html
from datetime import UTC, datetime

from llm_eval_harness.models import EvalRun, ModelRunSummary, RegressionGateReport


def _fmt_opt_pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1f}%"


def _fmt_opt_score(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def render_markdown_summary(run: EvalRun) -> str:
    """Render a GitHub PR / README Markdown leaderboard table for an EvalRun."""
    ordered = sorted(run.models, key=lambda m: (m.avg_score, m.accuracy_pct), reverse=True)
    lines = [
        (
            "| Model | Accuracy | Avg Score | JSON Validity | Faithfulness | "
            "Total Cost (USD) | Avg / p95 Latency |"
        ),
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m in ordered:
        lines.append(
            f"| **{m.model}** | {m.accuracy_pct:.1f}% ({m.passed_cases}/{m.total_cases}) | "
            f"{m.avg_score:.4f} | {_fmt_opt_pct(m.json_validity_pct)} | "
            f"{_fmt_opt_score(m.faithfulness_avg)} | "
            f"${m.total_cost_usd:.6f} | "
            f"{m.avg_latency_ms:.1f} / {m.p95_latency_ms:.1f} ms |"
        )
    return "\n".join(lines)


def _svg_bar_chart(
    title: str,
    labels: list[str],
    values: list[float],
    color: str,
    value_fmt: str,
    max_val: float | None = None,
) -> str:
    """Build a crisp, zero-dependency inline SVG horizontal bar chart."""
    peak = max_val if max_val is not None else max(values, default=1.0)
    if peak <= 0.0:
        peak = 1.0
    row_h = 34
    top_pad = 30
    height = top_pad + len(labels) * row_h + 12
    bar_x = 132
    bar_max_w = 210

    parts = [
        f'<svg viewBox="0 0 430 {height}" width="100%" role="img" '
        f'aria-label="{html.escape(title)}">',
        f'<text x="0" y="18" fill="#cbd5e1" font-size="13" font-weight="700" '
        f'font-family="ui-sans-serif, system-ui, sans-serif">{html.escape(title)}</text>',
    ]
    for idx, (label, val) in enumerate(zip(labels, values, strict=True)):
        y = top_pad + idx * row_h
        width = max(2.0, (val / peak) * bar_max_w) if val > 0 else 2.0
        formatted = value_fmt.format(val)
        parts.append(
            f'<text x="0" y="{y + 15}" fill="#e2e8f0" font-size="12" '
            f'font-family="ui-monospace, monospace">{html.escape(label)}</text>'
        )
        parts.append(
            f'<rect x="{bar_x}" y="{y + 3}" width="{bar_max_w}" height="16" rx="5" fill="#0f172a"/>'
        )
        parts.append(
            f'<rect x="{bar_x}" y="{y + 3}" width="{width:.1f}" height="16" rx="5" fill="{color}"/>'
        )
        parts.append(
            f'<text x="{bar_x + bar_max_w + 10}" y="{y + 15}" fill="#94a3b8" font-size="11.5" '
            f'font-family="ui-monospace, monospace">{html.escape(formatted)}</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def render_html_leaderboard(
    run: EvalRun,
    regression: RegressionGateReport | None = None,
) -> str:
    """Generate a self-contained HTML Leaderboard Report with inline SVG charts."""
    ordered: list[ModelRunSummary] = sorted(
        run.models, key=lambda m: (m.avg_score, m.accuracy_pct), reverse=True
    )
    labels = [m.model for m in ordered]
    acc_svg = _svg_bar_chart(
        "Accuracy (%)", labels, [m.accuracy_pct for m in ordered], "#34d399", "{:.1f}%", 100.0
    )
    cost_svg = _svg_bar_chart(
        "Total Cost (USD)",
        labels,
        [m.total_cost_usd for m in ordered],
        "#38bdf8",
        "${:.5f}",
    )
    lat_svg = _svg_bar_chart(
        "p95 Latency (ms)",
        labels,
        [m.p95_latency_ms for m in ordered],
        "#a78bfa",
        "{:.1f} ms",
    )

    ts = datetime.fromtimestamp(run.created_at, tz=UTC).strftime("%Y-%m-%d %H:%M UTC")
    categories = sorted({c.category for c in run.cases})

    reg_banner = ""
    if regression is not None:
        cls = "gate-pass" if regression.passed else "gate-fail"
        verdict = "CI GATE: PASS" if regression.passed else "CI GATE: FAIL"
        broken_html = ""
        if regression.newly_broken_case_ids:
            chips = " ".join(
                f'<code class="chip-err">{html.escape(cid)}</code>'
                for cid in regression.newly_broken_case_ids
            )
            broken_html = f'<div class="broken">Newly broken cases: {chips}</div>'
        reg_banner = (
            f'<section class="gate {cls}">'
            f'<strong>{verdict}</strong> &middot; {html.escape(regression.summary)}'
            f"{broken_html}</section>"
        )

    summary_rows = "\n".join(
        f"""
        <tr>
          <td class="mono"><strong>{html.escape(m.model)}</strong></td>
          <td class="mono">{m.accuracy_pct:.1f}% ({m.passed_cases}/{m.total_cases})</td>
          <td class="mono">{m.avg_score:.4f}</td>
          <td class="mono">{_fmt_opt_pct(m.json_validity_pct)}</td>
          <td class="mono">{_fmt_opt_score(m.faithfulness_avg)}</td>
          <td class="mono">${m.total_cost_usd:.6f}</td>
          <td class="mono">{m.avg_latency_ms:.1f} / {m.p95_latency_ms:.1f} ms</td>
        </tr>"""
        for m in ordered
    )

    case_rows = "\n".join(
        f"""
        <tr class="case-row" data-model="{html.escape(c.model)}"
            data-cat="{html.escape(c.category)}"
            data-status="{'PASS' if c.passed else 'FAIL'}">
          <td class="mono">{html.escape(c.case_id)}</td>
          <td><span class="tag">{html.escape(c.category)}</span></td>
          <td class="mono">{html.escape(c.model)}</td>
          <td><span class="badge {'pass' if c.passed else 'fail'}">
            {'PASS' if c.passed else 'FAIL'}</span></td>
          <td class="mono">{c.weighted_score:.3f}</td>
          <td class="mono">{c.latency_ms:.1f} ms</td>
          <td class="mono">${c.cost_usd:.6f}</td>
          <td class="reason">{html.escape('; '.join(
              f'{m.name}={m.score:.2f}' for m in c.metrics
          ))}</td>
        </tr>"""
        for c in run.cases
    )

    model_opts = "".join(
        f'<option value="{html.escape(m)}">{html.escape(m)}</option>' for m in labels
    )
    cat_opts = "".join(
        f'<option value="{html.escape(cat)}">{html.escape(cat)}</option>' for cat in categories
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>llm-eval-harness · {html.escape(run.suite_name)} Leaderboard</title>
  <style>
    :root {{
      --bg:#070b12; --card:#101827; --border:#1f2f47; --text:#e6edf7;
      --muted:#94a3b8; --pass:#34d399; --fail:#f87171;
    }}
    * {{ box-sizing:border-box; margin:0; padding:0; }}
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif;
      background: var(--bg); color: var(--text); padding: 28px 24px 56px;
    }}
    .wrap {{ max-width: 1280px; margin: 0 auto; }}
    header {{
      display:flex; flex-wrap:wrap; justify-content:space-between; align-items:flex-end;
      border-bottom:1px solid var(--border); padding-bottom:16px; margin-bottom:20px; gap:10px;
    }}
    h1 {{ font-size:1.35rem; }}
    .meta {{ color:var(--muted); font-size:0.82rem; font-family:ui-monospace,monospace; }}
    .gate {{
      border-radius:10px; padding:12px 16px; margin-bottom:20px; font-size:0.86rem;
      border:1px solid var(--border);
    }}
    .gate-pass {{ background:rgba(52,211,153,0.12); border-color:rgba(52,211,153,0.45); }}
    .gate-fail {{ background:rgba(248,113,113,0.12); border-color:rgba(248,113,113,0.45); }}
    .broken {{ margin-top:8px; font-size:0.8rem; color:#fecaca; }}
    .chip-err {{
      background:rgba(127,29,29,0.55); padding:2px 7px; border-radius:5px;
      margin-right:4px; font-size:0.75rem;
    }}
    .charts {{
      display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:16px; margin-bottom:20px;
    }}
    @media (max-width:980px) {{ .charts {{ grid-template-columns:1fr; }} }}
    .card {{
      background:var(--card); border:1px solid var(--border); border-radius:12px;
      padding:16px 18px; margin-bottom:20px;
    }}
    h2 {{ font-size:0.95rem; margin-bottom:12px; }}
    table {{ width:100%; border-collapse:collapse; font-size:0.82rem; }}
    th {{
      text-align:left; padding:10px 12px; color:var(--muted); font-size:0.72rem;
      text-transform:uppercase; letter-spacing:0.05em; border-bottom:1px solid var(--border);
    }}
    td {{ padding:10px 12px; border-bottom:1px solid rgba(31,47,71,0.55); }}
    tr:last-child td {{ border-bottom:none; }}
    .mono {{ font-family:ui-monospace,monospace; }}
    .badge {{
      display:inline-block; padding:2px 8px; border-radius:6px; font-size:0.72rem;
      font-weight:700; font-family:ui-monospace,monospace;
    }}
    .badge.pass {{ color:var(--pass); background:rgba(52,211,153,0.14); }}
    .badge.fail {{ color:var(--fail); background:rgba(248,113,113,0.14); }}
    .tag {{
      background:#0b1220; border:1px solid var(--border); border-radius:6px;
      padding:2px 7px; font-size:0.72rem; color:#cbd5e1;
    }}
    .filters {{ display:flex; flex-wrap:wrap; gap:10px; margin-bottom:12px; }}
    select {{
      background:#0b1220; color:var(--text); border:1px solid var(--border);
      border-radius:8px; padding:6px 10px; font-size:0.8rem;
    }}
    .reason {{ color:var(--muted); font-size:0.76rem; font-family:ui-monospace,monospace; }}
    .table-scroll {{ overflow-x:auto; }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <h1>llm-eval-harness · {html.escape(run.suite_name)}</h1>
        <p class="meta">Run ID: {html.escape(run.run_id)} ·
          v{html.escape(run.suite_version)} · {ts}</p>
      </div>
      <div class="meta">Pass threshold: {run.pass_threshold:.2f} · Cases: {len(run.cases)}</div>
    </header>
    {reg_banner}
    <section class="charts">
      <div class="card" style="margin-bottom:0">{acc_svg}</div>
      <div class="card" style="margin-bottom:0">{cost_svg}</div>
      <div class="card" style="margin-bottom:0">{lat_svg}</div>
    </section>
    <section class="card">
      <h2>Model Leaderboard</h2>
      <div class="table-scroll">
        <table>
          <thead>
            <tr>
              <th>Model</th><th>Accuracy</th><th>Avg Score</th><th>JSON Validity</th>
              <th>Faithfulness</th><th>Total Cost</th><th>Avg / p95 Latency</th>
            </tr>
          </thead>
          <tbody>{summary_rows}</tbody>
        </table>
      </div>
    </section>
    <section class="card">
      <h2>Case-by-Case Drilldown</h2>
      <div class="filters">
        <select id="fModel"><option value="">All Models</option>{model_opts}</select>
        <select id="fCat"><option value="">All Categories</option>{cat_opts}</select>
        <select id="fStatus">
          <option value="">All Statuses</option>
          <option value="PASS">PASS</option>
          <option value="FAIL">FAIL</option>
        </select>
      </div>
      <div class="table-scroll">
        <table>
          <thead>
            <tr>
              <th>Case ID</th><th>Category</th><th>Model</th><th>Status</th>
              <th>Score</th><th>Latency</th><th>Cost</th><th>Metrics</th>
            </tr>
          </thead>
          <tbody>{case_rows}</tbody>
        </table>
      </div>
    </section>
  </div>
  <script>
    const apply = () => {{
      const m = document.getElementById("fModel").value;
      const c = document.getElementById("fCat").value;
      const s = document.getElementById("fStatus").value;
      document.querySelectorAll(".case-row").forEach(row => {{
        const ok = (!m || row.dataset.model === m)
          && (!c || row.dataset.cat === c)
          && (!s || row.dataset.status === s);
        row.style.display = ok ? "" : "none";
      }});
    }};
    ["fModel", "fCat", "fStatus"].forEach(id =>
      document.getElementById(id).addEventListener("change", apply)
    );
  </script>
</body>
</html>"""
