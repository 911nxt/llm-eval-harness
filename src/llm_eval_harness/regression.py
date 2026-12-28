"""CI Regression Gate engine comparing candidate vs baseline evaluation runs."""

from __future__ import annotations

from llm_eval_harness.models import (
    EvalRun,
    ModelRunSummary,
    RegressionDiff,
    RegressionGateReport,
)


def _select_summary(run: EvalRun, model: str | None) -> ModelRunSummary:
    if not run.models:
        raise ValueError(f"Run '{run.run_id}' contains no model summaries")
    if model:
        for summary in run.models:
            if summary.model == model:
                return summary
        raise ValueError(f"Model '{model}' not found in run '{run.run_id}'")
    return max(run.models, key=lambda m: m.avg_score)


def _pct_change(baseline: float, candidate: float) -> float:
    if baseline == 0.0:
        return 0.0 if candidate == 0.0 else 100.0
    return ((candidate - baseline) / baseline) * 100.0


def compare_runs(
    baseline: EvalRun,
    candidate: EvalRun,
    *,
    baseline_model: str | None = None,
    candidate_model: str | None = None,
    max_score_drop: float = 0.03,
    max_latency_increase_pct: float = 25.0,
    max_cost_increase_pct: float = 25.0,
) -> RegressionGateReport:
    """Compare candidate against baseline and emit a pass/fail CI regression report."""
    base_sum = _select_summary(baseline, baseline_model)
    cand_sum = _select_summary(candidate, candidate_model)

    score_delta = round(cand_sum.avg_score - base_sum.avg_score, 4)
    score_regressed = score_delta < -abs(max_score_drop)

    lat_pct = round(_pct_change(base_sum.p95_latency_ms, cand_sum.p95_latency_ms), 2)
    lat_regressed = lat_pct > max_latency_increase_pct

    cost_pct = round(_pct_change(base_sum.total_cost_usd, cand_sum.total_cost_usd), 2)
    cost_regressed = cost_pct > max_cost_increase_pct

    acc_delta = round(cand_sum.accuracy_pct - base_sum.accuracy_pct, 2)
    acc_regressed = acc_delta < -(max_score_drop * 100.0)

    diffs = [
        RegressionDiff(
            metric="avg_score",
            baseline=base_sum.avg_score,
            candidate=cand_sum.avg_score,
            delta=score_delta,
            pct_change=round(_pct_change(base_sum.avg_score, cand_sum.avg_score), 2),
            regressed=score_regressed,
            reason=(
                f"score dropped by {abs(score_delta):.4f} > max {max_score_drop:.4f}"
                if score_regressed
                else "within threshold"
            ),
        ),
        RegressionDiff(
            metric="accuracy_pct",
            baseline=base_sum.accuracy_pct,
            candidate=cand_sum.accuracy_pct,
            delta=acc_delta,
            pct_change=round(_pct_change(base_sum.accuracy_pct, cand_sum.accuracy_pct), 2),
            regressed=acc_regressed,
            reason=(
                f"accuracy dropped by {abs(acc_delta):.2f} pts"
                if acc_regressed
                else "within threshold"
            ),
        ),
        RegressionDiff(
            metric="p95_latency_ms",
            baseline=base_sum.p95_latency_ms,
            candidate=cand_sum.p95_latency_ms,
            delta=round(cand_sum.p95_latency_ms - base_sum.p95_latency_ms, 2),
            pct_change=lat_pct,
            regressed=lat_regressed,
            reason=(
                f"p95 latency rose {lat_pct:+.1f}% > max {max_latency_increase_pct:.1f}%"
                if lat_regressed
                else "within threshold"
            ),
        ),
        RegressionDiff(
            metric="total_cost_usd",
            baseline=base_sum.total_cost_usd,
            candidate=cand_sum.total_cost_usd,
            delta=round(cand_sum.total_cost_usd - base_sum.total_cost_usd, 6),
            pct_change=cost_pct,
            regressed=cost_regressed,
            reason=(
                f"cost rose {cost_pct:+.1f}% > max {max_cost_increase_pct:.1f}%"
                if cost_regressed
                else "within threshold"
            ),
        ),
    ]

    if base_sum.json_validity_pct is not None and cand_sum.json_validity_pct is not None:
        j_delta = round(cand_sum.json_validity_pct - base_sum.json_validity_pct, 2)
        diffs.append(
            RegressionDiff(
                metric="json_validity_pct",
                baseline=base_sum.json_validity_pct,
                candidate=cand_sum.json_validity_pct,
                delta=j_delta,
                pct_change=round(
                    _pct_change(base_sum.json_validity_pct, cand_sum.json_validity_pct), 2
                ),
                regressed=j_delta < -(max_score_drop * 100.0),
                reason="JSON validity dropped" if j_delta < -(max_score_drop * 100.0) else "ok",
            )
        )

    base_cases = {c.case_id: c for c in baseline.cases if c.model == base_sum.model}
    cand_cases = {c.case_id: c for c in candidate.cases if c.model == cand_sum.model}

    newly_broken: list[str] = []
    newly_fixed: list[str] = []
    for cid, c_res in sorted(cand_cases.items()):
        b_res = base_cases.get(cid)
        if b_res is None:
            continue
        if b_res.passed and not c_res.passed:
            newly_broken.append(cid)
        elif not b_res.passed and c_res.passed:
            newly_fixed.append(cid)

    passed = not (score_regressed or lat_regressed or cost_regressed)
    verdict = "PASS" if passed else "FAIL"
    summary = (
        f"Gate {verdict}: {base_sum.model} -> {cand_sum.model} | "
        f"score Δ={score_delta:+.4f}, p95 latency Δ={lat_pct:+.1f}%, "
        f"cost Δ={cost_pct:+.1f}%, broken={len(newly_broken)}, fixed={len(newly_fixed)}"
    )

    return RegressionGateReport(
        baseline_run_id=baseline.run_id,
        candidate_run_id=candidate.run_id,
        baseline_model=base_sum.model,
        candidate_model=cand_sum.model,
        passed=passed,
        score_delta=score_delta,
        latency_pct_change=lat_pct,
        cost_pct_change=cost_pct,
        max_score_drop=max_score_drop,
        max_latency_increase_pct=max_latency_increase_pct,
        max_cost_increase_pct=max_cost_increase_pct,
        diffs=diffs,
        newly_broken_case_ids=newly_broken,
        newly_fixed_case_ids=newly_fixed,
        summary=summary,
    )
