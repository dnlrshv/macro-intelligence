"""Human-readable predictive report. Quality and forecaster scores retain their own APIs."""


def markdown(report: dict) -> str:
    def value(number):
        return "—" if number is None else f"{number:.4f}"

    def escape(text):
        return str(text).replace("|", r"\|").replace("\n", " ")

    lines = [
        "# Per-seat predictive grading",
        "",
        f"Final quarter sealed from {report['holdout_start']}. Walk-forward test observations only.",
        f"Multiple comparisons: {report['multiple_comparison']} across {report['family_size']} declared tests.",
        "Context: pooled Pearson correlation against raw reaction, per calendar/asset; cross section: mean daily rank IC against excess reaction, per calendar.",
        "Candidate dates have admitted opportunities. Cross-section dates are dropped for too few paired assets or degenerate prediction/outcome ranks; these drop counts do not apply to pooled context metrics and are zero there.",
        "Intervals are simultaneous block-bootstrap intervals; — means insufficient support. No Wilson intervals apply to correlations.",
        "Annotation quality remains in `mi eval bakeoff`; the forecaster scoreboard remains in `mi leaderboard`.",
        "",
    ]
    missing = report.get("label_support", {}).get("backfill_without_retrospective_labels", 0)
    if missing:
        lines += [
            f"Historical support unavailable for {missing} backfill label cells: materialize prospective=False labels to include them on the retrospective track. Ingestion anchors are excluded.",
            "",
        ]
    missing_anchor = report.get("label_support", {}).get("live_without_prospective_anchors", 0)
    if missing_anchor:
        lines += [
            f"Retrospective timing unavailable for {missing_anchor} live label cells: materialize pinned prospective anchors to classify them. These cells are excluded.",
            "",
        ]
    for stratum in ("prospective", "retrospective"):
        lines += [
            f"## {stratum.title()}",
            "",
            "| Cohort | Calendar | Field | h | Metric / asset | Score | n / ESS | Coverage | Candidate dates | Dates below min cross section | Dates degenerate | Dates used | CI | Adjusted p | Eligible |",
            "|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|",
        ]
        for m in report["metrics"]:
            if m["stratum"] == stratum:
                lines.append(
                    f"| {escape(m['cohort'])} | {escape(m['calendar'])} | {m['field']} | {m['horizon']} | {escape(m['asset'] or 'cross section')} | "
                    f"{value(m['score'])} | {m['n']} / {value(m['ess'])} | {m['coverage']:.1%} | "
                    f"{m['candidate_dates']} | {m['dates_below_min_cross_section']} | {m['dates_degenerate']} | {m['n_dates']} | "
                    f"{value(m['ci_low'])} … {value(m['ci_high'])} | {value(m['p_adjusted'])} | {m['eligible']} |"
                )
        lines += [
            "",
            "| Date | Calendar | Cohort | Field | h | Assets | Rank IC |",
            "|---|---|---|---|---:|---:|---:|",
        ]
        for d in report["daily_ic"]:
            if d["stratum"] == stratum:
                lines.append(
                    f"| {d['trade_date']} | {escape(d['calendar'])} | {escape(d['cohort'])} | {d['field']} | {d['horizon']} | {d['n_assets']} | {value(d['ic'])} |"
                )
        lines.append("")
    return "\n".join(lines)
