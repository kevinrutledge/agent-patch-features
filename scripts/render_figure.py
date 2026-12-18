"""Render the publication-grade SVG summary figure for agent-patch-features.

Pure Python standard library generator emitting a two-panel figure from the
committed measurements in docs/comparison.md (871 clean resolved SWE-bench
Verified patches, 62 wrong, 0.071 base rate):
  A) Average precision across grouped, leave-repo-out, and leave-agent-out splits.
  B) Paired 95% bootstrap difference over churn alone on the grouped split.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

SVG_WIDTH = 960
SVG_HEIGHT = 435


@dataclass(frozen=True)
class SplitScore:
    model: str
    grouped: float
    repo: float
    agent: float


@dataclass(frozen=True)
class PairedDiff:
    label: str
    delta: float
    ci_low: float
    ci_high: float


# Committed measurements from docs/comparison.md.
BASE_RATE = 0.071

SPLIT_SCORES: tuple[SplitScore, ...] = (
    SplitScore("Churn baseline", 0.142, 0.134, 0.139),
    SplitScore("Diff (17 cols)", 0.176, 0.148, 0.181),
    SplitScore("Process (14 cols)", 0.124, 0.113, 0.112),
    SplitScore("AST Shape (32 cols)", 0.099, 0.108, 0.127),
)

GROUPED_DIFFS: tuple[PairedDiff, ...] = (
    PairedDiff("Diff (17)", 0.034, -0.026, 0.107),
    PairedDiff("Churn + All (64)", 0.005, -0.049, 0.063),
    PairedDiff("Process (14)", -0.018, -0.096, 0.042),
    PairedDiff("AST Shape (32)", -0.043, -0.106, -0.003),
)


def clear_diff_label_x(ci_high: float) -> float:
    """Return a delta x-coordinate strictly past the upper 95% bootstrap whisker."""
    return ci_high + 0.012


def render_svg() -> str:
    """Build the two-panel churn baseline vs feature-table ablation SVG document."""
    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {SVG_WIDTH} {SVG_HEIGHT}" '
        f'width="{SVG_WIDTH}" height="{SVG_HEIGHT}" role="img" '
        'aria-label="SWE-bench Verified patch evaluation comparing churn baseline against diff, process, and AST shape features">',
        "  <defs>",
        "    <style>",
        "      .sans { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Inter, sans-serif; }",
        "      .mono { font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace; }",
        "    </style>",
        "  </defs>",
        f'  <rect x="0.5" y="0.5" width="{SVG_WIDTH - 1}" height="{SVG_HEIGHT - 1}" rx="12" '
        'fill="#ffffff" stroke="#e2e8f0" />',
        '  <text x="32" y="34" class="mono" font-size="11" font-weight="600" fill="#1d4ed8">'
        "871 CLEAN RESOLVED SWE-BENCH VERIFIED PATCHES · 62 WRONG (0.071 CHANCE) · 2,000 ISSUE BOOTSTRAPS</text>",
        '  <text x="32" y="59" class="sans" font-size="18" font-weight="700" fill="#0b1220">'
        "Simple churn hits 2x chance across splits; 32 AST shape features overfit and hurt precision</text>",
    ]

    # Left panel: Average precision by split (x: 68..458, y: 126..338)
    left_x0, left_x1 = 68.0, 458.0
    y_top, y_bottom = 126.0, 338.0
    ap_max = 0.22

    def map_ap_y(val: float) -> float:
        return y_bottom - (val / ap_max) * (y_bottom - y_top)

    lines.append(
        '  <text x="32" y="92" class="sans" font-size="13" font-weight="700" fill="#0b1220">'
        "A. Average precision across three holdout splits</text>"
    )
    lines.extend(
        [
            '  <rect x="32" y="101" width="10" height="10" rx="2" fill="#1d4ed8" />',
            '  <text x="47" y="110" class="sans" font-size="11" fill="#475569">Grouped</text>',
            '  <rect x="108" y="101" width="10" height="10" rx="2" fill="#047857" />',
            '  <text x="123" y="110" class="sans" font-size="11" fill="#475569">Leave Repo Out</text>',
            '  <rect x="220" y="101" width="10" height="10" rx="2" fill="#d97706" />',
            '  <text x="235" y="110" class="sans" font-size="11" fill="#475569">Leave Agent Out</text>',
        ]
    )

    for tick in (0.00, 0.05, 0.10, 0.15, 0.20):
        ty = map_ap_y(tick)
        stroke = "#cbd5e1" if tick == 0.0 else "#e2e8f0"
        dash = "" if tick == 0.0 else ' stroke-dasharray="3 3"'
        lines.append(
            f'  <line x1="{left_x0:.1f}" y1="{ty:.1f}" x2="{left_x1:.1f}" y2="{ty:.1f}" stroke="{stroke}"{dash} />'
        )
        lines.append(
            f'  <text x="{left_x0 - 8:.1f}" y="{ty + 4:.1f}" text-anchor="end" class="mono" font-size="10" fill="#64748b">{tick:.2f}</text>'
        )

    # Chance line at 0.071
    chance_y = map_ap_y(BASE_RATE)
    lines.append(
        f'  <line x1="{left_x0:.1f}" y1="{chance_y:.1f}" x2="{left_x1:.1f}" y2="{chance_y:.1f}" stroke="#dc2626" stroke-width="1.3" stroke-dasharray="5 3" />'
    )
    lines.append(
        f'  <text x="{left_x1 - 2:.1f}" y="{chance_y - 5:.1f}" text-anchor="end" class="mono" font-size="9.5" font-weight="600" fill="#dc2626">chance = 0.071</text>'
    )

    group_step = (left_x1 - left_x0) / len(SPLIT_SCORES)
    bar_w = 20.0
    gap = 5.0
    for idx, row in enumerate(SPLIT_SCORES):
        cx = left_x0 + group_step * (idx + 0.5)
        xs = (cx - bar_w - gap - bar_w / 2, cx - bar_w / 2, cx + bar_w / 2 + gap)
        for bx, val, fill in (
            (xs[0], row.grouped, "#1d4ed8"),
            (xs[1], row.repo, "#047857"),
            (xs[2], row.agent, "#d97706"),
        ):
            ty = map_ap_y(val)
            lines.append(
                f'  <rect x="{bx:.1f}" y="{ty:.1f}" width="{bar_w:.1f}" height="{y_bottom - ty:.1f}" rx="2.5" fill="{fill}" />'
            )
        lines.append(
            f'  <text x="{cx:.1f}" y="{y_bottom + 18:.1f}" text-anchor="middle" class="sans" font-size="10.5" font-weight="600" fill="#0b1220">{row.model}</text>'
        )
        lines.append(
            f'  <text x="{cx:.1f}" y="{y_bottom + 32:.1f}" text-anchor="middle" class="mono" font-size="9.5" fill="#475569">{row.grouped:.3f} grp</text>'
        )

    # Vertical divider
    lines.append('  <line x1="486" y1="86" x2="486" y2="372" stroke="#e2e8f0" />')

    # Right panel: Paired 95% CI vs churn on grouped split (x: 616..916, y: 126..338)
    right_x0, right_x1 = 616.0, 916.0
    d_min, d_max = -0.13, 0.17

    def map_diff_x(val: float) -> float:
        return right_x0 + ((val - d_min) / (d_max - d_min)) * (right_x1 - right_x0)

    lines.append(
        '  <text x="508" y="92" class="sans" font-size="13" font-weight="700" fill="#0b1220">'
        "B. Paired AP difference vs churn (grouped, 95% CI)</text>"
    )
    lines.append(
        '  <text x="508" y="110" class="sans" font-size="11" fill="#475569">'
        "Pre-committed rule: lower CI bound must exceed 0.000 (none passed)</text>"
    )

    for tick in (-0.10, -0.05, 0.00, 0.05, 0.10):
        tx = map_diff_x(tick)
        stroke = "#0b1220" if tick == 0.0 else "#e2e8f0"
        width = "1.5" if tick == 0.0 else "1"
        dash = "" if tick == 0.0 else ' stroke-dasharray="3 3"'
        lines.append(
            f'  <line x1="{tx:.1f}" y1="{y_top:.1f}" x2="{tx:.1f}" y2="{y_bottom:.1f}" stroke="{stroke}" stroke-width="{width}"{dash} />'
        )
        lines.append(
            f'  <text x="{tx:.1f}" y="{y_bottom + 16:.1f}" text-anchor="middle" class="mono" font-size="10" fill="#64748b">{tick:+.2f}</text>'
        )

    row_step_r = (y_bottom - y_top) / len(GROUPED_DIFFS)
    for idx, diff in enumerate(GROUPED_DIFFS):
        cy = y_top + row_step_r * (idx + 0.5)
        lx = map_diff_x(diff.ci_low)
        hx = map_diff_x(diff.ci_high)
        px = map_diff_x(diff.delta)
        color = "#dc2626" if diff.ci_high < 0.0 else "#1d4ed8"

        lines.append(
            f'  <text x="{right_x0 - 10:.1f}" y="{cy + 4:.1f}" text-anchor="end" class="sans" font-size="11.5" font-weight="600" fill="#0b1220">{diff.label}</text>'
        )
        lines.append(
            f'  <line x1="{lx:.1f}" y1="{cy:.1f}" x2="{hx:.1f}" y2="{cy:.1f}" stroke="{color}" stroke-width="2.2" />'
        )
        lines.append(
            f'  <line x1="{lx:.1f}" y1="{cy - 5:.1f}" x2="{lx:.1f}" y2="{cy + 5:.1f}" stroke="{color}" stroke-width="2" />'
        )
        lines.append(
            f'  <line x1="{hx:.1f}" y1="{cy - 5:.1f}" x2="{hx:.1f}" y2="{cy + 5:.1f}" stroke="{color}" stroke-width="2" />'
        )
        lines.append(
            f'  <circle cx="{px:.1f}" cy="{cy:.1f}" r="5" fill="{color}" stroke="#ffffff" stroke-width="1.5" />'
        )

        label_x = map_diff_x(clear_diff_label_x(diff.ci_high))
        lines.append(
            f'  <text x="{label_x:.1f}" y="{cy + 4:.1f}" text-anchor="start" class="mono" font-size="10.5" font-weight="600" fill="{color}">{diff.delta:+.3f}</text>'
        )

    # Bottom method footer
    lines.append(f'  <line x1="32" y1="388" x2="{SVG_WIDTH - 32}" y2="388" stroke="#e2e8f0" />')
    lines.append(
        '  <text x="32" y="411" class="sans" font-size="11.5" fill="#475569">'
        '<tspan font-weight="700" fill="#0b1220">Method: </tspan>'
        "Average precision across four splits vs 0.071 chance (left), "
        "with 95% paired bootstrap CIs vs churn over 2,000 issue resamples (right).</text>"
    )
    lines.append("</svg>\n")
    return "\n".join(lines)


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    out_path = repo_root / "docs" / "figures" / "churn-vs-feature-tables.svg"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(render_svg(), encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
