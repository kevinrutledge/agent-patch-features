"""Verify the README SVG evaluation figure stays aligned with docs/comparison.md."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path


def _load_renderer() -> types.ModuleType:
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "render_figure.py"
    spec = importlib.util.spec_from_file_location("render_figure", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_svg_figure_matches_committed_artifact_and_clears_whiskers() -> None:
    renderer = _load_renderer()
    svg = renderer.render_svg()

    for expected in ("0.142", "0.176", "-0.043", "0.071"):
        assert expected in svg

    for diff in renderer.GROUPED_DIFFS:
        assert renderer.clear_diff_label_x(diff.ci_high) > diff.ci_high

    committed = Path(__file__).resolve().parent.parent / "docs" / "figures" / "churn-vs-feature-tables.svg"
    assert committed.exists()
    assert committed.read_text(encoding="utf-8") == svg
