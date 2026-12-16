"""Extract diff-level churn and created-file features for each stored patch.

Computes Kamei et al.'s (IEEE TSE 39(6), 2013, Table 1) diff-only change measures
(``ns``, ``nd``, ``nf``, ``entropy``, ``la``, ``ld``) plus hunk, span, test, and
created-file counts as raw values. AST shape features live in ``shape.py`` and
log transforms or standardization belong to the training folds in ``compare.py``.
"""

from __future__ import annotations

import math
import posixpath
import re
from dataclasses import dataclass

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from fullsuite import is_test_file
from patches import DERIVED

__all__ = [
    "OUT",
    "Section",
    "diff_features",
    "main",
    "sections",
]

OUT = DERIVED / "features_diff.parquet"
HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+\d+(?:,\d+)? @@")
BUILD_DIRS = {"_build", "build"}


@dataclass(frozen=True)
class Section:
    """Summary of one ``diff --git`` file section inside a unified patch."""

    path: str
    created: bool
    deleted: bool
    added: int
    deleted_lines: int
    hunks: int
    first_line: int
    last_line: int


def strip_path(text: str) -> str:
    """Strip surrounding git quotes and the leading ``a/`` or ``b/`` prefix from a header path."""
    if text.startswith('"') and text.endswith('"'):
        text = text[1:-1]

    return text[2:]


def header_path(header: str) -> str:
    """Extract the path from ``diff --git a/P b/P`` when no ``---``/``+++`` lines exist.

    Used for binary diffs and mode-only changes where both halves name the same path,
    allowing paths that contain spaces to be split cleanly at the midpoint.
    """
    rest = header[len("diff --git ") :]
    if rest.startswith('"'):
        closing_quote = rest.index('"', 1)
        return rest[3:closing_quote]

    # ``a/P b/P`` has 5 fixed characters (``a/``, space, ``b/``), so ``P`` has length ``(len(rest) - 5) // 2``.
    path_length = (len(rest) - 5) // 2
    return rest[2 : 2 + path_length]


def resolve_section_path(header_line: str, old_path: str | None, new_path: str | None) -> str:
    """Choose the canonical repository path for one diff section."""
    if new_path is not None and new_path != "/dev/null":
        return strip_path(new_path)
    if old_path is not None and old_path != "/dev/null":
        return strip_path(old_path)

    return header_path(header_line)


def parse_section(block: str) -> Section:
    """Parse one ``diff --git`` block into a :class:`Section`."""
    lines = block.splitlines()
    created = False
    deleted = False
    old_path: str | None = None
    new_path: str | None = None
    in_hunks = False
    added = 0
    removed = 0
    hunk_count = 0
    first_line = 0
    last_line = 0

    for line in lines[1:]:
        hunk_match = HUNK.match(line)
        if hunk_match is not None:
            in_hunks = True
            hunk_count += 1
            start = int(hunk_match.group(1))
            length = 1 if hunk_match.group(2) is None else int(hunk_match.group(2))
            if hunk_count == 1:
                first_line = start
            last_line = max(last_line, start + max(length, 1) - 1)
            continue

        if in_hunks:
            if line.startswith("+"):
                added += 1
            elif line.startswith("-"):
                removed += 1
            continue

        if line.startswith("new file mode"):
            created = True
        elif line.startswith("deleted file mode"):
            deleted = True
        elif line.startswith("--- "):
            old_path = line[4:]
        elif line.startswith("+++ "):
            new_path = line[4:]

    path = resolve_section_path(lines[0], old_path, new_path)
    if created:
        first_line = 0
        last_line = 0

    return Section(
        path=path,
        created=created,
        deleted=deleted,
        added=added,
        deleted_lines=removed,
        hunks=hunk_count,
        first_line=first_line,
        last_line=last_line,
    )


def sections(patch: str) -> list[Section]:
    """Parse ``patch`` into one :class:`Section` per ``diff --git`` block."""
    blocks = re.split(r"(?m)^(?=diff --git )", patch)
    parsed: list[Section] = []

    for block in blocks:
        if not block.startswith("diff --git "):
            continue
        parsed.append(parse_section(block))

    return parsed


def entropy(weights: list[int]) -> float:
    """Return normalized Shannon entropy of modified line counts across files in ``[0, 1]``."""
    changed = [weight for weight in weights if weight > 0]
    if len(changed) < 2:
        return 0.0

    total = sum(changed)
    raw_entropy = 0.0
    for weight in changed:
        share = weight / total
        raw_entropy -= share * math.log2(share)

    return raw_entropy / math.log2(len(changed))


def subsystem_of(path: str) -> str:
    """Return the top-level directory of ``path``, or ``"."`` for root-level files."""
    if "/" not in path:
        return "."
    return path.split("/")[0]


def is_build_output(path: str) -> bool:
    """Return whether any parent directory in ``path`` is a standard build output folder."""
    parent_parts = path.split("/")[:-1]
    return bool(BUILD_DIRS.intersection(parent_parts))


def is_reproduce_script(path: str) -> bool:
    """Return whether the filename begins with ``repro`` (case-insensitive)."""
    return posixpath.basename(path).lower().startswith("repro")


def is_created_test(path: str) -> bool:
    """Return whether a newly created file matches either the test-file rule or a ``test_`` prefix."""
    return is_test_file(path) or posixpath.basename(path).startswith("test_")


def diff_features(patch: str) -> dict[str, int | float]:
    """Compute tracked-file churn and created-file artifact features for ``patch``."""
    parsed = sections(patch)
    tracked = [section for section in parsed if not section.created]
    created = [section for section in parsed if section.created]
    tracked_tests = [section for section in tracked if is_test_file(section.path)]

    subsystems = {subsystem_of(section.path) for section in tracked}
    directories = {posixpath.dirname(section.path) for section in tracked}
    file_churn = [section.added + section.deleted_lines for section in tracked]
    hunk_spans = [section.last_line - section.first_line + 1 for section in tracked if section.hunks]
    span_max = max(hunk_spans, default=0)

    deleted_count = sum(1 for section in tracked if section.deleted)
    created_at_root = sum(1 for section in created if "/" not in section.path)
    created_build_output = sum(1 for section in created if is_build_output(section.path))
    created_reproduce = sum(1 for section in created if is_reproduce_script(section.path))
    created_test_files = sum(1 for section in created if is_created_test(section.path))

    return {
        "ns": len(subsystems),
        "nd": len(directories),
        "nf": len(tracked),
        "entropy": entropy(file_churn),
        "la": sum(section.added for section in tracked),
        "ld": sum(section.deleted_lines for section in tracked),
        "hunks": sum(section.hunks for section in tracked),
        "span_max": span_max,
        "files_deleted": deleted_count,
        "test_files": len(tracked_tests),
        "test_lines": sum(section.added + section.deleted_lines for section in tracked_tests),
        "created_files": len(created),
        "created_lines": sum(section.added for section in created),
        "created_at_root": created_at_root,
        "created_build_output": created_build_output,
        "created_reproduce": created_reproduce,
        "created_test_files": created_test_files,
    }


def main() -> None:
    patch_glob = f"{DERIVED}/patches/**/*.parquet"
    with duckdb.connect() as conn:
        rows = conn.execute(
            f"""
            select submission, instance_id, patch_sha, patch
            from read_parquet('{patch_glob}', hive_partitioning=true)
            order by submission, instance_id
            """
        ).fetchall()

    table: list[dict[str, object]] = []
    for submission, instance_id, sha, patch in rows:
        record: dict[str, object] = {
            "submission": submission,
            "instance_id": instance_id,
            "patch_sha": sha,
            **diff_features(patch),
        }
        table.append(record)

    pq.write_table(pa.Table.from_pylist(table), OUT)
    print(f"{len(table)} patches to {OUT}")


if __name__ == "__main__":
    main()
