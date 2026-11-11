"""Diff features of each stored patch, the churn-only size control every later feature is measured against.

The tracked-file measures follow Kamei et al.'s change measures (IEEE TSE 39(6), 2013, Table 1) that a diff alone
determines: NS, ND, NF, Entropy, LA, and LD. LT needs the file before the change, and the history and experience
measures need the repository's log, so neither is here. The measures are raw counts, since the log transform and the
collinearity check belong to the model's training fold.

A file the patch creates is counted apart, as the encoder's input leaves it out, and the created-file measures name
the patterns the agents produce: scripts at the repository root, `reproduce*` scripts, Sphinx build output, and test
files.
"""

import math
import posixpath
import re
from dataclasses import dataclass

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from fullsuite import is_test_file
from patches import DERIVED

__all__ = ["main", "Section", "sections", "diff_features"]

OUT = DERIVED / "features_diff.parquet"
HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+\d+(?:,\d+)? @@")
BUILD_DIRS = {"_build", "build"}


@dataclass(frozen=True)
class Section:
    path: str
    created: bool
    deleted: bool
    added: int
    deleted_lines: int
    hunks: int
    first_line: int
    last_line: int


def strip_path(text: str) -> str:
    """The path of a `---` or `+++` line without its quotes and its a/ or b/ prefix."""
    if text.startswith('"') and text.endswith('"'):
        text = text[1:-1]
    return text[2:]


def header_path(header: str) -> str:
    """The path from `diff --git a/P b/P`, split at the midpoint, since a path with a space has no other boundary.

    Only a section with no `---` and `+++` lines reaches this, a binary file or a mode change, where both halves name
    the same path.
    """
    rest = header[len("diff --git ") :]
    if rest.startswith('"'):
        return rest[3 : rest.index('"', 1)]
    return rest[2 : 2 + (len(rest) - 5) // 2]


def sections(patch: str) -> list[Section]:
    parsed = []
    for text in re.split(r"(?m)^(?=diff --git )", patch):
        if not text.startswith("diff --git "):
            continue
        lines = text.splitlines()
        created = False
        deleted = False
        old_path = None
        new_path = None
        in_hunks = False
        added = 0
        removed = 0
        hunks = 0
        first_line = 0
        last_line = 0
        for line in lines[1:]:
            hunk = HUNK.match(line)
            if hunk is not None:
                in_hunks = True
                hunks += 1
                start = int(hunk.group(1))
                length = 1 if hunk.group(2) is None else int(hunk.group(2))
                if hunks == 1:
                    first_line = start
                last_line = max(last_line, start + max(length, 1) - 1)
            elif in_hunks:
                if line.startswith("+"):
                    added += 1
                elif line.startswith("-"):
                    removed += 1
            elif line.startswith("new file mode"):
                created = True
            elif line.startswith("deleted file mode"):
                deleted = True
            elif line.startswith("--- "):
                old_path = line[4:]
            elif line.startswith("+++ "):
                new_path = line[4:]
        if new_path is not None and new_path != "/dev/null":
            path = strip_path(new_path)
        elif old_path is not None and old_path != "/dev/null":
            path = strip_path(old_path)
        else:
            path = header_path(lines[0])
        if created:
            first_line = 0
            last_line = 0
        parsed.append(Section(path, created, deleted, added, removed, hunks, first_line, last_line))
    return parsed


def entropy(weights: list[int]) -> float:
    """Shannon entropy of the modified lines across files, normalized by its maximum, log2 of the file count."""
    changed = [weight for weight in weights if weight > 0]
    if len(changed) < 2:
        return 0.0
    total = sum(changed)
    raw = -sum(weight / total * math.log2(weight / total) for weight in changed)
    return raw / math.log2(len(changed))


def diff_features(patch: str) -> dict[str, int | float]:
    parsed = sections(patch)
    tracked = [section for section in parsed if not section.created]
    created = [section for section in parsed if section.created]
    tests = [section for section in tracked if is_test_file(section.path)]
    return {
        "ns": len({section.path.split("/")[0] if "/" in section.path else "." for section in tracked}),
        "nd": len({posixpath.dirname(section.path) for section in tracked}),
        "nf": len(tracked),
        "entropy": entropy([section.added + section.deleted_lines for section in tracked]),
        "la": sum(section.added for section in tracked),
        "ld": sum(section.deleted_lines for section in tracked),
        "hunks": sum(section.hunks for section in tracked),
        "span_max": max((s.last_line - s.first_line + 1 for s in tracked if s.hunks), default=0),
        "files_deleted": sum(1 for section in tracked if section.deleted),
        "test_files": len(tests),
        "test_lines": sum(section.added + section.deleted_lines for section in tests),
        "created_files": len(created),
        "created_lines": sum(section.added for section in created),
        "created_at_root": sum(1 for section in created if "/" not in section.path),
        "created_build_output": sum(1 for s in created if BUILD_DIRS.intersection(s.path.split("/")[:-1])),
        "created_reproduce": sum(1 for s in created if posixpath.basename(s.path).lower().startswith("repro")),
        "created_test_files": sum(
            1 for s in created if is_test_file(s.path) or posixpath.basename(s.path).startswith("test_")
        ),
    }


def main() -> None:
    glob = f"{DERIVED}/patches/**/*.parquet"
    rows = duckdb.execute(
        f"""
        select submission, instance_id, patch_sha, patch
        from read_parquet('{glob}', hive_partitioning=true)
        order by submission, instance_id
        """
    ).fetchall()
    table = [
        {"submission": submission, "instance_id": instance_id, "patch_sha": sha, **diff_features(patch)}
        for submission, instance_id, sha, patch in rows
    ]
    pq.write_table(pa.Table.from_pylist(table), OUT)
    print(f"{len(table)} patches to {OUT}")


if __name__ == "__main__":
    main()
