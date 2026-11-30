import json
from pathlib import Path

import pytest

from counts import VERIFIED
from selection import BUCKET, COUNTS, LABELED, SELECTION, family, inventory, named_models, read_bucket, render, select


def test_family_names_each_vendor_and_sets_embeddings_aside():
    assert family("claude-3-5-sonnet-20241022") == "anthropic"
    assert family("gpt-4o") == "openai"
    assert family("o3-mini") == "openai"
    assert family("gemini-2.5-pro") == "google"
    assert family("moonshot/kimi-k2-0711-preview") == "open_weight"
    assert family("NV-EmbedCode") == "embedding"
    assert family("Doubao-Seed-1.6") is None


def write_entry(root: Path, name: str, models: list[str], attempts: str = "1", trajs: bool = True) -> None:
    folder = root / name
    folder.mkdir()
    meta = {"tags": {"model": models, "system": {"attempts": attempts}}}
    if trajs:
        meta["assets"] = {"trajs": f"s3://bucket/{name}/trajs"}
    import yaml

    (folder / "metadata.yaml").write_text(yaml.safe_dump(meta))


def every_resolved(root: Path) -> dict[str, int]:
    return {path.name: 5 for path in root.iterdir()}


def test_an_entry_with_no_resolved_instances_cannot_be_labeled(tmp_path):
    write_entry(tmp_path, "a_empty", ["gpt-4o"])
    assert inventory(tmp_path, {})[0]["excluded"] == "no resolved instances recorded"


def test_inventory_keeps_family_apart_from_whether_an_entry_can_be_labeled(tmp_path):
    write_entry(tmp_path, "a_claude", ["claude-3-5-sonnet"])
    write_entry(tmp_path, "b_mixed", ["gpt-4o", "meta-llama/Llama-3.1-405B-Instruct"])
    write_entry(tmp_path, "c_notrajs", ["gpt-4o"], trajs=False)
    write_entry(tmp_path, "d_embed", ["NV-EmbedCode", "gpt-4o"])
    rows = {row["entry"]: row for row in inventory(tmp_path, every_resolved(tmp_path))}
    assert rows["a_claude"]["excluded"] == "" and rows["a_claude"]["family"] == "anthropic"
    assert rows["b_mixed"]["excluded"] == "" and rows["b_mixed"]["family"] == ""
    assert rows["b_mixed"]["family_note"] == "models from several families or an unlisted vendor"
    assert rows["c_notrajs"]["excluded"] == "no trajectories"
    assert rows["d_embed"]["family"] == "openai"


def test_select_takes_every_labelable_single_attempt_entry_and_the_labeled_three():
    labeled = next(iter(LABELED))
    rows = [
        {"entry": "a", "attempts": "1", "resolved": 10, "excluded": ""},
        {"entry": "b_mixed", "attempts": "1", "resolved": 10, "excluded": ""},
        {"entry": "c_multi", "attempts": "2+", "resolved": 10, "excluded": ""},
        {"entry": "d_nologs", "attempts": "1", "resolved": 10, "excluded": "no logs in the bucket"},
        {"entry": "e_empty", "attempts": "1", "resolved": 0, "excluded": ""},
        {"entry": labeled, "attempts": "2+", "resolved": 10, "excluded": ""},
    ]
    assert select(rows) == sorted(["a", "b_mixed", labeled])


@pytest.mark.skipif(
    not COUNTS.exists() or not VERIFIED.exists() or not BUCKET.exists(), reason="raw experiments not downloaded"
)
def test_committed_selection_rebuilds_byte_for_byte():
    rows = inventory(VERIFIED, json.loads(COUNTS.read_text())["resolved_per_submission"], named_models(), read_bucket())
    assert SELECTION.read_text() == render(rows, select(rows))


def test_a_named_model_fills_an_entry_whose_metadata_names_none_and_mixed_has_no_family(tmp_path):
    write_entry(tmp_path, "a_unnamed", [])
    write_entry(tmp_path, "b_mixed", [])
    named = {
        "a_unnamed": {"model": "Gemini 2.0 Flash", "family": "google"},
        "b_mixed": {"model": "claude and o3-mini", "family": "mixed"},
    }
    rows = {row["entry"]: row for row in inventory(tmp_path, every_resolved(tmp_path), named)}
    assert rows["a_unnamed"]["family"] == "google" and rows["a_unnamed"]["excluded"] == ""
    assert rows["b_mixed"]["family"] == "" and rows["b_mixed"]["excluded"] == ""


def test_no_logs_in_the_bucket_cannot_be_labeled_and_no_trajectories_only_loses_process(tmp_path):
    write_entry(tmp_path, "a_ok", ["gpt-4o"])
    write_entry(tmp_path, "b_notrajs", ["gpt-4o"])
    write_entry(tmp_path, "c_nologs", ["gpt-4o"])
    bucket = {
        "a_ok": {"trajs_objects": "5", "logs_objects": "9"},
        "b_notrajs": {"trajs_objects": "0", "logs_objects": "9"},
        "c_nologs": {"trajs_objects": "5", "logs_objects": "0"},
    }
    rows = {row["entry"]: row for row in inventory(tmp_path, every_resolved(tmp_path), {}, bucket)}
    assert rows["a_ok"]["excluded"] == "" and rows["a_ok"]["process"] == 1
    assert rows["b_notrajs"]["excluded"] == "" and rows["b_notrajs"]["process"] == 0
    assert rows["c_nologs"]["excluded"] == "no logs in the bucket"
