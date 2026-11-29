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


def test_inventory_excludes_mixed_families_unlisted_vendors_and_missing_trajectories(tmp_path):
    write_entry(tmp_path, "a_claude", ["claude-3-5-sonnet"])
    write_entry(tmp_path, "b_mixed", ["gpt-4o", "meta-llama/Llama-3.1-405B-Instruct"])
    write_entry(tmp_path, "c_doubao", ["Doubao-Seed-1.6"])
    write_entry(tmp_path, "d_notrajs", ["gpt-4o"], trajs=False)
    write_entry(tmp_path, "e_embed", ["NV-EmbedCode", "gpt-4o"])
    rows = {row["entry"]: row for row in inventory(tmp_path, {})}
    assert rows["a_claude"]["excluded"] == "" and rows["a_claude"]["family"] == "anthropic"
    assert rows["b_mixed"]["excluded"] and rows["c_doubao"]["excluded"] and rows["d_notrajs"]["excluded"]
    assert rows["e_embed"]["family"] == "openai" and rows["e_embed"]["excluded"] == ""


def make_rows() -> list[dict]:
    rows = []
    for name, count in (("anthropic", 6), ("openai", 6), ("google", 1), ("open_weight", 6)):
        for index in range(count):
            rows.append({"entry": f"{name}_{index}", "family": name, "attempts": "1", "resolved": 100, "excluded": ""})
    return rows


def test_select_gives_a_short_family_all_it_has_and_spreads_the_rest():
    chosen = select(make_rows(), target=1600, seed=1)
    by_family = {
        name: sum(1 for entry in chosen if entry.startswith(name))
        for name in ("anthropic", "openai", "google", "open_weight")
    }
    assert by_family == {"anthropic": 5, "openai": 5, "google": 1, "open_weight": 5}


def test_select_reproduces_from_the_seed_and_puts_single_attempt_entries_first():
    rows = make_rows()
    rows.append({"entry": "openai_multi", "family": "openai", "attempts": "2+", "resolved": 100, "excluded": ""})
    assert select(rows, target=1600, seed=1) == select(list(reversed(rows)), target=1600, seed=1)
    assert "openai_multi" not in select(rows, target=1600, seed=1)


def test_labeled_entries_are_drawn_before_any_other():
    rows = make_rows()
    labeled = next(iter(LABELED))
    rows.append({"entry": labeled, "family": "anthropic", "attempts": "2+", "resolved": 100, "excluded": ""})
    assert labeled in select(rows, target=400, seed=1)


@pytest.mark.skipif(
    not COUNTS.exists() or not VERIFIED.exists() or not BUCKET.exists(), reason="raw experiments not downloaded"
)
def test_committed_selection_rebuilds_byte_for_byte():
    rows = inventory(VERIFIED, json.loads(COUNTS.read_text())["resolved_per_submission"], named_models(), read_bucket())
    assert SELECTION.read_text() == render(rows, select(rows))


def test_a_named_model_fills_an_entry_whose_metadata_names_none_and_mixed_stays_out(tmp_path):
    write_entry(tmp_path, "a_unnamed", [])
    write_entry(tmp_path, "b_mixed", [])
    named = {
        "a_unnamed": {"model": "Gemini 2.0 Flash", "family": "google"},
        "b_mixed": {"model": "claude and o3-mini", "family": "mixed"},
    }
    rows = {row["entry"]: row for row in inventory(tmp_path, {}, named)}
    assert rows["a_unnamed"]["family"] == "google" and rows["a_unnamed"]["excluded"] == ""
    assert rows["b_mixed"]["excluded"] == "models from several families or an unlisted vendor"


def test_an_entry_with_no_trajectories_or_no_logs_in_the_bucket_is_left_out(tmp_path):
    write_entry(tmp_path, "a_ok", ["gpt-4o"])
    write_entry(tmp_path, "b_notrajs", ["gpt-4o"])
    write_entry(tmp_path, "c_nologs", ["gpt-4o"])
    bucket = {
        "a_ok": {"trajs_objects": "5", "logs_objects": "9"},
        "b_notrajs": {"trajs_objects": "0", "logs_objects": "9"},
        "c_nologs": {"trajs_objects": "5", "logs_objects": "0"},
    }
    rows = {row["entry"]: row for row in inventory(tmp_path, {}, {}, bucket)}
    assert rows["a_ok"]["excluded"] == ""
    assert rows["b_notrajs"]["excluded"] == "no trajectories in the bucket"
    assert rows["c_nologs"]["excluded"] == "no logs in the bucket"
