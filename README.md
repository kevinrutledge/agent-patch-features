# agent-patch-features

Detects and attributes failing agent patches from interpretable shape, diff, and process features.

A coding agent's patch can pass the tests it was graded on and still be wrong. Wang, Pradel, and Liu (ICSE 2026,
arXiv 2503.15223) ran every developer test in the repository under 877 resolved SWE-bench Verified patches from three
Claude 3.5 Sonnet agents and found 68 that fail a developer test the gold patch passes. This repository replicates that
label on a sample, builds the corpus of plausible patches, and trains interpretable models on features of each patch.

## Layout

- `src/counts.py` counts the resolved `(instance, submission)` pairs on SWE-bench Verified from `SWE-bench/experiments`.
- `src/patches.py` fetches the 877 patches and their trajectories from the public submissions bucket and writes the
  `patches` and `distinct_patches` Parquet tables.
- `src/labels.py` joins PatchDiff's per-patch labels from the Zenodo archive (10.5281/zenodo.17074796).
- `src/graded.py` checks each stored patch against the diff its graded run applied.
- `src/fullsuite.py` (with `src/fullsuite_k8s.py` for Kubernetes jobs) runs every developer test file of an instance
  under a patch in the SWE-bench image and labels the patch against the gold run with PatchDiff's flaky filter.
- `src/regrade.py` runs the SWE-bench harness on the stored patches whose graded log does not show them.
- `src/sample.py` draws the replication sample, stratified by repository, with a positive control.
- `src/replicate.py` labels the sample with the full-suite runner and scores agreement against PatchDiff.
- `src/label_split.py` counts the sample under the paper's functional-only label and the thesis label alongside the
  runner's raw difference, with Wilson and Clopper-Pearson intervals and their exact coverage.
- `src/lengths.py` measures patch lengths in encoder tokens to set the encoder ceiling's context window.
- `src/features.py` computes each patch's diff features: Kamei et al.'s diff-only change measures over tracked files
  and counts of files created by the patch.
- `src/shape.py` computes each patch's shape features (ODS's repair patterns ported to Python's `ast`) on each tracked
  `.py` file at the base commit and after the patch.
- `src/process.py` (with `src/process_bash.py` and `src/process_parsers.py`) computes each patch's process features
  from its trajectory by mapping each harness format to a shared action sequence, and flags trajectories that do not
  write the files their patch changes. Agentless has no agent steps, so it has no process features.
- `src/folds.py` builds the three cross-validation splits every model uses (stratified five-fold grouped by issue with
  five seeded repeats, leave one repository out, and leave one agent out) and writes them to the committed `folds/`
  files before scoring.
- `src/compare.py` scores a feature table against churn alone on those folds by average precision, recall in the top
  10%, and ROC-AUC, and tests whether the table improves over churn with a paired bootstrap interval resampled by issue.
- `src/selection.py` selects every single-attempt submission whose graded patches can be read alongside PatchDiff's
  three, writing the committed `corpus/selection.csv` before any submission is downloaded.
- `src/contract.py` downloads each selected patch, graded log, and trajectory, quarantining any row whose patch is
  missing or differs from the diff its graded run applied.
- `src/smoke.py` runs the AWS smoke test before the label farm (budget alert, one self-terminating k3s spot machine,
  10 pilot instances relabeled to compare labels and native speed, teardown). AWS steps dry-run without `--execute`.
- `src/cost.py` projects the label farm's container-hours and wall days per repository from the pilot's measured runs,
  charging gold once per issue and a candidate run per patch.

`docs/pilot.md` reports the pilot, `docs/model-choice.md` documents the models and their settings,
`docs/comparison.md` compares the feature tables against churn, `docs/cost.md` projects the label farm's compute cost,
and `docs/smoke-test.md` covers running the AWS smoke test and interpreting its output.

## Running it

```bash
uv sync --locked
git clone --filter=blob:none --no-checkout https://github.com/SWE-bench/experiments.git data/raw/experiments
git -C data/raw/experiments sparse-checkout set --no-cone '/evaluation/verified/*/metadata.yaml' \
  '/evaluation/verified/*/results/results.json' '/evaluation/verified/*/per_instance_details.json'
git -C data/raw/experiments checkout 40f164d
mkdir -p data/raw/verified data/raw/zenodo
curl -L -o data/raw/verified/test.parquet https://huggingface.co/datasets/SWE-bench/SWE-bench_Verified/resolve/78f471bf655a3137b2e8a75af1501690ec009ec3/data/test-00000-of-00001.parquet
curl -L -o data/raw/zenodo/PatchDiff_0908.7z https://zenodo.org/records/17074796/files/PatchDiff_0908.7z
PYTHONPATH=src uv run python src/counts.py
PYTHONPATH=src uv run python src/patches.py
PYTHONPATH=src uv run python src/labels.py
PYTHONPATH=src uv run python src/graded.py
PYTHONPATH=src uv run python src/regrade.py
PYTHONPATH=src uv run python src/sample.py
PYTHONPATH=src uv run python src/replicate.py
PYTHONPATH=src uv run python src/label_split.py
PYTHONPATH=src uv run --group encoder python src/lengths.py
PYTHONPATH=src uv run python src/features.py
PYTHONPATH=src uv run python src/shape.py
PYTHONPATH=src uv run python src/process.py
PYTHONPATH=src uv run python src/folds.py
PYTHONPATH=src uv run python src/compare.py --split grouped --model churn
PYTHONPATH=src uv run python src/selection.py
PYTHONPATH=src uv run python src/contract.py
PYTHONPATH=src uv run python src/cost.py
PYTHONPATH=src uv run python src/smoke.py launch   # a dry run; see docs/smoke-test.md
docker pull --platform linux/amd64 swebench/sweb.eval.x86_64.django_1776_django-12209:latest
docker tag swebench/sweb.eval.x86_64.django_1776_django-12209:latest sweb-eval/django__django-12209:pilot
PYTHONPATH=src uv run python src/fullsuite.py --instance django__django-12209 \
  --submission 20241221_codestory_midwit_claude-3-5-sonnet_swe-search --shards 8 --parallel 4
```

The experiments checkout and the Verified revision are pinned, so the counts and rows reproduce. Because `src/graded.py`
reads each base commit's diff through `gh api`, it requires an authenticated `gh` CLI. The Docker images are `amd64`
only and run under Rosetta on Apple silicon.

## Tests

```bash
uv run python -m pytest
uv run ruff check
uv run ruff format --check
uv run mypy
```
