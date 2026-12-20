# agent-patch-features

Preregistered evaluation pipeline testing diff, AST code shape, and trajectory features against simple patch churn across 877 resolved SWE-bench Verified patches, plus a sharded Kubernetes / k3s labeling harness.

---

## Problem

An automated coding patch can pass the grading tests in a benchmark and still break another developer test in the repository. Wang, Pradel, and Liu (ICSE 2026) ran every developer test under **877 resolved SWE-bench Verified patches** and found **68** that failed a developer test the gold patch passes.

- **What goes wrong with naive ML evaluation:** Random train/test splits leak repository names and sibling patches of the same GitHub issue across splits, making high dimensional AST features look artificially predictive on only 62 clean wrong patches.
- **Core question:** Do interpretable diff, code shape, or edit trajectory features improve failure detection over simply sorting by patch size (churn), once issue, repository, and agent identity are held out strictly?

```mermaid
flowchart TD
    A["877 Resolved SWE-bench\nVerified Patches"] --> B["Quarantine & Audit\nDrop 6 stale positives\n871 clean / 62 wrong"]
    B --> C["Locked Folds\nGrouped | Leave Repo Out |\nLeave Agent Out"]
    C --> D["Feature Families vs Churn\nDiff (17) | AST Shape (32) |\nProcess (14)"]
    D --> E["Paired Issue Bootstrap\n2,000 draws -> Motivates\nk3s Spot Label Farm"]
```

---

## Baselines

Before testing 64 engineered features, the study locks a single preregistered baseline and decision rule in git (`folds/` + `src/compare.py`):

- **Baseline:** Rank patches strictly by **churn** (lines added plus lines deleted).
- **Locked rule:** A feature family beats churn only if the **lower bound of its 95% paired bootstrap difference** in average precision (resampled by issue across 2,000 draws) clears `0.000`.

---

## Results

<p align="center">
  <img src="docs/figures/churn-vs-feature-tables.svg" alt="Average precision across grouped, leave-repo-out, and leave-agent-out splits with 95% paired bootstrap differences vs. churn" width="820" />
  <br />
  <em>Fig. 1. Average precision across locked evaluation splits (left) and 95% paired bootstrap differences against the churn baseline across 871 clean SWE-bench patches (right).</em>
</p>

Measured on the 871 clean patches (62 wrong, `0.071` chance base rate, with full tables in [docs/comparison.md](docs/comparison.md)):

| Model | Grouped AP | Leave Repo Out | Leave Agent Out | What It Means |
| --- | ---: | ---: | ---: | --- |
| **Churn baseline** | **0.142** | **0.134** | **0.139** | Ranks wrong patches at **~2× chance** on every split (`24.2%` recall in top 10%) |
| Diff (17 features) | 0.176 (`+0.034`) | 0.148 (`+0.015`) | 0.181 (`+0.042`) | Leads churn point-wise, yet every 95% paired interval still crosses zero |
| Process (14 features) | 0.124 (`-0.018`) | 0.113 (`-0.021`) | 0.112 (`-0.027`) | Falls within bootstrap noise of churn across splits |
| AST Shape (32 features) | 0.099 (`-0.043`) | 0.108 (`-0.026`) | 0.127 (`-0.012`) | **Degrades precision** below churn (`[-0.106, -0.003]` on grouped split) |

---

## Failure Modes and Code Map

- **Why negative results save months:** Combining churn with all 64 features cleared zero on only 1 of 12 combined checks (leave one agent out `0.200` AP), right at the 95% false positive rate. Rather than overfitting 62 positives, the evidence proves we must scale labeled patches first, motivating the AWS k3s spot label farm ([docs/cost.md](docs/cost.md), [src/smoke.py](src/smoke.py)).
- **Data contract quarantine:** Six patches labeled wrong in PatchDiff failed their own graded tests when rechecked against stored diffs (`src/contract.py` quarantines them automatically).
- **Key files and interactive app:**
  - Interactive split and paired CI explorer: [krutledge.com/apps/agent-patch-features/](https://krutledge.com/apps/agent-patch-features/)
  - Locked folds and paired bootstrap comparison: [src/folds.py](src/folds.py) · [src/compare.py](src/compare.py)
  - Feature extractors (diff, AST shape, trajectory process): [src/features.py](src/features.py) · [src/shape.py](src/shape.py) · [src/process.py](src/process.py)
  - Sharded Kubernetes runner and AWS spot smoke test: [src/fullsuite_k8s.py](src/fullsuite_k8s.py) · [docs/smoke-test.md](docs/smoke-test.md)

---

## Running & Verifying Locally

```bash
uv sync --locked
PYTHONPATH=src uv run python src/folds.py
PYTHONPATH=src uv run python src/compare.py --split grouped --model churn
uv run python scripts/render_figure.py

# Verification suite
uv run python -m pytest
uv run ruff check
uv run ruff format --check
uv run mypy
```

See [docs/pilot.md](docs/pilot.md), [docs/model-choice.md](docs/model-choice.md), [docs/comparison.md](docs/comparison.md), and [docs/cost.md](docs/cost.md) for the full reproduction steps and data manifests.

## License

MIT. See [LICENSE](LICENSE).
