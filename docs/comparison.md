# Feature table comparison

The first comparison measures the three feature tables (`diff`, `shape`, and `process`) against churn alone on
PatchDiff's labels. Churn alone ranked wrong patches at about twice chance on every split, and no feature table cleared
the pre-committed rule over churn on any split. Joined to churn, only all three tables together cleared it, on one
split of four.

## Setup

The folds (`a3b35e9`) and the comparison script with its rule (`a10da88`) were committed before any score was
computed. The bootstrap intervals (`ccc4a66`) were added after churn's point scores and change only the reporting, and
the `shape` table's split of net counts (`0774f92`) was made before the `shape` table was scored.

The corpus consists of PatchDiff's labels on the 877 resolved SWE-bench Verified patches from three Claude 3.5 Sonnet
agents. The main set drops the six stale positives, patches PatchDiff labels wrong whose stored patch fails its own
graded tests, leaving 871 patches with 62 wrong (7.1%). A sensitivity check keeps all 877 patches with 68 wrong (7.8%).

Three cross-validation schemes test generalization, with all fold files committed under `folds/`. The grouped split
uses stratified five-fold cross-validation grouped by issue across five repeats with seeds 0 to 4, averaging
out-of-fold predictions over the repeats so the up to three patches of one issue never sit on both sides. Two transfer
splits evaluate leave one repository out (12 folds) and leave one agent out (3 folds).

Each model is logistic regression per `docs/model-choice.md`, with features transformed by `log1p` and z-scored on the
training fold, L2 regularization with `C` chosen by issue-grouped inner cross-validation on log loss, and no class
weights. Predictions are pooled across folds before scoring because four repositories have no wrong patch. Before
scoring, ten net counts (after minus before) in the `shape` table that went negative were split per file into an added
count and a removed count, raising the table from 20 to 32 features. On all 877 patches, each added count minus its
removed count reproduces the old net count.

Average precision is the main metric (chance is the base rate, 0.071), reported alongside recall when a reviewer checks
the top 10% of patches (chance 10%) and ROC-AUC. Every score carries a 95% interval from 2,000 bootstrap resamples of
issues. Under the pre-committed rule, a feature table adds over churn (lines added plus lines deleted) only if the 95%
interval of the paired difference in average precision, computed on the same folds and resamples, has its low end above
zero.

## Results

The table below reports average precision with its 95% interval for each model and split. For `diff`, `shape`, and
`process`, the value after the slash is the paired difference in average precision against `churn` with its 95%
interval.

| Model | Grouped | Leave repo out | Leave agent out | 68 check |
|---|---|---|---|---|
| `churn` | 0.142 (0.092 to 0.235) | 0.134 (0.083 to 0.227) | 0.139 (0.092 to 0.228) | 0.147 (0.097 to 0.237) |
| `diff` (17 features) | 0.176 (0.116 to 0.292) / +0.034 (-0.026 to +0.107) | 0.148 (0.093 to 0.249) / +0.015 (-0.055 to +0.092) | 0.181 (0.108 to 0.271) / +0.042 (-0.026 to +0.104) | 0.171 (0.109 to 0.269) / +0.023 (-0.047 to +0.100) |
| `shape` (32 features) | 0.099 (0.065 to 0.162) / -0.043 (-0.106 to -0.003) | 0.108 (0.067 to 0.195) / -0.026 (-0.090 to +0.036) | 0.127 (0.080 to 0.209) / -0.012 (-0.069 to +0.041) | 0.108 (0.072 to 0.171) / -0.040 (-0.095 to -0.004) |
| `process` (14 features) | 0.124 (0.081 to 0.207) / -0.018 (-0.095 to +0.042) | 0.113 (0.071 to 0.191) / -0.021 (-0.098 to +0.039) | 0.115 (0.074 to 0.185) / -0.024 (-0.098 to +0.036) | 0.152 (0.096 to 0.238) / +0.004 (-0.067 to +0.069) |

On the secondary metrics, `churn` alone reached 24.2% recall in the top 10% (13.8% to 36.7%) and 0.649 ROC-AUC on the
grouped split, 24.2% recall and 0.591 ROC-AUC on leave repo out, 25.8% recall and 0.647 ROC-AUC on leave agent out, and
22.1% recall and 0.627 ROC-AUC on the 68 check. Over the three main splits (grouped, leave repo out, and leave agent
out), `diff` reached 22.6% recall in the top 10% on each split and ROC-AUC of 0.685, 0.611, and 0.671. Over the same
three splits, `shape` scored ROC-AUC of 0.549, 0.509, and 0.603, while `process` scored 0.628, 0.566, and 0.602.

## What the results show

Churn alone ranked wrong patches at about twice chance on every split, and the low end of its 95% interval stayed above
chance across all four splits. No feature table added over churn under the rule on any split.

Among the three tables, `diff` led churn by +0.015 to +0.042 in average precision on every split, but every paired
difference interval included zero. Scored alone, `shape` ranked worse than churn on the grouped split (-0.043, interval
-0.106 to -0.003) and on the 68 check (-0.040, interval -0.095 to -0.004), with the entire interval below zero on both.
The `process` table fell within noise of churn on every split.

With 62 positives in the main set, the bootstrap intervals are wide as predicted, so settling a lead of the `diff`
table's size requires more labeled patches and makes the case for the label farm.

## Churn plus each table

Because `diff` already includes lines added and lines deleted while `shape` and `process` do not, the second comparison
joins the churn column to each table and scores the joined model against churn alone under the same folds and rule.
`churn+all` joins churn to all three tables, 64 columns.

| Model | Grouped | Leave repo out | Leave agent out | 68 check |
|---|---|---|---|---|
| `churn+shape` | 0.106 / -0.036 (-0.095 to +0.002) | 0.100 / -0.034 (-0.096 to +0.013) | 0.133 / -0.006 (-0.059 to +0.044) | 0.109 / -0.038 (-0.089 to -0.001) |
| `churn+process` | 0.144 / +0.002 (-0.055 to +0.052) | 0.128 / -0.006 (-0.072 to +0.045) | 0.158 / +0.019 (-0.047 to +0.086) | 0.161 / +0.013 (-0.046 to +0.075) |
| `churn+all` | 0.148 / +0.007 (-0.049 to +0.065) | 0.134 / -0.000 (-0.060 to +0.059) | 0.203 / +0.064 (+0.003 to +0.134) | 0.145 / -0.003 (-0.058 to +0.050) |

Each cell gives the model's average precision, then its paired difference against churn with the 95% interval.

`churn+all` passes the rule on leave agent out alone, at 0.203 against churn's 0.139 and 35.5% of wrong patches in the
top 10%, while on the grouped split it adds +0.007 and on leave repo out nothing. One pass among the 12 combined
comparisons is about what chance gives at a 95% interval each, so the pass is a lead to retest on the larger corpus,
not a finding that the features add over churn. Adding `shape` lowers average precision even beside churn, with the
interval below zero on the 68 check and touching zero on the grouped split, which points to its 32 columns adding noise
at 62 positives and to the elastic net's short list as the next test. `process` beside churn stays within noise.

## How to reproduce

Generate the fold files and run the comparison script for each split and model:

```sh
PYTHONPATH=src uv run python src/folds.py
PYTHONPATH=src uv run python src/compare.py --split {grouped,repo,agent} --model {churn,diff,shape,process,churn+shape,churn+process,churn+all} [--positives 68]
```

Each run writes its output to `data/derived/compare_<model>_<split>_<positives>.json`.
