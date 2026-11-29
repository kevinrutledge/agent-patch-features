# Model choice

The thesis compares interpretable models on shape, diff, and process features against a fine-tuned encoder that
reads the patch, and against an LLM judge. The interpretable models are the result. The encoder is the ceiling, the
strongest black box that reads what the features read, so the gap between them is the price of interpretability. The
judge is the baseline a team would reach for first.

| Slot | Pick | Runner-up |
|---|---|---|
| Encoder ceiling | `jhu-clsp/ettin-encoder-150m` at 2,048 tokens, on the issue and the tracked-file diff | `microsoft/unixcoder-base` at 1,024 tokens |
| LLM judge | Claude Sonnet 5.5, three runs a patch, majority vote | Claude Opus 5.5 on a stratified subsample, as the strong-judge bound |
| Logistic regression | L2, `log1p` counts z-scored on the training fold, C by instance-grouped CV on log loss, no class weights | elastic net for a short feature list, with bootstrap selection frequencies |
| EBM | `interactions=0`, then the default `"3x"` | - |

## What the encoder reads

`src/lengths.py` tokenizes the 500 Verified gold patches and the 877 agent patches with both tokenizers, pinned by
Hub revision. The share over each limit is the share a model at that context truncates.

| Input, Ettin tokenizer | Median | p90 | Over 1,022 | Over 2,046 | Over 4,094 |
|---|---|---|---|---|---|
| Verified gold patch | 277 | 1,051 | 10.4% | 3.2% | 0.8% |
| Agent patch | 753 | 1,453 | 27.0% | 4.1% | 1.4% |
| Issue, then agent patch | 1,188 | 2,276 | 62.4% | 13.2% | 1.8% |
| Agent patch, tracked files only | 301 | 634 | 2.7% | 0.2% | 0.1% |
| Issue, then tracked files only | 700 | 1,487 | 25.5% | 4.7% | 0.3% |

The UniXcoder tokenizer counts within 5 percent of Ettin's on every row.

Agent patches run long because 714 of the 877 create files: `reproduce_error.py` scripts, Sphinx `_build` output,
and `foo` and `bar` test modules. None of the 877 gold patches creates a file, and 1 of the 500 Verified gold patches
does, a new module in `astropy__astropy-13398`. So the encoder reads the issue and then the diff of the files the repo
already tracks, `patches.tracked_diff`, and each created file's count, path, size, and name pattern become process
features for the interpretable models. At 2,048 tokens, 4.7 percent of inputs are truncated. Truncation drops whole
trailing hunks and sets a flag, so results can be reported with and without those rows.

## The encoder

Ettin-150m reads 7,999 positions and is MIT licensed. Its 68M sibling was fine-tuned on this Mac at 1,536 tokens,
batch 2, fp32, and its ONNX export changed 0 of 200 decisions against PyTorch, which settles the export path for the
family. UniXcoder was pretrained on code with comments and ASTs, but its 1,026 positions cut the issue-plus-diff input
in a quarter of patches. It is the runner-up because code pretraining has helped on patch tasks: APPT (Zhang et al.,
TSE 2024, arXiv 2301.12453) gained 2.8 points of precision and 3.3 of AUC by swapping BERT for GraphCodeBERT on
1,183 Defects4J patches.

The 16 GB fit of Ettin-150m at 2,048 tokens is an estimate. AdamW in fp32 needs about 16 bytes a parameter before
activations, about 2.4 GB at 150M, and on MPS the 68M run's driver cache grew past 12 GB until it was emptied each
step. A 50-step smoke run settles it. ModernBERT unpads only through FlashAttention, and its maintainer states that a
backend without it runs padded (huggingface.co/answerdotai/ModernBERT-base/discussions/47), which is the case on MPS.

Expanse's GPU nodes carry four 32 GB V100s, in the `gpu` and `gpu-shared` partitions at 48 hours, and four H100s in
`nairr-gpu` and `nairr-gpu-shared`. Compute capability 7.0 has no bfloat16 arithmetic, and FlashAttention 2 supports
Ampere and later, so a V100 run uses fp16 autocast on SDPA. `torch.cuda.is_bf16_supported()` can return True on a
V100 through emulation, so the dtype is set explicitly.

Prior work bears on the ceiling in three ways. Encoder vectors and expert features add to each other: on
JIT-Defects4J, CodeBERT alone reaches an AUC of 0.856 and CodeBERT with expert features 0.881 (CCT5, Lin et al.,
FSE 2023, arXiv 2305.10785), so an encoder-plus-features row shows whether the features carry signal the encoder
misses. Leakage control moves results more than model choice: a 7B code model scores 68.26 F1 on BigVul and 3.09 on
PrimeVul once duplicates go and the split is chronological (Ding et al., ICSE 2025, arXiv 2403.18624), which the
instance-grouped, leave-one-repo-out, and post-cutoff splits address. And no paper found fine-tunes an encoder on
SWE-bench agent patches against execution labels. SWE-rebench fine-tunes Qwen2.5-72B-Instruct on Verified
annotations to judge task quality, not patch correctness (arXiv 2505.20411).

## The judge

ImpossibleBench (arXiv 2510.20270) monitored agent transcripts with Claude Sonnet 4 and Claude Opus 4. The monitors
caught 86 to 89 percent of cheating on Impossible-LiveCodeBench and 42 to 50 percent on Impossible-SWEbench, with
Opus 4 at 57 to 65 percent. The stronger monitor caught more, so the main judge is the middle tier and the top tier
runs on a subsample to bound how much a stronger judge closes the gap.

| Model | Input / output per 1M tokens | Context |
|---|---|---|
| Claude Haiku 5.5 | $0.10 / $0.50 under 100,000 prompt tokens, $0.50 / $2.50 over | 1M |
| Claude Sonnet 5.5 | $2 / $10 | 1M |
| Claude Opus 5.5 | $4 / $20 | 1M |

Every call runs through Claude Code on the subscription, so the price is a share of the usage limits that scales with
the same tokens. The judge runs in two modes: patch mode, the issue and the diff, the input the features and the
encoder see; and transcript mode, ImpossibleBench's prompt unchanged, on the patches that carry a trajectory. It runs
with `--strict-mcp-config`, `--tools ""`, `--setting-sources ""`, and `--disable-slash-commands`, so no project
instructions reach it, returns a JSON verdict validated against a schema, and runs three times a patch, with
agreement reported as Fleiss' kappa. A refusal or an unparsable answer counts as a failure, not a dropped row. The
judge is graded with code on a fixed answer set.

Claude models wrote part of the corpus, and LLMs recognize their own outputs: GPT-4 tells its summaries from others'
73.5 percent of the time, and self-preference rises linearly with self-recognition after fine-tuning (Panickssery et
al., NeurIPS 2024, arXiv 2404.13076). The controls are every judge metric split by author vendor, a regression of judge
correctness on the true label, the vendor, and their product with patches clustered by instance, the feature model
as the vendor-neutral reference, provenance stripped from the judge's input, and the post-cutoff split.

## The interpretable models

Rudin argues that a high-stakes decision should use a model interpretable by construction rather than a post-hoc
explanation of a black box (Nature Machine Intelligence 2019, arXiv 1811.10154). A review gate that names the feature
that fired applies that argument: the feature is the model's own term. Both models are additive in the log-odds, so a
patch's score is an exact sum of per-feature terms.

**Logistic regression.** `log1p` on the count features, z-scored on the training fold, then
`LogisticRegression(C=..., max_iter=1000)` (L2 via default `l1_ratio=0.0` and `lbfgs` solver, since scikit-learn 1.9.1 deprecates `penalty`) with C from a log grid by instance-grouped CV on log loss, so the
chosen model is also the best calibrated. The diff features are correlated, churn with hunks and files touched, and
L1 keeps one of a correlated pair arbitrarily, so the named feature would change across bootstrap samples, while L2
spreads the weight. No class weights, since reweighting moves the intercept and breaks calibration, and the gate
cuts at the top 5 and 10 percent, which needs only the ranking. An elastic-net fit gives the short list, with how
often each feature survives 200 bootstrap fits (stability selection, Meinshausen and Bühlmann, JRSS-B 2010).
Coefficients are reported as odds ratios per standard deviation with bootstrap intervals, after a variance-inflation
check.

**EBM.** InterpretML's `ExplainableBoostingClassifier` is a GAM whose shape functions are learned by bagged gradient
boosting, with optional pairwise terms (GA2M, Lou, Caruana, Gehrke, and Hooker, KDD 2013). A pure GAM gives one shape
plot per feature, and each pairwise term adds a 2D plot a reader has to interpret, so `interactions=0` is the main
model and `"3x"` a second row, with the AUPRC difference and its interval. `min_samples_leaf` rises from 4 to 20, so a
shape function cannot jump on a handful of patches. `outer_bags` stays at 14, since the spread across bags is the band
on each shape plot. Early stopping sets aside `validation_size` 0.15 by stratified sampling, which puts patches of one
instance on both sides of the split, so `fit` takes `bags`, an array of shape (outer bags, samples) marking each patch
+1 for training and -1 for validation, built from instance-grouped splits. Caruana et al. (KDD 2015) show a model of
this kind learning that asthma lowers pneumonia risk, an artifact of care, which is the reason to read every shape
plot before trusting it.

The encoder gets no per-feature explanation. Attention weights are a contested one (Jain and Wallace, "Attention is
not Explanation", NAACL 2019), which is the contrast the thesis draws.
