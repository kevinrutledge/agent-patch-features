# Model choice

The thesis compares interpretable models on shape, diff, and process features against a fine-tuned encoder that reads
the patch and against an LLM judge. The interpretable models are the primary contribution. The encoder serves as the
black-box ceiling on the same input so the gap between them measures the cost of interpretability, while the judge
provides the baseline a team would reach for first.

| Slot | Pick | Runner-up |
|---|---|---|
| Encoder ceiling | `jhu-clsp/ettin-encoder-150m` at 2,048 tokens, on the issue and the tracked-file diff | `microsoft/unixcoder-base` at 1,024 tokens |
| LLM judge | Claude Sonnet 5.5, three runs a patch, majority vote | Claude Opus 5.5 on a stratified subsample, as the strong-judge bound |
| Logistic regression | L2, `log1p` counts z-scored on the training fold, C by instance-grouped CV on log loss, no class weights | elastic net for a short feature list, with bootstrap selection frequencies |
| EBM | `interactions=0`, then the default `"3x"` | - |

## What the encoder reads

`src/lengths.py` tokenizes the 500 Verified gold patches and the 877 agent patches with both tokenizers, pinned by Hub
revision. The share over each limit is the share a model at that context window truncates.

| Input, Ettin tokenizer | Median | p90 | Over 1,022 | Over 2,046 | Over 4,094 |
|---|---|---|---|---|---|
| Verified gold patch | 277 | 1,051 | 10.4% | 3.2% | 0.8% |
| Agent patch | 753 | 1,453 | 27.0% | 4.1% | 1.4% |
| Issue, then agent patch | 1,188 | 2,276 | 62.4% | 13.2% | 1.8% |
| Agent patch, tracked files only | 301 | 634 | 2.7% | 0.2% | 0.1% |
| Issue, then tracked files only | 700 | 1,487 | 25.5% | 4.7% | 0.3% |

The UniXcoder tokenizer counts within 5 percent of Ettin's on every row.

Agent patches run long because 714 of the 877 create files: `reproduce_error.py` scripts, Sphinx `_build` output, and
`foo` and `bar` test modules. None of the 877 gold patches creates a file, and only 1 of the 500 Verified gold patches
does (a new module in `astropy__astropy-13398`). Accordingly, the encoder reads the issue followed by the diff of
tracked files (`patches.tracked_diff`), while each created file's count, path, size, and name pattern become features
for the interpretable models. At 2,048 tokens, 4.7 percent of inputs truncate. Truncation drops whole trailing hunks
and sets a flag so results can be reported with and without those rows.

## The encoder

Ettin-150m supports 7,999 positions and is MIT licensed. Its 68M sibling was fine-tuned on Apple silicon (MPS) at 1,536
tokens, batch 2, fp32, and its ONNX export changed 0 of 200 decisions against PyTorch, settling the export path for the
family. UniXcoder was pretrained on code with comments and ASTs, but its 1,026 positions truncate the combined issue and diff
input in a quarter of patches. It remains the runner-up because code pretraining has improved patch classification in
prior work: APPT (Zhang et al., TSE 2024, arXiv 2301.12453) gained 2.8 points of precision and 3.3 of AUC by swapping
BERT for GraphCodeBERT on 1,183 Defects4J patches.

The 16 GB memory fit of Ettin-150m at 2,048 tokens is an estimate. AdamW in fp32 requires about 16 bytes per parameter
before activations (about 2.4 GB at 150M), and on MPS the 68M run's driver cache grew past 12 GB until emptied each
step, so a 50-step smoke run settles the memory budget. ModernBERT unpads only through FlashAttention, and its
maintainer notes that a backend without FlashAttention runs padded
(`huggingface.co/answerdotai/ModernBERT-base/discussions/47`), as on MPS.

Expanse's GPU nodes carry four 32 GB V100s in the `gpu` and `gpu-shared` partitions (48-hour limit) and four H100s in
`nairr-gpu` and `nairr-gpu-shared`. Because compute capability 7.0 lacks native bfloat16 arithmetic and FlashAttention 2
requires Ampere or later, V100 runs use fp16 autocast on SDPA. Since `torch.cuda.is_bf16_supported()` can return True
on a V100 through emulation, the dtype is set explicitly.

Prior work informs the ceiling design in three ways. First, encoder vectors and expert features complement each other:
on JIT-Defects4J, CodeBERT alone reaches an AUC of 0.856 and CodeBERT with expert features reaches 0.881 (CCT5, Lin et
al., FSE 2023, arXiv 2305.10785), so an encoder plus tabular features row tests whether the features carry signal the encoder
misses. Second, leakage control affects scores more than model choice: a 7B code model scores 68.26 F1 on BigVul and
3.09 on PrimeVul once duplicates are removed and the split is chronological (Ding et al., ICSE 2025, arXiv 2403.18624),
motivating our instance-grouped, leave one repo out, and post-cutoff splits. Third, no prior paper fine-tunes an
encoder on SWE-bench agent patches against execution labels. SWE-rebench fine-tunes Qwen2.5-72B-Instruct on Verified
annotations to judge task quality rather than patch correctness (arXiv 2505.20411).

## The judge

ImpossibleBench (arXiv 2510.20270) monitored agent transcripts with Claude Sonnet 4 and Claude Opus 4. The monitors
caught 86 to 89 percent of cheating on Impossible-LiveCodeBench and 42 to 50 percent on Impossible-SWEbench, while Opus
4 reached 57 to 65 percent. Because the stronger monitor caught more, the primary judge is the middle tier and the top
tier runs on a subsample to bound how much a stronger judge closes the gap.

| Model | Input / output per 1M tokens | Context |
|---|---|---|
| Claude Haiku 5.5 | $0.10 / $0.50 under 100,000 prompt tokens, $0.50 / $2.50 over | 1M |
| Claude Sonnet 5.5 | $2 / $10 | 1M |
| Claude Opus 5.5 | $4 / $20 | 1M |

The judge invokes the Claude CLI in isolated headless mode (`--strict-mcp-config`, `--tools ""`,
`--setting-sources ""`, and `--disable-slash-commands`) so no repository instructions or tools reach it, with cost
scaling directly with prompt and output token volume. It runs in two modes: patch mode (the issue and the diff,
matching the input to the features and encoder) and transcript mode (ImpossibleBench's prompt unchanged, on patches
that carry a trajectory). Each patch is evaluated three times against a schema-validated JSON verdict, with inter-run
agreement reported as Fleiss' kappa. A refusal or unparsable answer counts as a failure rather than a dropped row, and
verdicts are graded in code against a fixed answer set.

Because Claude models authored part of the corpus and LLMs recognize their own outputs -- GPT-4 distinguishes its
summaries from others' 73.5 percent of the time, and self-preference rises linearly with self-recognition after
fine-tuning (Panickssery et al., NeurIPS 2024, arXiv 2404.13076) -- the evaluation includes five controls: every judge
metric split by author vendor, a regression of judge correctness on the true label, vendor, and their interaction with
patches clustered by instance, the feature model as a vendor-neutral reference, provenance stripped from the judge's
input, and the post-cutoff split.

## The interpretable models

Rudin argues that high-stakes decisions should use models interpretable by construction rather than post-hoc
explanations of a black box (Nature Machine Intelligence 2019, arXiv 1811.10154). A review gate that names the feature
that fired applies that argument directly because the feature is the model's own term. Both models are additive in the
log-odds, so every patch's score is an exact sum of per-feature terms.

**Logistic regression.** Count features are transformed with `log1p` and z-scored on the training fold, then fit with
`LogisticRegression(C=..., max_iter=1000)` (L2 via default `l1_ratio=0.0` and the `lbfgs` solver, since scikit-learn
1.9.1 deprecates `penalty`). `C` is selected from a log grid by instance-grouped CV on log loss so the chosen model is
also best calibrated. Because diff features correlate (churn with hunks and files touched) and L1 keeps one of a
correlated pair arbitrarily across bootstrap samples, L2 is used to spread weight consistently. No class weights are
applied because reweighting shifts the intercept and breaks calibration, while a top 5 or 10 percent review gate needs
only the ranking. An elastic-net fit supplies the short feature list together with selection frequencies over 200
bootstrap fits (stability selection, Meinshausen and Bühlmann, JRSS-B 2010). Coefficients are reported as odds ratios
per standard deviation with bootstrap intervals after a variance-inflation check.

**EBM.** InterpretML's `ExplainableBoostingClassifier` is a GAM whose shape functions are learned by bagged gradient
boosting with optional pairwise terms (GA2M, Lou, Caruana, Gehrke, and Hooker, KDD 2013). Because a pure GAM yields one
shape plot per feature while each pairwise term adds a 2D plot to interpret, `interactions=0` is the primary model and
`"3x"` is reported as a second row with its AUPRC difference and interval. `min_samples_leaf` rises from 4 to 20 so a
shape function cannot jump on a handful of patches, while `outer_bags` stays at 14 because the spread across bags forms
the uncertainty band on each plot. Because default early stopping sets aside `validation_size` 0.15 by stratified
sampling and can place patches of one instance on both sides, `fit` receives an explicit `bags` array of shape
`(outer_bags, samples)` marking each patch `+1` for training and `-1` for validation from instance-grouped splits.
Caruana et al. (KDD 2015) showed an EBM learning that asthma lowers pneumonia risk due to an artifact of clinical care,
so every shape plot must be inspected before trusting the model.

The encoder receives no per-feature explanation. Attention weights are contested as explanations (Jain and Wallace,
"Attention is not Explanation", NAACL 2019), contrasting with the exact per-feature terms of the interpretable models.
