# Pilot

The pilot answers three questions before the corpus is labeled at scale: whether the runner reproduces the label Wang,
Pradel, and Liu put on the 877 patches, what one full-suite run costs, and how often a stored patch matches the patch
its resolved verdict was earned on.

## The corpus

`SWE-bench/experiments` at commit `40f164d` has 175 Verified entries with per-instance results: 135 with
`results/results.json` and 40 with only `per_instance_details.json`. They resolve 46,320 `(instance, submission)` pairs
over 474 of the 500 instances. One entry, `20260901_mini-v2.4.2_gemini-3-5-flash`, carries both files with the same 359
instances and is counted once.

The replication frame is the 877 resolved patches of the three submissions PatchDiff evaluates, all on Claude 3.5
Sonnet: CodeStory Midwit Agent with swe-search (311), Learn-by-interact (301), and OpenHands CodeAct v2.1 (265). Every
stored patch is byte-identical to the copy in PatchDiff's replication package. PatchDiff's archive labels 68
`functionality`, 36 `coding_conventions`, and 773 with no difference, matching the paper's 26, 23, and 19 incorrect
patches per tool.

## Stored patches against their graded runs

Each graded log in the submissions bucket prints `git diff <base_commit>` after the patch is applied. `src/graded.py`
compares that diff file by file against the stored `patch.diff` beside it, after subtracting both the base commit's own
diff (printed by `git show` into the same span) and the dependency pins the images write into `setup.py`,
`pyproject.toml`, and `tox.ini`.

| Submission | Match | Mismatch | No diff in the log |
|---|---|---|---|
| CodeStory | 300 | 10 | 1 |
| Learn-by-interact | 299 | 0 | 2 |
| OpenHands | 259 | 0 | 6 |

All 10 mismatches belong to CodeStory, whose metadata lists two or more attempts per instance, and in each case the
graded run applied a different patch from the one stored. In `django__django-11880` and `13012`, the stored patch only
adds a `reproduce_error.py` script, and the stored patch for `12708` is empty in both the bucket and PatchDiff's copy,
while each graded run applied a fix to Django itself.

`src/regrade.py` runs the SWE-bench harness on the 19 stored patches that are mismatches or have no diff in the log.

| Graded check | PatchDiff label | Resolved | Unresolved | Did not apply |
|---|---|---|---|---|
| Mismatch | `functionality` | 0 | 5 | 1 |
| Mismatch | none | 4 | 0 | 0 |
| No diff in the log | none | 9 | 0 | 0 |

Six of PatchDiff's 26 CodeStory positives are the six mismatches the harness does not resolve: `11880`, `12273`,
`13012`, `13279`, and `14771` fail one to nine `FAIL_TO_PASS` tests, and `12708` has no patch to apply. Their label
measures a stored patch that fails its own graded tests, not a plausible patch caught by the full suite. The other 62
of the 68 positives have a stored patch that matches its graded run, and every stored patch PatchDiff labels with no
difference resolves.

`django__django-13279` illustrates the case. The graded run changed `django/contrib/sessions/backends/base.py`, whereas
the stored patch rewrites `dumps`, `loads`, and `Signer.sign` in `django/core/signing.py`. Under the runner, its nine
`test_default_hashing_algorith_legacy_decode` tests (all `FAIL_TO_PASS`) error with `binascii.Error: Incorrect padding`.
PatchDiff records the same nine tests as its failing set, and the harness grades the stored patch unresolved with those
nine `FAIL_TO_PASS` tests failed. The paper describes the patch as passing "the tests in the PR-modified test files"
and failing "another developer test where the _legacy_decode function is tested", but that test is in the PR-modified
file and the stored patch fails it.

The nine logs with no usable diff print an empty `git diff` while the `git status` above it lists a modified source
file, so the log does not show what was graded. The harness resolves all nine stored patches.

## The runner

`src/fullsuite.py` runs one patch in the instance's SWE-bench image. The container applies the patch with the harness's
chain of apply commands, runs the dataset row's `eval_script` up to its start-of-tests marker (installing the repo and
applying the test patch), and then executes every file selected by PatchDiff's `is_test_file` as a separate invocation
of the row's test command under a 3,600-second timeout. A patch is marked wrong when a test passes under the gold patch
and fails or errors under the candidate, and then passes in all 20 gold reruns while failing in at least one of 20
candidate reruns.

The runner differs from PatchDiff in two places. PatchDiff wraps every modified function in a call-trace decorator and
prepends an import logger to every test file before running them, whereas the runner instruments nothing. PatchDiff
also applies the patch with `patch --fuzz=5` alone, whereas the runner uses the harness's apply chain, which falls back
to that same command.

Each file's output is read with SWE-bench's parser for the repository, with one correction for SymPy. SymPy's runner
ends the last test line of each file with the file status (`[OK]` or `[FAIL]`), and SWE-bench's parser reads a test's
status from the end of its line, so it reads no status for that test. A failure there survives only in its banner under
the key `file.py:test`, and the same test passing under gold is not read at all, so it can never differ. Stripping
the trailing file status before parsing restores it: unstripped, it hid the failing test of the control
`sympy__sympy-24443`, and stripping it changes no other SymPy label.

On the candidate side, the runner skips every file killed by the timeout under gold. Because a killed file produces no
test statuses, none of its tests pass under gold, and since a test is labeled only when it passes under gold, skipping
it changes no label. For the same reason, it skips candidate reruns of any file killed by the timeout in a gold rerun,
because a test is kept only when it passes in all 20. Each label records the skipped files.

The runs (one per file and 20 per file in a rerun) split into shards by index, so the script runs as N local containers
or as a Kubernetes Indexed Job (one completion per shard) and executes reruns of a slow file in parallel.

On `django__django-12209`, all three tools' stored patches match their graded runs, and PatchDiff marks all three wrong
on one test outside the test patch: `test_save_primary_with_default` in `tests/basic/tests.py`. Over the full suite
(1,350 test files and 13,309 tests under gold), the runner labels all three wrong on that test and no other. The test
passes in all 20 gold reruns and fails in the candidate reruns, with no file timeouts.

## Cost

Each side of `django__django-12209` ran as 8 shards, 4 containers at a time, on an 8-core Apple M3 under Rosetta.

| Side | Test-file seconds | Shard wall seconds |
|---|---|---|
| gold | 942 | 107 to 196 |
| CodeStory | 955 | 112 to 196 |
| Learn-by-interact | 1,040 | 114 to 215 |
| OpenHands | 1,045 | 112 to 208 |

Each file averages about 0.7 seconds of test time, so a Django side takes about 7 minutes of wall time in two waves of
four shards. Gold plus three patches plus 40 flaky reruns of one file took 26 minutes. PatchDiff's 3,600-second
per-file timeout and 420 GB cache suggest hours per patch, yet on Django a run takes minutes.

SymPy and pylint run for hours, and the timeout drives the cost. Because each timed-out file spends 3,600 seconds and
the candidate side skips every file killed under gold, gold runs longer than the candidate. Four SymPy instances ran as
8 shards and the rest as 32, 4 containers at a time.

| Instance | Shards | Gold files | Gold test-file seconds | Killed by the timeout | Candidate test-file seconds | Rerun seconds | Slowest gold shard, seconds |
|---|---|---|---|---|---|---|---|
| `pylint-dev__pylint-8898` | 32 | 1,091 | 19,126 | 5 | 1,074 | - | 3,650 |
| `sympy__sympy-12096` | 8 | 429 | 6,236 | 1 | 2,636 | 35,051 | 4,106 |
| `sympy__sympy-13372` | 8 | 451 | 15,560 | 1 | 11,935 | - | 5,282 |
| `sympy__sympy-13551` | 8 | 452 | 15,206 | 1 | 11,142 | 81 | 4,619 |
| `sympy__sympy-17139` | 8 | 498 | 39,799 | 4 | 24,688 | - | 8,819 |
| `sympy__sympy-17655` | 32 | 505 | 42,937 | 4 | 27,040 | 183 | 5,187 |
| `sympy__sympy-19954` | 32 | 549 | 46,448 | 4 | 28,368 | - | 7,014 |
| `sympy__sympy-20801` | 32 | 555 | 44,604 | 6 | 24,392 | 179 | 8,327 |
| `sympy__sympy-21847` | 32 | 575 | 48,752 | 6 | 49,028 | - | 7,242 |
| `sympy__sympy-24443` | 32 | 574 | 154,731 | 26 | 59,141 | 74 | not recorded |

Across these ten instances, 58 files killed by the timeout under gold spent 208,800 of the 433,399 gold test-file
seconds. On `sympy__sympy-24443` they account for 93,600 of 154,731 seconds, and on pylint they account for 18,000 of
19,126 seconds, where the killed files are lint inputs under `tests/functional`. A shard with a killed file runs at
least an hour, so the slowest shard sets a side's wall time and adding shards shortens only the shards without a
timeout. `sympy__sympy-12096` ran before the runner skipped files killed under gold, so its candidate ran every file
and its reruns executed `sympy/integrals/tests/test_integrals.py` 20 times (five to the timeout) after the file timed
out in a gold rerun. `sympy__sympy-24443`'s shards ran across several stopped runs and were kept on resume, so its wall
times are not recorded.

## The sample

`src/sample.py` draws 50 patches from the 877, stratified proportionally by repository with seed 20260: 25 Django,
7 SymPy, 4 scikit-learn, 3 matplotlib, 3 Sphinx, 2 astropy, 2 pytest, 2 xarray, 1 pylint, and 1 requests, across 49
instances. PatchDiff labels 4 of the 50 `functionality` and 2 `coding_conventions`, and 48 of the 50 match their graded
runs. Five positives whose stored patch matches its graded run are drawn separately as a positive control and kept out
of the rate.

| Wrong of 50 | Wilson 95% interval |
|---|---|
| 0 | 0.0% to 7.1% |
| 2 | 1.1% to 13.5% |
| 4 | 3.2% to 18.8% |

A sample of 50 checks whether the runner agrees with PatchDiff patch by patch, though it cannot pin the underlying rate
closer than about 8 percentage points in either direction.

## Results

The runner and PatchDiff agree on all 50 sample patches. Both call 44 correct, and both flag the 4 patches PatchDiff
labels `functionality` plus the 2 it labels `coding_conventions`. Six of 50 gives a rate of 5.6% to 23.8% (Wilson 95%).
Because the paper and `src/labels.py` count only `functionality` as wrong, the like-for-like sample count is 4 of 50
(3.2% to 18.8%) against PatchDiff's 68 of 877, and 3 of the 49 remaining once the stale `django__django-13012` is
dropped. `src/label_split.py` reports both counts and tests an automated rule that classifies a difference as a coding
convention whenever SymPy's code-quality check is the only confirmed failing test. That rule matches PatchDiff's
category on all 6 sample differences and on 4 of the 5 controls, missing only `sympy__sympy-20801`. One of the six
sample differences, CodeStory's `django__django-13012`, is a stored patch that only adds `reproduce_error.py` and
differs from its graded run, leaving 5 of 50 (4.3% to 21.4%) that match their graded runs and fail the full suite. The
runner also flags all five controls as wrong.

On the 11 patches both call wrong (the six sample differences and the five controls), the runner confirms the same
failing tests as PatchDiff on 10. The sole exception is the control `sympy__sympy-20801`: PatchDiff names
`test_UnevaluatedOnFree` in `sympy/assumptions/tests/test_sathandlers.py`, which passes under both gold and the patch
here, while the runner confirms only `sympy/testing/tests/test_code_quality.py::test_files`, failing with
"File ends with more than 1 newline" in `sympy/core/numbers.py`. Why PatchDiff saw `test_UnevaluatedOnFree` fail
remains open, and its call-trace decorator and import logger are the primary differences from the runner's execution of
that file.

Because a test is rerun only when it fails in the first pass, a single pass decides whether a flaky test is checked at
all. On `sympy__sympy-17655`, `test_issue_2787` in `sympy/concrete/tests/test_sums_products.py` failed in the
candidate's first pass of a superseded run and passed in this one, so the superseded run sent its file to the 20 reruns
and this run did not. Since the protocol is PatchDiff's, its labels depend on that first pass in the same way.
