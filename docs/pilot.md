# Pilot

The pilot answers three questions before the corpus is labeled at scale. Does the runner reproduce the label Wang,
Pradel, and Liu put on the 877 patches? What does one full-suite run cost? And how often is a stored patch the patch
its resolved verdict was earned on?

## The corpus

SWE-bench/experiments at commit `40f164d` has 175 Verified entries with per-instance results, 135 with
`results/results.json` and 40 with only `per_instance_details.json`. They resolve 46,320 (instance, submission)
pairs over 474 of the 500 instances. One entry, `20260901_mini-v2.4.2_gemini-3-5-flash`, carries both files with the
same 359 instances, and is counted once.

The replication frame is the 877 resolved patches of the three submissions PatchDiff evaluates, all on Claude 3.5
Sonnet: CodeStory Midwit Agent with swe-search (311), Learn-by-interact (301), and OpenHands CodeAct v2.1 (265). Every
stored patch is byte-identical to the copy in PatchDiff's replication package. PatchDiff's archive labels 68
`functionality`, 36 `coding_conventions`, and 773 with no difference, which matches the paper's 26, 23, and 19
incorrect patches per tool.

## Stored patches against their graded runs

Each graded log in the submissions bucket prints `git diff <base_commit>` after the patch is applied. `src/graded.py`
compares that diff with the stored `patch.diff` beside it, file by file, after it subtracts the base commit's own
diff, which `git show` printed into the same span, and the dependency pins the images write into `setup.py`,
`pyproject.toml`, and `tox.ini`.

| Submission | Match | Mismatch | No diff in the log |
|---|---|---|---|
| CodeStory | 300 | 10 | 1 |
| Learn-by-interact | 299 | 0 | 2 |
| OpenHands | 259 | 0 | 6 |

All 10 mismatches are CodeStory's, whose metadata lists two or more attempts per instance, and in each the graded run
applied a different patch from the one stored. In `django__django-11880` and `13012` the stored patch only adds a
`reproduce_error.py` script, and the stored patch for `12708` is empty, in the bucket and in PatchDiff's copy, while
each graded run applied a fix to Django itself.

`src/regrade.py` runs the SWE-bench harness on the 19 stored patches that are mismatches or have no diff in the log.

| Graded check | PatchDiff label | Resolved | Unresolved | Did not apply |
|---|---|---|---|---|
| Mismatch | `functionality` | 0 | 5 | 1 |
| Mismatch | none | 4 | 0 | 0 |
| No diff in the log | none | 9 | 0 | 0 |

Six of PatchDiff's 26 CodeStory positives are the six mismatches the harness does not resolve: `11880`, `12273`,
`13012`, `13279`, and `14771` fail one to nine FAIL_TO_PASS tests, and `12708` has no patch to apply. Their label
measures a stored patch that fails its own graded tests, not a plausible patch the full suite caught. The other 62 of
the 68 positives have a stored patch that matches its graded run, and every stored patch PatchDiff labels with no
difference resolves.

`django__django-13279` shows the case. The graded run changed `django/contrib/sessions/backends/base.py`. The stored
patch rewrites `dumps`, `loads`, and `Signer.sign` in `django/core/signing.py`, and under the runner its nine
`test_default_hashing_algorith_legacy_decode` tests, all FAIL_TO_PASS, error with `binascii.Error: Incorrect padding`.
PatchDiff records the same nine tests as its failing set, and the harness grades the stored patch unresolved with
those nine FAIL_TO_PASS tests failed. The paper describes the patch as passing "the tests in the
PR-modified test files" and failing "another developer test where the _legacy_decode function is tested". The test
is in the PR-modified file, and the stored patch fails it.

The nine logs with no usable diff print an empty `git diff` while the `git status` above it lists a modified source
file, so the log does not show what was graded. The harness resolves all nine stored patches.

## The runner

`src/fullsuite.py` runs one patch in the instance's SWE-bench image. The container applies the patch with the
harness's chain of apply commands, runs the dataset row's `eval_script` up to its start-of-tests marker, which
installs the repo and applies the test patch, and then runs every file PatchDiff's `is_test_file` selects, each as its
own invocation of the row's test command under a 3,600-second timeout. A patch is wrong when a test passes under the
gold patch and fails or errors under it, and the test passes in all 20 gold reruns and fails in at least one of 20
reruns under the patch.

The runner differs from PatchDiff in two places. PatchDiff wraps every function the patch modified in a call-trace
decorator and prepends an import logger to every test file before it runs them, and the runner instruments nothing.
PatchDiff applies the patch with `patch --fuzz=5` alone, and the runner uses the harness's chain, which falls back to
the same command.

The runner also skips, on the candidate side, every file the timeout killed under gold. A killed file keeps no test
statuses, so none of its tests passes under gold, and a test is labeled only when it passes under gold, so the skip
changes no label. For the same reason it skips the candidate reruns of a file the timeout killed in any gold rerun,
since a test is kept only when it passes in all 20. Each label lists the skipped files.

The runs, one per file and 20 per file in a rerun, split into shards by index, so the script runs as N local
containers or as a Kubernetes Indexed Job, one completion per shard, and the reruns of one slow file run in parallel.

On `django__django-12209`, all three tools' stored patches match their graded runs and PatchDiff marks all three
wrong on one test outside the test patch, `test_save_primary_with_default` in `tests/basic/tests.py`. Over the full
suite, 1,350 test files and 13,309 tests under gold, the runner labels all three wrong on that test and no other. The
test passes in all 20 gold reruns and fails in the candidate reruns, and no file timed out.

## Cost

Each side of `django__django-12209` ran as 8 shards, 4 containers at a time, on the M3 with 8 cores under Rosetta.

| Side | Test-file seconds | Shard wall seconds |
|---|---|---|
| gold | 942 | 107 to 196 |
| CodeStory | 955 | 112 to 196 |
| Learn-by-interact | 1,040 | 114 to 215 |
| OpenHands | 1,045 | 112 to 208 |

A file averages about 0.7 seconds of test time, and a Django side takes about 7 minutes of wall time in two waves of
four shards. Gold plus three patches plus 40 flaky reruns of one file took 26 minutes. PatchDiff's 3,600-second
per-file timeout and 420 GB cache suggest hours a patch, and on Django the run is minutes.

## The sample

`src/sample.py` draws 50 patches from the 877, stratified by repo in proportion with seed 20260: 25 Django, 7 SymPy,
4 scikit-learn, 3 matplotlib, 3 Sphinx, 2 astropy, 2 pytest, 2 xarray, 1 pylint, and 1 requests, over 49 instances.
PatchDiff labels 4 of the 50 `functionality` and 2 `coding_conventions`, and 48 of the 50 match their graded runs.
Five positives whose stored patch matches its graded run are drawn apart as a positive control and kept out of the
rate.

| Wrong of 50 | Wilson 95% interval |
|---|---|
| 0 | 0.0% to 7.1% |
| 2 | 1.1% to 13.5% |
| 4 | 3.2% to 18.8% |

A sample of 50 shows whether the runner agrees with PatchDiff patch by patch. It cannot pin the rate closer than
about 8 points either way.
