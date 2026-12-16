# Label farm cost

The projection charges gold once per issue and a candidate run per patch, priced per repository from the 55 instances
measured in the pilot. Because a larger corpus on SWE-bench Verified adds patches from more agents on the same 500
issues, gold stops growing at 500 issues while candidate time scales with every patch. `src/cost.py` writes the numbers
to `data/derived/cost.json` from the gitignored run records under `data/runs`, so the projection reproduces wherever
those pilot run logs are present.

## Cost per repository

SymPy dominates the total. Across its 9 measured instances, a SymPy issue averaged 13.1 container-hours for gold and
8.1 hours per patch because files killed by the one-hour timeout consumed most of that time, whereas a Django issue
averaged 0.27 hours for gold and 0.27 hours per patch across 27 instances. Pylint's single measured instance spent
5.3 hours on gold and 0.3 hours on its patch because the candidate side skips lint inputs that timed out under gold.
Seven repositories have two or fewer measured instances (`astropy`, `pydata`, `pytest`, `psf`, and `pylint`) or none
(`seaborn` and `flask`). Unmeasured repositories draw from every measured instance, pricing their few patches near the
pooled mean.

## Projection

Container-hours carry a 95% interval from 2,000 bootstrap resamples of each repository's measured instances. Wall days
divide container-hours by the concurrent container count and never fall below the one-hour file timeout. Four parallel
containers matches the 8-core Apple M3 that ran the pilot.

| Scenario | Issues | Patches | Container-hours (95%) | Single-average formula | Wall days at 4, 32, 128 |
|---|---|---|---|---|---|
| Relabel the current corpus | 371 | 877 | 2,070 (1,600 to 2,670) | 3,330 | 21.6, 2.7, 0.7 |
| Riley's minimum at 63 features | 500 | 8,605 | 13,330 (10,050 to 16,910) | 32,700 | 139, 17.4, 4.3 |
| 1,000 positives at 7.8% | 500 | 12,805 | 19,280 (14,440 to 24,600) | 48,660 | 201, 25.1, 6.3 |

The patch counts scale the current corpus's repository mix, so SymPy stays at 15% of patches while accounting for about
85% of container-hours in the largest scenario. By contrast, the single-average formula (patches times the mean
per-patch cost including gold) charges gold again for every patch and lands at roughly 2.5 times the per-issue
projection at scale.

## Assumptions

Because the SymPy estimate comes from the pilot's draw of 9 instances, the SymPy mean accounts for most of the
interval's width, and adding agents with longer or shorter SymPy runs shifts the total accordingly. Flaky reruns are
priced as executed in the pilot (20 per side on each differing test). The projection prices compute rather than cloud
spend, and since a single 4-container workstation needs four and a half to seven months for the scaled scenarios, the
farm requires a cluster running 32 containers or more.
