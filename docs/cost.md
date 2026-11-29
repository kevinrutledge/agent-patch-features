# Label farm cost

The projection charges gold once per issue and a candidate run per patch, priced per repository from the 55 instances
the pilot measured. A larger corpus on SWE-bench Verified adds patches from more agents on the same 500 issues, so gold
stops growing at 500 issues while candidate time grows with every patch. `src/cost.py` writes the numbers to
`data/derived/cost.json` from the run records under `data/runs`, which are gitignored, so the projection reproduces on
the machine that ran the pilot.

## Cost per repository

SymPy sets the total. A SymPy issue averaged 13.1 container-hours of gold and 8.1 hours per patch over its 9 measured
instances, because files the one-hour timeout killed spent most of that time, while a Django issue averaged 0.27 hours
of gold and 0.27 per patch over 27. pylint's one measured instance spent 5.3 hours on gold and 0.3 on its patch, since
the candidate side skips the lint inputs that timed out under gold. Seven repositories have two or fewer measured
instances (astropy, pydata, pytest, psf, and pylint) or none (seaborn and flask), and an unmeasured repository draws
from every measured instance, which prices its few patches near the pooled mean.

## Projection

Container-hours carry a 95% interval from 2,000 resamples of each repository's measured instances. Wall days divide
container-hours by the containers running at once and never fall below the one-hour file timeout. Four containers is
the M3 the pilot ran on.

| Scenario | Issues | Patches | Container-hours (95%) | Single-average formula | Wall days at 4, 32, 128 |
|---|---|---|---|---|---|
| Relabel the current corpus | 371 | 877 | 2,070 (1,600 to 2,670) | 3,330 | 21.6, 2.7, 0.7 |
| Riley's minimum at 63 features | 500 | 8,605 | 13,330 (10,050 to 16,910) | 32,700 | 139, 17.4, 4.3 |
| 1,000 positives at 7.8% | 500 | 12,805 | 19,280 (14,440 to 24,600) | 48,660 | 201, 25.1, 6.3 |

The patch counts scale the current corpus's repository mix, so SymPy keeps 15% of the patches and accounts for about
85% of the hours in the largest scenario. The single-average formula, patches times the mean per-patch cost with its own
gold, charges gold again for every patch and lands at about 2.5 times the per-issue projection at scale.

## What it rests on

The SymPy instances are the pilot's own draw of 9, so the SymPy mean carries most of the interval, and a corpus that
adds agents with longer or shorter SymPy runs moves the total with it. Reruns are counted as the pilot ran them, 20 a
side on each differing test. The projection prices compute, not money, and the laptop alone needs four and a half to
seven months for the scaled scenarios, so the farm needs a cluster at 32 containers or more.
