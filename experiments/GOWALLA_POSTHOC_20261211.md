# Nearby candidates at matched training degree | Gowalla

This is an English rendering of the post hoc plan. Sections 1–5 were fixed on
2026-12-11 at 12:06, after the main results had been seen and before computing
the matched comparisons. Section 6 summarizes the later results. The complete
numeric tables are in `results/gowalla/posthoc/analysis/summary.md`.

| Original in Chinese | SHA-256 |
|---|---|
| Plan as sent for computation | `788749eb2d4503e32ef57219a271735e3ba2f689c076ab73c9b090a323292a4d` |
| Plan with results appended | `b5f202df734b7a8d1eb90f6dce417a195aa01621a07b0c2f75075072926dfb04` |

## 1. Question

In the prespecified S1 analysis, all three learned models reverse order against
popularity when nearby candidates are added. The test positives all come from
the release. Many excluded locations have only one or two visitors, which may
favor popularity. Do these three reversals persist among nearby candidates
matched on training degree?

## 2. Comparisons

Reuse the 16 E2 runs. S1 includes candidates in any one-degree cell containing
a training location of the user and excludes all of that user's recorded
locations. Degree counts distinct users who visited a location in E2 training.

* **E2_S1S2** applies the eight S2 bins within S1. Keep bins with both O and U
  candidates for that user. Restrict O to that support and reweight U so the
  two regions have the same distribution over bins. Retain the S1 mixture weight
  for each user.
* **E2_S1exact** uses the same procedure with separate classes for degrees
  1 through 99 and one class for 100 and above. Popularity scores by degree.
  The broad bins allow within-bin differences. The exact comparison makes the
  two popularity AUCs equal for every included user because no U degree exceeds 85.

Report users lost for lack of common support. Use Sections 4, 7 and 8 of the
main design for differences on O, U and the target, c, margins, categories
and uncertainty. Reuse the same 2,000 user resamples, repeat with home cells
as clusters, and report the five seeds separately and their mean. Intervals
are unadjusted for multiple comparisons.

## 3. Coverage measured before the matched scores

| Matching | Users kept out of 29,858 | Mean share of O kept | Median shared classes |
|---|---:|---:|---:|
| Eight bins | 29,858 | 86.3% | 4 |
| Exact | 29,857 | 70.3% | 18 |

## 4. Decision rule

Apply the S2 rule to the three seed-mean comparisons against popularity.
If none reverses under either match, report sensitivity to degree composition
and leave causation open. If all three reverse under both, report persistence.
Otherwise give separate counts for both matches. Report the other three pairs
in full, including K = 3 versus K = 2, outside this decision.

## 5. Reporting and checks fixed before computation

Report the applicable outcome in the S1 paragraph. Qualify the abstract,
introduction and discussion with the matched result in the first two cases.
In the mixed case, leave the details in Results and the appendix. Include
definitions, coverage and all six comparisons under both matches in the appendix,
explicitly labeled post hoc.

Check candidate totals against S1 and an independent count from the target.
The summed classes must reproduce the original counts exactly for popularity.
Count and report rare rounding differences for learned models between CPU
and GPU. Reconstruct S1 and require equal categories and differences within
one millionth. At exact degree, require equal O and U AUCs for popularity
for each included user.

## 6. Outcome recorded after computation

Neither match retains a reversal against popularity, for any of the five
seeds. The K = 3 versus K = 2 comparison reverses at exact degree in the
seed mean (+0.00039 on O, −0.00071 on the target) and in two of five seeds.
That observation lies outside the decision rule in Section 4.

Of about 199 billion learned-model comparisons, 6,979 differed across the
two scoring implementations. The reconstructed S1 analysis agreed in category
with the original and differed by at most about 1.1 × 10⁻⁷ over 424 records.
The user-level equality check for popularity passed. The original study also
checked candidate counts directly on 300 users and independently recomputed
differences from the counts. Those two historical checks are outside the replay.
