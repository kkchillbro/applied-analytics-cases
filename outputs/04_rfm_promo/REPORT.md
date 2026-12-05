# Synthetic randomized promo holdout

| Pre-period segment | Treatment / control | Incremental gross GMV/user | Incremental margin/user | Exploratory 95% margin interval |
|---|---|---:|---:|---|
| casual | 400 / 400 | 10.81 | -3.10 | [-6.86, 0.97] |
| dormant | 400 / 400 | 30.06 | 4.33 | [1.41, 7.21] |
| loyal | 400 / 400 | -13.05 | -15.05 | [-19.44, -11.01] |

All assigned users stay in denominators, including nonbuyers. Segments are fixed before treatment. Do not optimize on GMV alone: discounts can cannibalize purchases that would have happened anyway. Intervals are exploratory, unadjusted for three segment comparisons; use a prespecified confirmatory experiment before budget reallocation. This estimates segment-level ITT, not individual uplift/CATE. No interference, missing tracking, refunds or incomplete follow-up are simulated; real measurement must handle those issues. The demo does not reproduce or verify the author-reported +12% gross margin outcome for the internship case.
