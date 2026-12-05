# Applied Product Analytics: EdTech and E-commerce

**Four business cases, with separate experience summaries and executable synthetic demonstrations.**

By Konstantin Konuhov · SQL / Python / BI · Moscow · Data / Product Analyst Intern / Junior.

The experience summaries describe work reported by the author in Launch-box and a separate internship case for Ozon sellers. The code, CSVs, charts and numerical analysis in this repository are **new synthetic portfolio demonstrations, created with AI assistance in December 2026**. They contain no employer/customer records and do not reproduce or independently verify the reported business outcomes. The Ozon seller case is not employment at Ozon.

## Review in two minutes

| Business question | Experience summary (Russian) | Runnable demonstration | Actual outputs |
|---|---|---|---|
| Does the AI tutor improve learning, rather than only task completion? | [01 · AI tutor](docs/01_ai_tutor.md) | [Pre-treatment propensity matching + DiD](cases/ai_tutor.py) | [Report](outputs/01_ai_tutor/REPORT.md), [balance](outputs/01_ai_tutor/balance.csv), [matched pairs](outputs/01_ai_tutor/matched_pairs.csv) |
| When does an acquisition cohort cover its costs? | [02 · Cohort payback](docs/02_cohort_payback.md) | [Cohort contribution and observed payback](cases/payback.py) | [Report](outputs/02_cohort_payback/REPORT.md), [cohort export](outputs/02_cohort_payback/cohort_summary.csv) |
| Which lessons should the team investigate first? | [03 · Lesson monitoring](docs/03_lesson_anomalies.md) | [Coverage checks, volume gates, BH-adjusted screen](cases/lesson_anomalies.py) | [Report](outputs/03_lesson_anomalies/REPORT.md), [triage queue](outputs/03_lesson_anomalies/lesson_priorities.csv) |
| Which customer segments generate incremental promo margin? | [04 · RFM and holdout](docs/04_rfm_promo.md) | [Pre-period RFM + randomized segment-level ITT](cases/promo_holdout.py) | [Report](outputs/04_rfm_promo/REPORT.md), [segment estimates](outputs/04_rfm_promo/segment_itt.csv) |

### Demonstration findings

These are **simulated results**, not commercial achievements:

- AI tutor: naive post-period difference is 12.43 score points; matched DiD is 3.15, against an injected 3-point effect. Observe selection bias and inspect overlap/balance rather than assuming matching proves causality.
- Cohorts: first payback is observed in month 3 and month 4 for two cohorts; the newest cohort has only one observed month. It is not labelled permanently unprofitable or compared on an equal six-month horizon.
- Lesson triage: the final screen flags the three injected incidents; one missing-telemetry lesson is separated from content anomalies. Daily alerts are operational heuristics, not sequentially valid tests.
- Promo: exploratory margin ITT is positive for dormant users and negative for loyal users. Segment results are exploratory; selecting a segment needs independent confirmation before rollout.

![Synthetic AI tutor estimates](outputs/01_ai_tutor/effects.svg)

## Reproduce

Tested locally with Python 3.13 and NumPy 2.5.5. The code targets Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run_all.py
```

Windows activation: `.venv\Scripts\activate`.

**17 local tests passed.** The pipeline runs offline after installing NumPy. Seeds and snapshot rules are fixed. Every output is regenerated in `outputs/`; source CSVs have `synthetic_` names. It is also possible to run one module, for example `python -m cases.ai_tutor`.

## What this demonstrates

- Pre-treatment feature selection, common support, deterministic no-replacement matching, balance diagnostics and a pre-period placebo comparison.
- Cohort maturity, denominator consistency, refund-adjusted contribution, acquisition cost and payback censoring.
- Missing-data safeguards, low-volume suppression, multiplicity-aware screening and impact-based investigation queues.
- Stratified randomization, intent-to-treat denominators, incremental GMV versus incremental margin and uncertainty.
- Small hand-checkable test fixtures, machine-readable exports and explicit decision limits.

## Important statistical boundaries

The PSM interval resamples **fixed matched pairs**: it does not refit the propensity model or account for matching uncertainty, unobserved confounding or cohort/class dependence. DiD still requires a credible parallel-trends argument. The promo module estimates **segment-level treatment effects**, not individual uplift/CATE. Segment intervals are not adjusted for multiple comparisons. The lesson model assumes independent attempts and uses one final prespecified screening window; repeated daily looks are not covered by that adjustment. Payback is based on observed contribution, not lifetime LTV or accounting net profit.

This repository is not a production pipeline or a published BI dashboard. It does not contain a PBIX file, confidential SQL, original company experiments or proofs of the experience-summary results.

## More portfolio work

- [Cookie Cats A/B analysis](https://github.com/kkchillbro/cookie-cats-ab-test) · public real-world dataset.
- [Retention drop investigation](https://github.com/kkchillbro/retention-drop-investigation) · synthetic root-cause analysis.
- [SQL product metrics](https://github.com/kkchillbro/sql-product-metrics) · PostgreSQL metric queries on synthetic data.
- [A/B testing toolkit](https://github.com/kkchillbro/ab-testing-toolkit) · statistical tools and simulations.
- [Ordered EdTech purchase funnel](https://github.com/kkchillbro/edtech-funnel-analysis) · synthetic events.
- [Marketing unit economics](https://github.com/kkchillbro/marketing-unit-economics) · synthetic acquisition economics.
- [Interview explanations (Russian)](docs/INTERVIEW_RU.md) · what to explain and what not to claim.
