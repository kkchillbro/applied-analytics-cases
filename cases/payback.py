"""Case 02: observed cohort contribution and CAC payback, not lifetime LTV."""
from datetime import date
import numpy as np
from .common import directory, write_csv, write_json, bars

def observed_months(cohort, snapshot, horizon=6):
    c, s = date.fromisoformat(cohort), date.fromisoformat(snapshot)
    if c.day != 1 or s.day != 1 or horizon < 1:
        raise ValueError('Use month-start dates and a positive horizon')
    return max(0, min(horizon, 12 * (s.year - c.year) + s.month - c.month))

def analyze(cohorts, months, snapshot='2026-12-01', horizon=6):
    seen = set()
    by_cohort = {}
    for r in months:
        key = (r['cohort'], int(r['age_month']))
        if key in seen:
            raise ValueError('Duplicate cohort-month')
        seen.add(key)
        if key[1] < 0:
            raise ValueError('Negative cohort age')
        if min(r[k] for k in ['gross_revenue', 'refunds', 'variable_cost']) < 0:
            raise ValueError('Money inputs must be nonnegative')
        by_cohort.setdefault(r['cohort'], {})[key[1]] = r
    result, timeline = [], []
    known = set()
    for c in cohorts:
        key = c['cohort']
        if key in known:
            raise ValueError('Duplicate acquisition cohort')
        known.add(key)
        n, spend = c['acquired_customers'], c['acquisition_spend']
        if n <= 0 or int(n) != n or spend < 0:
            raise ValueError('Positive integer customer count and nonnegative spend required')
        observed = observed_months(key, snapshot, horizon)
        rows = by_cohort.get(key, {})
        if set(rows) != set(range(observed)):
            raise ValueError('Missing or unobservable cohort-month; never treat it as zero')
        cac, cum, first_cross, final_value = spend / n, 0.0, None, None
        for age in range(observed):
            r = rows[age]
            contribution = (r['gross_revenue'] - r['refunds'] - r['variable_cost']) / n
            cum += contribution
            if first_cross is None and cum >= cac:
                first_cross = age + 1
            final_value = cum
            timeline.append({'cohort': key, 'month_number': age + 1,
                'contribution_per_acquired_customer': round(contribution, 4),
                'cumulative_contribution_per_customer': round(cum, 4),
                'cac': round(cac, 4), 'net_after_acquisition_per_customer': round(cum - cac, 4)})
        result.append({'cohort': key, 'acquired_customers': n, 'cac': round(cac, 4),
            'observed_months': observed, 'target_horizon_months': horizon,
            'horizon_complete': observed == horizon, 'first_payback_month': first_cross,
            'payback_status': 'observed' if first_cross is not None else 'not_observed_within_available_window',
            'cumulative_contribution_per_customer': round(final_value, 4) if final_value is not None else None,
            'net_after_acquisition_per_customer': round(final_value - cac, 4) if final_value is not None else None,
            'still_above_cac_at_last_observation': final_value >= cac if final_value is not None else None})
    if set(by_cohort) - known:
        raise ValueError('Unknown cohort in monthly finance data')
    return result, timeline

def generate():
    rng = np.random.default_rng(39)
    cohorts = [{'cohort': d, 'acquired_customers': n, 'acquisition_spend': spend}
               for d, n, spend in [('2026-03-01', 180, 108000),
                                   ('2026-07-01', 160, 128000),
                                   ('2026-11-01', 150, 150000)]]
    months = []
    for c in cohorts:
        for age in range(observed_months(c['cohort'], '2026-12-01')):
            gross = c['acquired_customers'] * 620 * .80 ** age * rng.uniform(.96, 1.04)
            months.append({'cohort': c['cohort'], 'age_month': age,
                           'gross_revenue': round(gross, 2), 'refunds': round(gross * .06, 2),
                           'variable_cost': round(gross * .47, 2)})
    return cohorts, months

def run():
    out = directory('02_cohort_payback')
    cohorts, months = generate()
    result, timeline = analyze(cohorts, months)
    write_csv(out / 'synthetic_acquisition_cohorts.csv', cohorts)
    write_csv(out / 'synthetic_monthly_finance.csv', months)
    write_csv(out / 'cohort_summary.csv', result)
    write_csv(out / 'contribution_timeline.csv', timeline)
    write_json(out / 'metrics.json', {'data_type': 'synthetic', 'seed': 39, 'snapshot': '2026-12-01', 'cohorts': result})
    bars(out / 'net_contribution.svg', 'Observed contribution after acquisition costs',
         [r['cohort'] + f" ({r['observed_months']} months)" for r in result],
         [r['net_after_acquisition_per_customer'] for r in result], ' RUB')
    (out / 'REPORT.md').write_text(
        '# Synthetic cohort payback\n\n'
        '| Cohort | Observed months | CAC | First payback month | Net contribution/customer |\n'
        '|---|---:|---:|---|---:|\n' + '\n'.join(
            f"| {r['cohort']} | {r['observed_months']} | {r['cac']:.2f} | {r['first_payback_month'] or 'not observed'} | {r['net_after_acquisition_per_customer']:.2f} |"
            for r in result) + '\n\n'
        'Each denominator is the original acquired paying-customer cohort, not retained users. '
        'Younger cohorts have incomplete horizons: raw totals are not a fair cohort comparison. '
        'No extrapolation, lifetime LTV, VAT, fixed overhead or net-profit calculation. '
        'First payback is an observed first crossing, not a guarantee of sustainable payback: '
        'later refund/support costs may reverse it. These simulated numbers do not validate the reported +14% project outcome.\n')
    return result

if __name__ == '__main__':
    run()
