"""Case 04: pre-period RFM segments and randomized holdout, margin ITT."""
import numpy as np
from .common import directory, write_csv, write_json, independent_ci, bars

def segment(recency, frequency):
    if recency < 0 or frequency < 0:
        raise ValueError('Pre-period RFM values must be nonnegative')
    if recency > 90:
        return 'dormant'
    if recency <= 30 and frequency >= 5:
        return 'loyal'
    return 'casual'

def randomized_assignment(segments, seed=64):
    rng = np.random.default_rng(seed)
    segments = np.asarray(segments)
    treatment = np.zeros(len(segments), dtype=int)
    for label in sorted(set(segments)):
        indices = np.flatnonzero(segments == label)
        selected = rng.permutation(indices)[:len(indices)//2]
        treatment[selected] = 1
    return treatment

def incremental_metrics(rows):
    seen = set()
    by_segment = {}
    for r in rows:
        if r['user_id'] in seen:
            raise ValueError('Duplicate randomized user')
        seen.add(r['user_id'])
        if r['treated'] not in [0, 1] or r['purchased'] not in [0, 1]:
            raise ValueError('Binary treatment/purchase flags required')
        if min(r[k] for k in ['gross_gmv', 'discount', 'variable_cost', 'contact_cost']) < 0:
            raise ValueError('Nonnegative financial inputs required')
        if not r['purchased'] and any(r[k] for k in ['gross_gmv', 'discount', 'variable_cost']):
            raise ValueError('A nonbuyer cannot have order-level costs or GMV')
        if r['discount'] > r['gross_gmv']:
            raise ValueError('Discount cannot exceed GMV')
        if r['segment'] != segment(r['recency_days'], r['frequency_365d']):
            raise ValueError('Segment inconsistent with pre-period RFM')
        by_segment.setdefault(r['segment'], []).append(r)
    result = []
    for label, group in sorted(by_segment.items()):
        treated = [r for r in group if r['treated']]
        control = [r for r in group if not r['treated']]
        if min(len(treated), len(control)) < 2:
            raise ValueError('Both holdout arms need at least two users')
        def contribution(r):
            # GMV before discount; product margin includes cost of goods sold.
            return .35*r['gross_gmv'] - r['discount'] - r['variable_cost'] - r['contact_cost']
        def mean(rs, key): return np.mean([r[key] for r in rs])
        margin_t = [contribution(r) for r in treated]
        margin_c = [contribution(r) for r in control]
        lift = float(np.mean(margin_t)-np.mean(margin_c))
        ci = independent_ci(margin_t, margin_c)
        result.append({'segment': label, 'assigned_treatment': len(treated), 'assigned_control': len(control),
            'buyers_treatment': sum(r['purchased'] for r in treated),
            'buyers_control': sum(r['purchased'] for r in control),
            'incremental_gross_gmv_per_assigned_user': float(mean(treated, 'gross_gmv')-mean(control, 'gross_gmv')),
            'incremental_margin_per_assigned_user': lift,
            'margin_ci_low_unadjusted': ci[0], 'margin_ci_high_unadjusted': ci[1],
            'incremental_margin_for_actual_treatment_arm': lift * len(treated),
            'next_step': 'validate in independent confirmatory holdout; no automatic rollout'})
    return result

def generate(n=2400, seed=65):
    rng = np.random.default_rng(seed)
    labels = np.repeat(['dormant', 'loyal', 'casual'], n//3)
    treatment = randomized_assignment(labels)
    rows = []
    for i, label in enumerate(labels):
        r = {'dormant': int(rng.integers(91, 250)), 'loyal': int(rng.integers(1, 31)),
             'casual': int(rng.integers(31, 91))}[label]
        f = int(rng.integers(5, 16)) if label == 'loyal' else int(rng.integers(1, 5))
        base_p = {'dormant': .12, 'loyal': .60, 'casual': .28}[label]
        effect_p = {'dormant': .17, 'loyal': .005, 'casual': .035}[label]
        buy = int(rng.random() < base_p + effect_p*treatment[i])
        gmv = float(round(rng.lognormal(np.log(180), .35), 2)) if buy else 0.0
        discount = min(18.0, gmv) if buy and treatment[i] else 0.0
        rows.append({'user_id': f'P{i:05}', 'recency_days': r, 'frequency_365d': f,
                     'monetary_365d': round(float(f*rng.uniform(140, 230)), 2),
                     'segment': segment(r, f), 'treated': int(treatment[i]), 'purchased': buy,
                     'gross_gmv': gmv, 'discount': discount, 'variable_cost': 6.0*buy,
                     'contact_cost': .25*int(treatment[i])})
    return rows

def run():
    out = directory('04_rfm_promo')
    rows = generate()
    result = incremental_metrics(rows)
    write_csv(out / 'synthetic_randomized_users.csv', rows)
    write_csv(out / 'segment_itt.csv', result)
    write_json(out / 'metrics.json', {'data_type': 'synthetic', 'seed_outcomes': 65,
        'seed_randomization': 64, 'followup': 'one complete fixed campaign window for every assigned user',
        'margin_contract': '35% of gross GMV minus discount, per-order variable cost and per-assigned-user contact cost',
        'uncertainty': 'Bootstrap independent users within each arm; segment intervals are exploratory and not multiplicity-adjusted',
        'segments': result})
    bars(out / 'incremental_margin.svg', 'Promotion: margin ITT, not GMV or buyer-only lift',
         [r['segment'] for r in result], [r['incremental_margin_per_assigned_user'] for r in result], ' RUB/user')
    (out / 'REPORT.md').write_text(
        '# Synthetic randomized promo holdout\n\n'
        '| Pre-period segment | Treatment / control | Incremental gross GMV/user | Incremental margin/user | Exploratory 95% margin interval |\n'
        '|---|---|---:|---:|---|\n' + '\n'.join(
            f"| {r['segment']} | {r['assigned_treatment']} / {r['assigned_control']} | {r['incremental_gross_gmv_per_assigned_user']:.2f} | {r['incremental_margin_per_assigned_user']:.2f} | [{r['margin_ci_low_unadjusted']:.2f}, {r['margin_ci_high_unadjusted']:.2f}] |"
            for r in result) + '\n\n'
        'All assigned users stay in denominators, including nonbuyers. Segments are fixed before treatment. '
        'Do not optimize on GMV alone: discounts can cannibalize purchases that would have happened anyway. '
        'Intervals are exploratory, unadjusted for three segment comparisons; use a prespecified '
        'confirmatory experiment before budget reallocation. This estimates segment-level ITT, '
        'not individual uplift/CATE. No interference, missing tracking, refunds or incomplete follow-up '
        'are simulated; real measurement must handle those issues. The demo does not reproduce or '
        'verify the author-reported +12% gross margin outcome for the internship case.\n')
    return result

if __name__ == '__main__':
    run()
