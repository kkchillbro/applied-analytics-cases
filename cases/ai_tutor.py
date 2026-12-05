"""Case 01: pre-treatment propensity matching + two-period DiD demo.

This teaches diagnostics, not identification from confidential Launch-box data.
Matching estimates the effect for matched treated users only.
"""
import numpy as np
from .common import directory, write_csv, write_json, percentile_ci, bars

def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -35, 35)))

def fit_propensity(x, treatment):
    x = np.asarray(x, dtype=float)
    treatment = np.asarray(treatment, dtype=float)
    if x.ndim != 2 or len(x) != len(treatment) or not np.isfinite(x).all():
        raise ValueError('Invalid pre-treatment covariates')
    if set(treatment) != {0, 1}:
        raise ValueError('Both treatment arms required')
    scale = x.std(axis=0)
    scale[scale == 0] = 1
    design = np.column_stack([np.ones(len(x)), (x - x.mean(axis=0)) / scale])
    beta = np.zeros(design.shape[1])
    for _ in range(2500):
        ridge = .001 * beta
        ridge[0] = 0
        grad = design.T @ (sigmoid(design @ beta) - treatment) / len(x) + ridge
        beta -= .15 * grad
        if np.max(np.abs(grad)) < 1e-8:
            break
    return np.clip(sigmoid(design @ beta), 1e-8, 1 - 1e-8)

def match_pairs(propensity, treatment, caliper):
    """Deterministic greedy 1:1 logit matching without replacement.

    Restrict both groups to empirical common support. Ties use row index.
    A greedy ordering may change the estimand; unmatched treated are reported.
    """
    p = np.asarray(propensity, dtype=float)
    t = np.asarray(treatment, dtype=int)
    if len(p) != len(t) or not np.isfinite(p).all() or np.any((p <= 0) | (p >= 1)):
        raise ValueError('Propensities must be finite and strictly inside (0, 1)')
    if set(t) != {0, 1} or caliper < 0:
        raise ValueError('Both arms and nonnegative caliper required')
    lower = max(p[t == 0].min(), p[t == 1].min())
    upper = min(p[t == 0].max(), p[t == 1].max())
    support = (p >= lower) & (p <= upper)
    logit = np.log(p / (1 - p))
    available = set(np.flatnonzero((t == 0) & support).tolist())
    pairs = []
    for i in sorted(np.flatnonzero((t == 1) & support), key=lambda k: (-logit[k], k)):
        if not available:
            break
        j = min(available, key=lambda k: (abs(logit[k] - logit[i]), k))
        if abs(logit[i] - logit[j]) <= caliper:
            pairs.append((int(i), int(j)))
            available.remove(j)
    return pairs, support

def did(y_before, y_after, pairs):
    if not pairs:
        raise ValueError('No matched pairs')
    before, after = np.asarray(y_before), np.asarray(y_after)
    delta = after - before
    return np.array([delta[i] - delta[j] for i, j in pairs])

def smd(a, b, denominator):
    if denominator == 0:
        return 0.0 if np.mean(a) == np.mean(b) else None
    return float((np.mean(a) - np.mean(b)) / denominator)

def generate(n=1800, seed=72):
    rng = np.random.default_rng(seed)
    ability = rng.normal(size=n)
    activity = .4 * ability + rng.normal(size=n)
    paid = rng.binomial(1, .4, n)
    x = np.column_stack([ability, activity, paid])
    t = rng.binomial(1, sigmoid(-.3 + .8 * ability + .7 * activity + .25 * paid))
    baseline = 50 + 8 * ability + 3 * activity
    trend = 1 + .25 * activity
    pre_1 = baseline + rng.normal(0, 2, n)
    pre_2 = baseline + trend + rng.normal(0, 2, n)
    post = baseline + 2 * trend + 3 * t + rng.normal(0, 2, n)
    return x, t, pre_1, pre_2, post

def run():
    out = directory('01_ai_tutor')
    x, t, pre_1, pre_2, post = generate()
    p = fit_propensity(x, t)
    caliper = .2 * np.std(np.log(p / (1 - p)))
    pairs, support = match_pairs(p, t, caliper)
    i, j = np.array(pairs).T
    estimates = did(pre_2, post, pairs)
    balance = []
    for k, name in enumerate(['baseline_test_standardized', 'past_activity_standardized', 'paid_plan_before']):
        denominator = np.sqrt((np.var(x[t == 1, k], ddof=1) + np.var(x[t == 0, k], ddof=1)) / 2)
        balance.append({'covariate': name,
                        'smd_before': smd(x[t == 1, k], x[t == 0, k], denominator),
                        'smd_after': smd(x[i, k], x[j, k], denominator)})
    result = {'data_type': 'synthetic', 'seed': 72, 'n': len(t),
              'treated': int(t.sum()), 'matched_pairs': len(pairs),
              'unmatched_treated': int(t.sum()) - len(pairs),
              'outside_common_support': int((~support).sum()),
              'caliper_logit': float(caliper), 'known_simulated_effect_score_points': 3.0,
              'naive_post_difference': float(post[t == 1].mean() - post[t == 0].mean()),
              'unmatched_did': float((post - pre_2)[t == 1].mean() - (post - pre_2)[t == 0].mean()),
              'matched_did': float(estimates.mean()),
              'placebo_pretrend_difference': float(did(pre_1, pre_2, pairs).mean()),
              'fixed_matched_pair_bootstrap_ci': percentile_ci(estimates),
              'ci_limit': 'Conditional on fitted scores and fixed matches; not a full-pipeline matching CI. No claim of valid real-world ATT inference.'}
    write_csv(out / 'synthetic_students.csv', ({'user_id': f'S{k:05}', 'baseline_test': x[k, 0],
        'past_activity': x[k, 1], 'paid_plan_before': int(x[k, 2]), 'treated': int(t[k]),
        'pre_1_score': pre_1[k], 'pre_2_score': pre_2[k], 'post_score': post[k], 'estimated_propensity': p[k]}
        for k in range(len(t))))
    write_csv(out / 'matched_pairs.csv', ({'treated_user': f'S{a:05}', 'control_user': f'S{b:05}',
        'did_score_difference': float(v)} for (a, b), v in zip(pairs, estimates)))
    write_csv(out / 'balance.csv', balance)
    write_json(out / 'metrics.json', result)
    bars(out / 'effects.svg', 'AI tutor: selection bias and matched change',
         ['Naive post difference', 'Unmatched DiD', 'Matched DiD', 'Known synthetic effect'],
         [result['naive_post_difference'], result['unmatched_did'], result['matched_did'], 3], ' points')
    (out / 'REPORT.md').write_text(
        '# Synthetic AI tutor analysis\n\n'
        f"Matched {len(pairs)} treated/control pairs. Matched DiD: {result['matched_did']:.3f} learning-score points; "
        'the generator injects 3 score points. This is not a percentage uplift in renewal.\n\n'
        f"Naive post difference: {result['naive_post_difference']:.3f}. "
        f"Pre-period placebo difference: {result['placebo_pretrend_difference']:.3f}.\n\n"
        'Inspect balance.csv, discarded users and overlap before discussing effects. '
        'Good observed balance cannot exclude hidden confounding or establish parallel trends. '
        'The interval conditions on the selected pairs and estimated model. Real class/cohort dependence '
        'needs an appropriate clustered design. No commercial results are reproduced here.\n')
    return result

if __name__ == '__main__':
    run()
