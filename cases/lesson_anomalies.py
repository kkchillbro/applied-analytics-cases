"""Case 03: coverage-aware lesson monitoring and one final BH-adjusted screen."""
import math
import numpy as np
from .common import directory, write_csv, write_json, bars

def bh_adjust(pvalues):
    p = np.asarray(pvalues, dtype=float)
    if not len(p) or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError('Finite p-values in [0,1] required')
    order = np.argsort(p, kind='stable')
    scaled = p[order] * len(p) / np.arange(1, len(p) + 1)
    adjusted = np.minimum.accumulate(scaled[::-1])[::-1]
    result = np.empty(len(p))
    result[order] = np.minimum(1, adjusted)
    return result

def rate_test(base_success, base_n, current_success, current_n):
    """One-sided pooled two-proportion normal approximation (drop only)."""
    if min(base_n, current_n) <= 0:
        raise ValueError('Positive exposure required')
    if not (0 <= base_success <= base_n and 0 <= current_success <= current_n):
        raise ValueError('Invalid completion counts')
    pooled = (base_success + current_success) / (base_n + current_n)
    if min(base_n * pooled, base_n * (1-pooled), current_n * pooled, current_n * (1-pooled)) < 5:
        return None
    se = math.sqrt(pooled * (1-pooled) * (1/base_n + 1/current_n))
    z = (base_success/base_n - current_success/current_n) / se
    return float(z), .5 * math.erfc(z / math.sqrt(2))

def screen(rows, baseline_days=21, current_days=range(28, 35)):
    by_lesson = {}
    keys = set()
    for r in rows:
        key = (r['lesson'], r['day'])
        if key in keys:
            raise ValueError('Duplicate lesson-day')
        keys.add(key)
        if not (0 <= r['completed'] <= r['attempts']):
            raise ValueError('Invalid completions')
        by_lesson.setdefault(r['lesson'], {})[r['day']] = r
    result, eligible = [], []
    for lesson, days in sorted(by_lesson.items()):
        required = set(range(baseline_days)) | set(current_days)
        missing = sorted(required - set(days))
        r = {'lesson': lesson, 'missing_days': ','.join(map(str, missing)), 'status': 'missing_telemetry' if missing else 'eligible',
             'baseline_rate': None, 'current_rate': None, 'estimated_missing_completions': None, 'p': None, 'q': None}
        if not missing:
            b = [days[d] for d in range(baseline_days)]
            c = [days[d] for d in current_days]
            bn, bs = sum(a['attempts'] for a in b), sum(a['completed'] for a in b)
            cn, cs = sum(a['attempts'] for a in c), sum(a['completed'] for a in c)
            test = rate_test(bs, bn, cs, cn) if min(bn, cn) else None
            r.update({'baseline_rate': bs / bn if bn else None, 'current_rate': cs / cn if cn else None})
            if bn < 200 or cn < 30 or test is None:
                r['status'] = 'insufficient_exposure'
            else:
                r.update({'estimated_missing_completions': max(0.0, cn * (bs/bn - cs/cn)), 'p': test[1]})
                eligible.append(len(result))
        result.append(r)
    if eligible:
        for index, q in zip(eligible, bh_adjust([result[i]['p'] for i in eligible])):
            result[index]['q'] = float(q)
            result[index]['status'] = 'investigate' if q <= .05 else 'no_flag'
    return sorted(result, key=lambda r: (r['status'] != 'investigate', -(r['estimated_missing_completions'] or 0), r['lesson']))

def generate():
    rng = np.random.default_rng(81)
    rows = []
    for lesson in range(1, 31):
        base = rng.uniform(.70, .88)
        for day in range(35):
            if lesson == 30 and day == 34:
                continue  # missing instrumentation is not zero completion
            n = int(rng.integers(65, 150)) if lesson != 29 else 2
            p = base - (.24 if lesson in [3, 8, 17] and day >= 28 else 0)
            rows.append({'lesson': f'L{lesson:02}', 'day': day, 'attempts': n,
                         'completed': int(rng.binomial(n, p))})
    return rows

def run():
    out = directory('03_lesson_anomalies')
    rows = generate()
    result = screen(rows)
    daily = []
    for day in range(21, 35):
        # Fixed pre-period baseline, no contaminated post-incident updates.
        for r in screen(rows, current_days=[day]):
            if r['p'] is not None:
                # Operational heuristic only: no repeated-look error guarantee.
                daily.append({'day': day, 'lesson': r['lesson'],
                              'heuristic_alert': r['p'] < .000032,
                              'estimated_missing_completions': r['estimated_missing_completions']})
    flagged = [r for r in result if r['status'] == 'investigate']
    write_csv(out / 'synthetic_lesson_days.csv', rows)
    write_csv(out / 'lesson_priorities.csv', result)
    write_csv(out / 'daily_monitor.csv', daily)
    write_json(out / 'metrics.json', {'data_type': 'synthetic', 'seed': 81, 'lessons': len(result),
        'final_bh_flags': len(flagged), 'injected_incidents': ['L03', 'L08', 'L17'],
        'missing_telemetry': [r['lesson'] for r in result if r['status'] == 'missing_telemetry'],
        'test_family': 'One-sided final seven-day screen; all eligible lessons',
        'daily_alerts': 'Operational heuristics; repeated-look false-positive control is not claimed'})
    top = [r for r in result if r['estimated_missing_completions'] is not None][:15]
    bars(out / 'priorities.svg', 'Lessons: estimated missed completions, final 7 days',
         [r['lesson'] + (' *' if r['status'] == 'investigate' else '') for r in top],
         [r['estimated_missing_completions'] for r in top])
    (out / 'REPORT.md').write_text(
        '# Synthetic lesson triage\n\n'
        f"Final screen: {len(flagged)} lessons flagged after BH adjustment across eligible lessons. "
        'A missing day is a telemetry incident; small denominators are suppressed.\n\n'
        '| Priority | Lesson | Baseline | Current | Estimated missed completions | Status |\n'
        '|---:|---|---:|---:|---:|---|\n' + '\n'.join(
            f"| {i+1} | {r['lesson']} | {r['baseline_rate']:.3f} | {r['current_rate']:.3f} | {r['estimated_missing_completions']:.1f} | {r['status']} |"
            for i, r in enumerate(top)) + '\n\n'
        'The chart is a triage ranking, not proof of a defective lesson or estimated causal recovery. '
        'Check logging, release dates, device/channel mix, repeat learners, lesson prerequisites and content '
        'before editing lessons. The demo assumes independent attempts; real repeated learners require '
        'learner-level aggregation or clustered uncertainty. Daily monitoring has repeated looks; '
        'its heuristics do not inherit the final screen BH guarantee. No +9% commercial effect is estimated.\n')
    return result

if __name__ == '__main__':
    run()
