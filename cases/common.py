from pathlib import Path
import csv
import html
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

def directory(name):
    p = ROOT / 'outputs' / name
    p.mkdir(parents=True, exist_ok=True)
    return p

def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError('Refuse an empty export without a schema')
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n')

def percentile_ci(values, seed=190, reps=1500):
    """Mean of independent unit-level differences; fixed-unit bootstrap only."""
    values = np.asarray(values, dtype=float)
    if len(values) < 2 or not np.isfinite(values).all():
        raise ValueError('At least two finite observations required')
    rng = np.random.default_rng(seed)
    boot = np.empty(reps)
    for i in range(reps):
        boot[i] = rng.choice(values, len(values), replace=True).mean()
    return [float(x) for x in np.quantile(boot, [.025, .975])]

def independent_ci(treatment, control, seed=191, reps=1500):
    """Bootstrap independent users within each randomized arm."""
    treatment, control = np.asarray(treatment), np.asarray(control)
    if min(len(treatment), len(control)) < 2:
        raise ValueError('At least two observations in each arm required')
    rng = np.random.default_rng(seed)
    boot = np.empty(reps)
    for i in range(reps):
        boot[i] = (rng.choice(treatment, len(treatment), replace=True).mean()
                   - rng.choice(control, len(control), replace=True).mean())
    return [float(x) for x in np.quantile(boot, [.025, .975])]

def bars(path, title, labels, values, unit=''):
    """Exact SVG data chart; zero baseline supports negative effects."""
    width, height = 850, 130 + len(labels) * 55
    lo, hi = min(0, min(values)), max(0, max(values))
    if lo == hi:
        hi = lo + 1
    def sx(v): return 260 + (v - lo) / (hi - lo) * 475
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="#f7fafc"/>',
             f'<text x="24" y="34" font-family="Arial" font-size="20" fill="#18334a">{html.escape(title)}</text>',
             '<text x="24" y="59" font-family="Arial" font-size="12" fill="#586c7a">SYNTHETIC DEMONSTRATION - not commercial results</text>',
             f'<line x1="{sx(0)}" y1="80" x2="{sx(0)}" y2="{height-25}" stroke="#8495a0"/>']
    for i, (label, v) in enumerate(zip(labels, values)):
        y = 90 + i * 55
        a, b = sorted([sx(0), sx(v)])
        color = '#187f83' if v >= 0 else '#b75252'
        parts += [f'<text x="24" y="{y+22}" font-family="Arial" font-size="13">{html.escape(label)}</text>',
                  f'<rect x="{a:.2f}" y="{y}" width="{max(.5,b-a):.2f}" height="30" fill="{color}"/>',
                  f'<text x="745" y="{y+22}" font-family="Arial" font-size="12">{v:.2f}{html.escape(unit)}</text>']
    parts.append('</svg>')
    Path(path).write_text('\n'.join(parts))
