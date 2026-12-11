"""Reproducible local entry; participant outputs stay in ignored data/."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from build_task import CONFIG, FEATURES, PROJECT, build_task, sha

PRIVATE = PROJECT / 'data/derived'
PUBLIC = PROJECT / 'outputs'


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def count(n):
    if 0 < n < CONFIG['minimum_report_cell']:
        return '<10'
    return int(10 * np.floor(n / 10 + .5)) if n else 0


def public_counts(obj):
    if isinstance(obj, dict):
        return {k: public_counts(v) for k, v in obj.items()}
    if isinstance(obj, (int, np.integer)):
        return count(int(obj))
    return obj


def prepare():
    df, summary = build_task()
    PRIVATE.mkdir(parents=True, exist_ok=True)
    df.to_csv(PRIVATE / 'analysis_restricted.csv', index=False)
    save_json(PRIVATE / 'preparation_restricted.json', summary)
    safe = {k: v for k, v in summary.items() if k not in {'input_hashes'}}
    safe['features'] = list(FEATURES)
    safe = public_counts(safe)
    safe['count_policy'] = 'Nonzero <10 suppressed; all other counts rounded to nearest 10.'
    safe['missing_percent'] = {f: round(100 * df[f].isna().mean(), 1) for f in FEATURES}
    save_json(PUBLIC / 'preparation_summary.json', safe)
    print('PPMI_PREPARED', json.dumps({k: safe[k] for k in ('candidate_pd', 'eligible', 'events', 'nonevents', 'missing_percent')}, ensure_ascii=False), flush=True)


def analyse():
    from evaluate import evaluate_predictions, metrics, brier_difference
    from fit_comparisons import cross_validate, model, STRATEGIES
    from sensitivity import run_sensitivities
    df = pd.read_csv(PRIVATE / 'analysis_restricted.csv', dtype={'pid': str})
    available = df[df.y.notna()].reset_index(drop=True)
    with threadpool_limits(limits=1):
        predictions, masked, folds = cross_validate(available)
        print('PPMI_OOF_COMPLETE', flush=True)
        y = available.y.to_numpy(int)
        performance, differences = evaluate_predictions(y, predictions)
        sensitivity = run_sensitivities(df, available, predictions, masked)
        models = {s: model(s).fit(available[list(FEATURES)].to_numpy(float), y) for s in STRATEGIES}
    private_pred = available[['pid', 'fold', 'y']].copy()
    for s, p in predictions.items():
        private_pred[s] = p
    private_pred.to_csv(PRIVATE / 'oof_predictions_restricted.csv', index=False)
    pd.DataFrame(masked).to_csv(PRIVATE / 'masked_predictions_restricted.csv', index=False)
    joblib.dump(models, PRIVATE / 'final_models_restricted.joblib')
    complete = available[list(FEATURES)].notna().all(axis=1).to_numpy()
    e = predictions['E_complete']
    valid_e = np.isfinite(e)
    cc = {'complete_outcome_count': count(int(complete.sum())),
          'coverage_percent': round(100 * complete.mean(), 1),
          'evaluated_count': count(int(valid_e.sum())), 'performance': {}, 'differences': {}}
    if valid_e.sum() >= 10 and all(np.sum(y[valid_e] == k) >= 10 for k in (0, 1)):
        cc['performance'] = {s: metrics(y[valid_e], p[valid_e]) for s, p in predictions.items()}
        cc['differences']['E_minus_B'] = brier_difference(y[valid_e], e[valid_e], predictions['B_imputed'][valid_e])
    summary = {'performance': performance, 'differences': differences, 'complete_case': cc,
               'sensitivity': sensitivity,
               'coverage_percent': {s: 100.0 for s in STRATEGIES},
               'fold_support': [{k: (v if k == 'fold' else count(v)) for k, v in row.items()} for row in folds],
               'uncertainty': '1000 paired participant bootstrap samples conditional on fixed OOF predictions; no refitting.',
               'config': CONFIG,
               'code_hashes': {p.name: sha(p) for p in PROJECT.glob('*.py')},
               'config_sha256': sha(PROJECT / 'config.json'),
               'preparation_sha256': sha(PUBLIC / 'preparation_summary.json')}
    # NaN calibration values are unavailable diagnostics, never a numeric claim.
    def clean(v):
        if isinstance(v, dict): return {k: clean(x) for k, x in v.items()}
        if isinstance(v, list): return [clean(x) for x in v]
        if isinstance(v, (float, np.floating)): return round(float(v), 6) if np.isfinite(v) else None
        return v
    summary = clean(summary)
    save_json(PUBLIC / 'analysis_summary.json', summary)
    print('PPMI_ANALYSIS_COMPLETE', json.dumps(summary['differences'], ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--analyse', action='store_true')
    parser.add_argument('--config', type=Path, default=PROJECT / 'config.json')
    args = parser.parse_args()
    if json.loads(args.config.read_text(encoding='utf-8')) != CONFIG:
        raise ValueError('Use the frozen project config; change rules explicitly before rebuilding')
    if args.prepare or not args.analyse:
        prepare()
    if args.analyse:
        analyse()


if __name__ == '__main__':
    main()
