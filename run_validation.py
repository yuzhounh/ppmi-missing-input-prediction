"""Bounded v0.3 extension: refit the paired comparison and train-only calibration.

Resampled copies of a participant retain both hash folds. This bootstrap includes
model/imputation/calibrator refitting conditional on the frozen cohort and split;
it is not independent external validation or source-rule uncertainty.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from build_task import CONFIG, FEATURES, PROJECT, sha
from evaluate import metrics
from fit_comparisons import model
from run_all import save_json

SPEC_PATH = PROJECT / 'validation_config.json'
SPEC = json.loads(SPEC_PATH.read_text(encoding='utf-8'))
RAW = ('A_native', 'B_imputed')
KEYS = (*RAW, 'A_calibrated', 'B_calibrated', 'prevalence_reference')
CONTRASTS = {'raw_A_minus_B': ('A_native', 'B_imputed'),
             'calibrated_A_minus_B': ('A_calibrated', 'B_calibrated'),
             'A_calibration_change': ('A_calibrated', 'A_native'),
             'B_calibration_change': ('B_calibrated', 'B_imputed'),
             'raw_A_minus_reference': ('A_native', 'prevalence_reference'),
             'calibrated_A_minus_reference': ('A_calibrated', 'prevalence_reference'),
             'calibrated_B_minus_reference': ('B_calibrated', 'prevalence_reference')}


def inner_folds(pids):
    return np.array([int.from_bytes(hashlib.sha256(
        f"calibration:{SPEC['inner_seed']}:{pid}".encode()).digest()[:8], 'big')
        % SPEC['inner_folds'] for pid in pids])


def logits(p):
    return logit(np.clip(p, 1e-6, 1 - 1e-6)).reshape(-1, 1)


def fit_with_calibrator(X, y, groups, strategy):
    """Receives outer training data only; no outer-test labels are available."""
    scores = np.full(len(y), np.nan)
    for f in range(SPEC['inner_folds']):
        tr, te = groups != f, groups == f
        if not te.any() or len(np.unique(y[tr])) != 2:
            raise ValueError('Inner training/test support unavailable')
        fitted = model(strategy).fit(X[tr], y[tr])
        scores[te] = fitted.predict_proba(X[te])[:, 1]
    if not np.isfinite(scores).all() or len(np.unique(y)) != 2:
        raise ValueError('Incomplete inner cross-fitted scores')
    calibrator = LogisticRegression(penalty=None, solver='lbfgs', max_iter=2000,
                                   tol=1e-8).fit(logits(scores), y)
    if calibrator.n_iter_[0] >= 2000:
        raise ValueError('Calibration optimizer did not converge')
    return model(strategy).fit(X, y), calibrator


def predict(X, y, pids, folds):
    # A duplicated bootstrap identity must never appear in different outer folds.
    if any(len(set(folds[pids == pid])) != 1 for pid in np.unique(pids)):
        raise ValueError('Participant copies cross outer folds')
    groups = inner_folds(pids)
    predictions = {k: np.full(len(y), np.nan) for k in KEYS}
    for f in range(CONFIG['folds']):
        tr, te = folds != f, folds == f
        if not te.any() or len(np.unique(y[tr])) != 2 or len(np.unique(y[te])) != 2:
            raise ValueError('Outer two-class support unavailable')
        predictions['prevalence_reference'][te] = y[tr].mean()
        for s in RAW:
            fitted, calibrator = fit_with_calibrator(X[tr], y[tr], groups[tr], s)
            raw = fitted.predict_proba(X[te])[:, 1]
            predictions[s][te] = raw
            predictions[s.replace('_native', '_calibrated').replace('_imputed', '_calibrated')][te] = (
                calibrator.predict_proba(logits(raw))[:, 1])
    if any(not np.isfinite(v).all() for v in predictions.values()):
        raise ValueError('Nonfinite outer predictions')
    return predictions


def statistics(y, predictions):
    perf = {k: metrics(y, p, include_calibration=k != 'prevalence_reference')
            for k, p in predictions.items()}
    out = {f'{k}.{m}': float(v) for k, row in perf.items() for m, v in row.items()}
    out.update({name: perf[first]['brier'] - perf[second]['brier']
                for name, (first, second) in CONTRASTS.items()})
    return out


def inputs():
    path = PROJECT / 'data/derived/analysis_restricted.csv'
    original = PROJECT / 'outputs/analysis_summary.json'
    a = json.loads(original.read_text(encoding='utf-8'))
    for name, digest in a['code_hashes'].items():
        if sha(PROJECT / name) != digest:
            raise ValueError(f'Frozen original implementation changed: {name}')
    if sha(PROJECT / 'config.json') != a['config_sha256']:
        raise ValueError('Original model config changed')
    if sha(PROJECT / 'outputs/preparation_summary.json') != a['preparation_sha256']:
        raise ValueError('Original preparation changed')
    df = pd.read_csv(path, dtype={'pid': str})
    df = df[df.y.notna()].reset_index(drop=True)
    pred_path = PROJECT / 'data/derived/oof_predictions_restricted.csv'
    cached = pd.read_csv(pred_path, dtype={'pid': str})
    if df.pid.duplicated().any() or df.pid.tolist() != cached.pid.tolist():
        raise ValueError('Invalid participant alignment')
    if not np.array_equal(df.y.to_numpy(int), cached.y.to_numpy(int)) or not np.array_equal(df.fold, cached.fold):
        raise ValueError('Cached endpoint/fold alignment changed')
    provenance = {'analysis_sha256': sha(original), 'input_table_sha256': sha(path),
                  'cached_predictions_sha256': sha(pred_path), 'spec_sha256': sha(SPEC_PATH),
                  'runner_sha256': sha(Path(__file__)), 'frozen_code_hashes': a['code_hashes'],
                  'original_config_sha256': a['config_sha256']}
    return df, cached, provenance


def clean(v):
    if isinstance(v, dict): return {k: clean(x) for k, x in v.items()}
    if isinstance(v, list): return [clean(x) for x in v]
    if isinstance(v, (float, np.floating)):
        return round(float(v), 6) if np.isfinite(v) else None
    return v


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pilot', type=int, default=0)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--allow-long', action='store_true', help='Explicit human-run command only')
    args = parser.parse_args()
    if (args.pilot > 0) == args.run:
        parser.error('Select --pilot 3 or --run')
    df, cached, provenance = inputs()
    pilot_path = PROJECT / 'tmp/validation_pilot.json'
    if args.run and not args.allow_long:
        if not pilot_path.exists():
            raise ValueError('Run --pilot 3 first to estimate compute cost')
        pilot = json.loads(pilot_path.read_text(encoding='utf-8'))
        if pilot['provenance'] != provenance:
            raise ValueError('Pilot no longer matches inputs/implementation')
        if pilot['conservative_full_seconds'] > SPEC['maximum_agent_runtime_seconds']:
            raise ValueError('Over 30 minutes: hand --run --allow-long to the user')
    X, y = df[list(FEATURES)].to_numpy(float), df.y.to_numpy(int)
    pids, folds = df.pid.to_numpy(), df.fold.to_numpy(int)
    started = time.perf_counter()
    with threadpool_limits(limits=1):
        point = predict(X, y, pids, folds)
        for s in RAW:
            if not np.allclose(point[s], cached[s], atol=1e-12, rtol=1e-12):
                raise ValueError('Original raw OOF predictions were not reproduced')
        estimates = statistics(y, point)
        point_seconds = time.perf_counter() - started
        rng = np.random.default_rng(SPEC['bootstrap_seed'])
        records, failures = [], []
        n = args.pilot if args.pilot else SPEC['bootstrap_replicates']
        boot_started = time.perf_counter()
        for b in range(n):
            ix = rng.integers(0, len(y), len(y))
            try:
                preds = predict(X[ix], y[ix], pids[ix], folds[ix])
                records.append({'replicate': b, **statistics(y[ix], preds)})
            except ValueError as e:
                # Only an aggregate reason is logged; never participant identities.
                failures.append({'replicate': b, 'reason': str(e)})
            if args.run and (b + 1) % 50 == 0:
                print('REFIT_PROGRESS', b + 1, '/', n, flush=True)
        boot_seconds = time.perf_counter() - boot_started
    if args.pilot:
        result = {'provenance': provenance, 'pilot_replicates': n,
                  'successful': len(records), 'failure_reasons': failures,
                  'point_seconds': point_seconds, 'bootstrap_seconds': boot_seconds,
                  'conservative_full_seconds': point_seconds + 1.5 * boot_seconds / n * SPEC['bootstrap_replicates'],
                  'point_estimates': clean(estimates)}
        save_json(pilot_path, result)
        print('VALIDATION_PILOT_COMPLETE', json.dumps({k: result[k] for k in
              ('pilot_replicates', 'successful', 'point_seconds', 'conservative_full_seconds', 'point_estimates')}), flush=True)
        return
    draws = pd.DataFrame(records)
    floor = SPEC['minimum_valid_fraction'] * SPEC['bootstrap_replicates']
    if len(draws) < floor:
        save_json(PROJECT / 'tmp/validation_failure.json', {'failure_reasons': failures})
        raise ValueError('Insufficient successful bootstrap replicates; no final result written')
    summary = {}
    for name, estimate in estimates.items():
        vals = draws[name].to_numpy(float)
        vals = vals[np.isfinite(vals)]
        summary[name] = {'estimate': estimate, 'ci95': np.quantile(vals, [.025, .975]).tolist()
                         if len(vals) >= floor else None, 'valid_replicates': int(len(vals))}
    private = PROJECT / 'data/derived'
    public = PROJECT / 'outputs'
    pd.DataFrame({'pid': pids, 'fold': folds, 'y': y, **point}).to_csv(
        private / 'validation_predictions_restricted.csv', index=False)
    draws.to_csv(private / 'validation_bootstrap_restricted.csv', index=False)
    result = {'version': SPEC['version'], 'spec': SPEC, 'provenance': provenance,
              'estimates': clean(summary), 'successful_replicates': len(draws),
              'failure_reasons': failures, 'elapsed_seconds': round(time.perf_counter() - started, 2),
              'uncertainty': 'Participant percentile refitting bootstrap with fixed outer/inner identity folds and frozen cohort/rules; no external/source-rule uncertainty.',
              'development_scope': 'Calibration extension; raw A-B remains the primary comparison.',
              'private_output_hashes': {p.name: sha(p) for p in (private / 'validation_predictions_restricted.csv', private / 'validation_bootstrap_restricted.csv')}}
    save_json(public / 'validation_extension.json', result)
    save_json(private / 'validation_completion.json', {'event': 'PPMI_VALIDATION_COMPLETE',
              'result_sha256': sha(public / 'validation_extension.json')})
    print('PPMI_VALIDATION_COMPLETE', json.dumps(clean({k: summary[k] for k in CONTRASTS})), flush=True)


if __name__ == '__main__':
    main()
